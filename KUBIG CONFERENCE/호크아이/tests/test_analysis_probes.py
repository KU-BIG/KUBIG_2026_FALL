"""Tests for g2s.analysis.probes.GradConflictProbe (T15, T16). Tiny CLIP, CPU, no network."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

import g2s.model as g2s_model
from g2s import artifacts as A
from g2s.analysis.probes import GradConflictProbe
from g2s.artifacts import RunWriter
from g2s.config import PATH_KEYS, Config, load_config
from g2s.model import G2SModel
from g2s.train import StepContext, info_nce, make_synthetic_data, prepare_run_dir, train

REPO = Path(__file__).resolve().parents[1]
SWEEP = REPO / "configs" / "train" / "lrsweep_shared_g4s4_lr1e-5.yaml"


class ListWriter:
    def __init__(self):
        self.rows = []

    def log_probe(self, row):
        self.rows.append(row)


def build(tiny_clip, tower, g, s, seed=0) -> G2SModel:
    torch.manual_seed(seed)
    return G2SModel(copy.deepcopy(tiny_clip), tower, g, s, output_dim=16).train()


def forward(m, seed=1):
    torch.manual_seed(seed)
    xg, xs = torch.randn(6, 3, 28, 28), torch.randn(6, 3, 28, 28)   # [B, 3, H, W]
    g, s = m(xg, xs)
    return g, s, info_nce(g, s, m.logit_scale)


def test_t16_gradient_decomposition(tiny_clip):
    m = build(tiny_clip, "shared", 4, 4)
    g, s, loss = forward(m)
    params = [p for p in m.branch("ground").parameters() if p.requires_grad]
    s_only = torch.autograd.grad(info_nce(g.detach(), s, m.logit_scale), params, retain_graph=True)

    writer = ListWriter()
    probe = GradConflictProbe(every=1)
    ctx = StepContext(m, g, s, loss, step=0, epoch=1, writer=writer)
    probe.before_backward(ctx)
    g_path = [t.clone() for t in probe.g_path]
    loss.backward()
    full = [p.grad.clone() for p in params]
    probe.after_backward(ctx)

    for gp, sp, f in zip(g_path, s_only, full):
        torch.testing.assert_close(gp + sp, f, atol=1e-6, rtol=0)
    blocks = [r["block"] for r in writer.rows]
    assert blocks == ["block20", "block21", "block22", "block23", "out", "all"]
    s_all = torch.cat([t.flatten() for t in s_only])
    g_all = torch.cat([t.flatten() for t in g_path])
    all_row = writer.rows[-1]
    assert all_row["step"] == 0
    assert all_row["norm_s"] == pytest.approx(s_all.norm().item(), rel=1e-4)
    assert all_row["norm_g"] == pytest.approx(g_all.norm().item(), rel=1e-4)
    assert all_row["cos"] == pytest.approx(torch.nn.functional.cosine_similarity(g_all, s_all, dim=0).item(),
                                           abs=1e-4)
    assert probe.g_path is None and probe.params == []                # references released


def test_probe_keeps_grad_unchanged(tiny_clip):
    m_a, m_b = build(tiny_clip, "shared", 2, 2), build(tiny_clip, "shared", 2, 2)
    grads = []
    for m, every in ((m_a, 1), (m_b, 0)):
        g, s, loss = forward(m)
        ctx = StepContext(m, g, s, loss, step=0, epoch=1, writer=ListWriter())
        probe = GradConflictProbe(every)
        probe.before_backward(ctx)
        loss.backward()
        probe.after_backward(ctx)
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for n in grads[0]:
        assert torch.equal(grads[0][n], grads[1][n]), n


@pytest.mark.parametrize("tower,gd,sd,every,step", [
    ("separate", 4, 4, 1, 0), ("separate", 2, 4, 1, 0),   # separate: never
    ("shared", 0, 0, 1, 0),                               # depth 0: never
    ("shared", 2, 2, 0, 0),                               # every 0: off
    ("shared", 2, 2, 8, 3),                               # step not a multiple of every
])
def test_probe_inactive(tiny_clip, tower, gd, sd, every, step):
    m = build(tiny_clip, tower, gd, sd)
    g, s, loss = forward(m)
    writer = ListWriter()
    probe = GradConflictProbe(every)
    ctx = StepContext(m, g, s, loss, step=step, epoch=1, writer=writer)
    probe.before_backward(ctx)
    loss.backward()
    probe.after_backward(ctx)
    assert writer.rows == [] and probe.g_path is None


def test_probe_every_validation():
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            GradConflictProbe(bad)


def test_t15_probe_does_not_change_training(tiny_clip, tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")

    def fake_build(cfg):
        return G2SModel(copy.deepcopy(tiny_clip), cfg.tower, cfg.g_depth, cfg.s_depth, cfg.output_dim,
                        cfg.grad_ckpt, cfg.temperature, cfg.train_projection)

    monkeypatch.setattr(g2s_model, "build_model", fake_build)
    paths = tmp_path / "paths.yaml"
    paths.write_text(yaml.safe_dump({k: str(tmp_path / k) for k in PATH_KEYS}), encoding="utf-8")
    base = load_config(SWEEP, paths, seed=427, pilot=True)
    results = {}
    for every in (1, 0):
        cfg = Config({**base.to_dict(), "batch_size": 8, "grad_probe_every": every,
                      "run_name": f"pilot_probe{every}"})
        data = make_synthetic_data(cfg, n_train=40, n_val=8, image_size=28, seed=0)
        writer = RunWriter(prepare_run_dir(cfg))
        out = train(cfg, torch.device("cpu"), data, callbacks=[GradConflictProbe(cfg.grad_probe_every)],
                    max_steps=5, writer=writer)
        results[every] = (dict(out["model"].named_parameters()), torch.get_rng_state().clone(), writer.dir)
    (p1, rng1, dir1), (p0, rng0, dir0) = results[1], results[0]
    for n in p1:
        assert torch.equal(p1[n], p0[n]), n
    assert torch.equal(rng1, rng0)
    probe_rows = A.Run(dir1).probe_gradconflict()
    assert probe_rows is not None and sorted(probe_rows["step"].unique()) == [0, 1, 2, 3, 4]
    assert set(probe_rows["block"]) == {"block20", "block21", "block22", "block23", "out", "all"}
    assert A.Run(dir0).probe_gradconflict() is None
