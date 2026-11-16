"""Tests for g2s.evaluate val functions (evaluate_val, save_val_artifacts, rank helpers).

Tiny 24-block CLIP on CPU, no data, no network. The CLIP here uses ``projection_dim=768`` and
the heads ``output_dim=512`` so the saved embeddings pass ``Embeddings``' default width checks
(512 / 768); everything else follows ``TINY_CLIP_CONFIG`` (AGENTS 5). Fixtures of
test_train.py are re-defined here in small form (they cannot be imported across files).
"""
from __future__ import annotations

import copy
import logging
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

import g2s.model as g2s_model
from conftest import TINY_CLIP_CONFIG
from g2s import artifacts as A
from g2s.artifacts import RANKS_COLUMNS, Embeddings, RunWriter
from g2s.config import PATH_KEYS, Config, load_config
from g2s.evaluate import (_pessimistic_ranks, _rank_metrics, _similarity, evaluate_val,
                          save_val_artifacts)
from g2s.model import G2SModel
from g2s.train import (autocast_ctx, finalize_val_artifacts, info_nce, make_synthetic_data,
                       prepare_run_dir, train)

REPO = Path(__file__).resolve().parents[1]
SWEEP = REPO / "configs" / "train" / "lrsweep_shared_g4s4_lr1e-5.yaml"
IMG = TINY_CLIP_CONFIG["image_size"]
CPU = torch.device("cpu")
HEAD_DIM, CLIP_DIM = 512, 768          # Embeddings defaults (repo guide §2-1)
LOG_SCALE = torch.tensor(math.log(1 / 0.07))
RESULT_KEYS = {"val_loss", "val_r1", "val_mrr", "ranks"}


# ---------------------------------------------------------------- fixtures / helpers
@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")


@pytest.fixture
def clip768() -> CLIPVisionModelWithProjection:
    """Tiny 24-block CLIP whose visual_projection outputs 768 (= real feat_clip width)."""
    torch.manual_seed(0)
    return CLIPVisionModelWithProjection(CLIPVisionConfig(**{**TINY_CLIP_CONFIG, "projection_dim": CLIP_DIM})).eval()


def tiny_model(clip, tower: str = "shared", gd: int = 4, sd: int = 4) -> G2SModel:
    torch.manual_seed(1)                                  # head init
    return G2SModel(copy.deepcopy(clip), tower, gd, sd, output_dim=HEAD_DIM, grad_ckpt=False)


def make_batches(n: int, bs: int, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fixed batches (last one may be smaller); satellite = flipped ground + noise; ids 100.."""
    gen = torch.Generator().manual_seed(seed)
    ground = torch.rand(n, 3, IMG, IMG, generator=gen)                          # [n, 3, H, W]
    sat = ground.flip(-1) + 0.1 * torch.randn(n, 3, IMG, IMG, generator=gen)
    lid = torch.arange(100, 100 + n, dtype=torch.int64)
    return [(ground[i:i + bs], sat[i:i + bs], lid[i:i + bs]) for i in range(0, n, bs)]


def val_ids_for(batches) -> list[tuple[int, str, str]]:
    return [(int(i), f"g{int(i)}", f"s{int(i)}") for b in batches for i in b[2]]


def reference_outputs(model, batches, precision):
    """Training-step style: only the forward under autocast; per-batch info_nce outside it."""
    model.eval()
    gs, ss, losses, sizes = [], [], [], []
    with torch.no_grad():
        for g_img, s_img, _ in batches:
            with autocast_ctx(CPU, precision):
                g, s = model(g_img, s_img)                # [B, D]
            gs.append(g.float())
            ss.append(s.float())
            losses.append((g, s))
            sizes.append(len(g))
    return torch.cat(gs), torch.cat(ss), losses, sizes


def weighted(values, sizes) -> float:
    return sum(v * b for v, b in zip(values, sizes)) / sum(sizes)


def new_writer(tmp_path) -> RunWriter:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return RunWriter(run_dir)


# ---- train() wiring (small copies of the test_train.py fixtures)
@pytest.fixture
def base_cfg(tmp_path) -> Config:
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump({k: str(tmp_path / k) for k in PATH_KEYS}), encoding="utf-8")
    return load_config(SWEEP, p, seed=427)


def make_cfg(base: Config, **over) -> Config:
    d = {**base.to_dict(), "batch_size": 16, "batch_size_val": 16, "epochs": 1, "num_workers": 0}
    mode = over.get("mode", d["mode"])
    d.update(debug=(mode == "debug"))
    if mode != "run" and "run_name" not in over:
        d["run_name"] = f"{mode}_{d['run_name']}"
    d.update(over)
    return Config(d)


@pytest.fixture
def tiny_build(clip768, monkeypatch):
    """build_model -> the 768-projection tiny CLIP (train() seeds right before the call)."""
    def fn(cfg):
        return G2SModel(copy.deepcopy(clip768), cfg.tower, cfg.g_depth, cfg.s_depth, cfg.output_dim,
                        cfg.grad_ckpt, cfg.temperature, cfg.train_projection)
    monkeypatch.setattr(g2s_model, "build_model", fn)
    return fn


def run_train(cfg, data):
    writer = RunWriter(prepare_run_dir(cfg))
    train(cfg, CPU, data, eval_fn=evaluate_val, writer=writer)
    return writer.dir


# ---------------------------------------------------------------- 1-3 rank helper
def test_ranks_identity():
    ranks = _pessimistic_ranks(torch.eye(5))
    assert ranks.dtype == np.int64 and ranks.tolist() == [1] * 5
    assert _rank_metrics(ranks) == (1.0, 1.0)


def test_ranks_known_matrix_and_permutation():
    sim = torch.tensor([[.9, .1, .2, .3],
                        [.8, .5, .1, .0],
                        [.7, .6, .4, .2],
                        [.1, .2, .3, .0]])
    ranks = _pessimistic_ranks(sim)
    assert ranks.tolist() == [1, 2, 3, 4]
    r1, mrr = _rank_metrics(ranks)
    assert r1 == 0.25 and mrr == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)

    # features: every query = e1; gallery j at angle base[perm[j]] with an arbitrary norm
    # -> rank_i = #{j : cos(angle_j) >= cos(angle_i)} = perm[i] + 1 (checks L2 normalization too)
    base = torch.tensor([0.0, 20.0, 45.0, 70.0, 89.0]) * math.pi / 180
    perm = torch.tensor([3, 0, 4, 1, 2])
    ang = base[perm]
    norms = torch.tensor([5.0, 0.3, 2.0, 7.0, 1.0])
    gallery = torch.stack([ang.cos(), ang.sin()], 1) * norms[:, None]          # [5, 2]
    query = torch.tensor([[1.0, 0.0]]).repeat(5, 1) * 3.0                      # [5, 2]
    assert _pessimistic_ranks(_similarity(query, gallery)).tolist() == (perm + 1).tolist()


def test_ranks_ties_are_pessimistic():
    ranks = _pessimistic_ranks(torch.full((6, 6), 0.3))
    assert ranks.tolist() == [6] * 6
    assert _rank_metrics(ranks) == (0.0, pytest.approx(1 / 6))

    partial = torch.tensor([[.5, .5, .2],          # tie with one other -> 2
                            [.1, .3, .3],          # tie with one other -> 2
                            [.2, .2, .2]])         # all tied -> 3
    assert _pessimistic_ranks(partial).tolist() == [2, 2, 3]

    nan_row = torch.eye(4)
    nan_row[2, 2] = float("nan")
    assert _pessimistic_ranks(nan_row).tolist() == [1, 1, 4, 1]

    # collapse: every embedding identical -> every query rank N, not 1
    same = torch.ones(7, 16)
    assert _pessimistic_ranks(_similarity(same, same * 2)).tolist() == [7] * 7


# ---------------------------------------------------------------- 4-8 evaluate_val
class SpreadModel(torch.nn.Module):
    """Fixed random linear map on pixels (satellite un-flipped): well-separated embeddings.

    A randomly initialized tiny CLIP gives nearly identical embeddings (loss ~ log B whatever
    the scale), so it cannot reveal a missing ``.exp()``; this model can.
    """

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(2)
        self.proj = torch.nn.Linear(3 * IMG * IMG, 64)

    def forward(self, ground, satellite):
        return self.proj(ground.flatten(1)), self.proj(satellite.flip(-1).flatten(1))   # [B, 64] each


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("kind", ["tiny_clip", "spread"])
def test_val_loss_matches_info_nce(clip768, precision, kind):
    model = tiny_model(clip768) if kind == "tiny_clip" else SpreadModel()
    batches = make_batches(16, 8)
    _, _, pairs, sizes = reference_outputs(model, batches, precision)
    expected = weighted([float(info_nce(g, s, LOG_SCALE)) for g, s in pairs], sizes)
    res = evaluate_val(model, batches, CPU, precision, LOG_SCALE)
    assert res["val_loss"] == pytest.approx(expected, abs=1e-6)
    if kind == "spread":
        # a receiver that forgot .exp() (multiplier = log value) or exp'ed twice gives clearly other values
        no_exp = weighted([float(info_nce(g, s, LOG_SCALE.log())) for g, s in pairs], sizes)
        double_exp = weighted([float(info_nce(g, s, LOG_SCALE.exp())) for g, s in pairs], sizes)
        assert abs(res["val_loss"] - no_exp) > 0.1
        assert abs(res["val_loss"] - double_exp) > 0.1


def test_val_loss_weighted_uneven_last_batch(clip768):
    model = tiny_model(clip768)
    batches = make_batches(20, 8)
    assert [len(b[2]) for b in batches] == [8, 8, 4]
    _, _, pairs, sizes = reference_outputs(model, batches, "fp32")
    losses = [float(info_nce(g, s, LOG_SCALE)) for g, s in pairs]
    expected = (8 * losses[0] + 8 * losses[1] + 4 * losses[2]) / 20
    res = evaluate_val(model, batches, CPU, "fp32", LOG_SCALE)
    assert res["val_loss"] == pytest.approx(expected, abs=1e-6)
    assert abs(expected - float(np.mean(losses))) > 1e-4          # weighting actually matters here
    assert len(res["ranks"]) == 20


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_evaluate_val_return_types(clip768, precision):
    model = tiny_model(clip768)
    batches = make_batches(20, 8)
    res = evaluate_val(model, iter(batches), CPU, precision, LOG_SCALE)   # one-shot iterator is fine
    assert set(res) == RESULT_KEYS
    for k in ("val_loss", "val_r1", "val_mrr"):
        assert type(res[k]) is float
    ranks = res["ranks"]
    assert isinstance(ranks, np.ndarray) and ranks.dtype == np.int64 and ranks.shape == (20,)
    assert ranks.min() >= 1 and ranks.max() <= 20
    assert 0.0 <= res["val_r1"] <= res["val_mrr"] <= 1.0
    g, s, _, _ = reference_outputs(model, batches, precision)
    expected = _pessimistic_ranks(_similarity(g, s))
    assert np.array_equal(ranks, expected)
    assert (res["val_r1"], res["val_mrr"]) == _rank_metrics(expected)


def test_evaluate_val_no_side_effects(clip768):
    model = tiny_model(clip768)
    model.train()
    batches = make_batches(12, 8)
    before = {k: v.clone() for k, v in model.state_dict().items()}       # params + buffers
    rng_torch, rng_py, rng_np = torch.get_rng_state(), random.getstate(), np.random.get_state()
    evaluate_val(model, batches, CPU, "bf16", model.logit_scale)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert torch.equal(torch.get_rng_state(), rng_torch)
    assert random.getstate() == rng_py
    np_after = np.random.get_state()
    assert np_after[0] == rng_np[0] and np.array_equal(np_after[1], rng_np[1]) and np_after[2:] == rng_np[2:]
    assert model.training is False                       # model.train() is restored by train.py
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("precision", ["fp16", "bf32"])
def test_bad_precision(clip768, tmp_path, precision):
    model = tiny_model(clip768)
    batches = make_batches(8, 8)
    with pytest.raises(ValueError, match="precision"):
        evaluate_val(model, batches, CPU, precision, LOG_SCALE)
    writer = new_writer(tmp_path)
    with pytest.raises(ValueError, match="precision"):
        save_val_artifacts(model, batches, val_ids_for(batches), writer, CPU, precision)
    assert not (writer.dir / "val").exists()


# ---------------------------------------------------------------- 9 train() wiring
def test_train_with_real_evaluate_val(base_cfg, tiny_build, caplog):
    caplog.set_level(logging.INFO)
    cfg = make_cfg(base_cfg, mode="debug", epochs=2, batch_size_val=12)
    assert cfg.train_probe
    data = make_synthetic_data(cfg, n_train=32, n_val=20, image_size=IMG, seed=0)
    run_dir = run_train(cfg, data)
    assert "eval_fn pre-check passed" in caplog.text
    log = A.Run(run_dir).log_epoch()
    assert len(log) == 2
    for col in ("val_loss", "val_r1", "val_mrr", "trainprobe_r1", "trainprobe_mrr"):
        assert log[col].notna().all(), col
    for col in ("val_r1", "val_mrr", "trainprobe_r1", "trainprobe_mrr"):
        assert ((log[col] >= 0) & (log[col] <= 1)).all(), col
    assert (log["val_mrr"] >= 1 / 20).all()               # rank <= N
    assert (log["val_loss"] > 0).all()


# ---------------------------------------------------------------- 10-12 save_val_artifacts
@pytest.mark.parametrize("tower,gd,sd,n", [("shared", 4, 4, 20), ("separate", 2, 4, 20), ("shared", 4, 4, 6)])
def test_save_val_artifacts(clip768, tmp_path, tower, gd, sd, n):
    model = tiny_model(clip768, tower, gd, sd)
    batches = make_batches(n, 8)
    val_ids = val_ids_for(batches)
    writer = new_writer(tmp_path)
    save_val_artifacts(model, batches, val_ids, writer, CPU, "bf16")

    val_dir = writer.dir / "val"
    assert sorted(p.name for p in val_dir.iterdir()) == ["emb_ground.npz", "emb_satellite.npz", "ranks.csv"]
    g_ref, s_ref, _, _ = reference_outputs(model, batches, "bf16")      # model.forward path
    for kind, prefix, ref in (("ground", "g", g_ref), ("satellite", "s", s_ref)):
        emb = Embeddings.load(val_dir / f"emb_{kind}.npz")             # default 512 / 768 checks
        assert emb.feat_head.dtype == np.float16 and emb.feat_head.shape == (n, HEAD_DIM)
        assert emb.feat_clip.dtype == np.float16 and emb.feat_clip.shape == (n, CLIP_DIM)
        assert emb.landmark_id.dtype == np.int64 and emb.landmark_id.tolist() == [v[0] for v in val_ids]
        assert emb.image_id.dtype.kind == "U"
        assert emb.image_id.tolist() == [f"{prefix}{v[0]}" for v in val_ids]
        # encode + head == model.forward (same fp16 values)
        assert np.array_equal(emb.feat_head, ref.numpy().astype(np.float16))

    df = pd.read_csv(val_dir / "ranks.csv", dtype={"query_image_id": str, "top10_gallery_ids": str})
    assert tuple(df.columns) == RANKS_COLUMNS
    assert (df["rank_official"] == df["rank_full"]).all()
    assert df["query_image_id"].tolist() == [v[1] for v in val_ids]
    assert df["landmark_id"].tolist() == [v[0] for v in val_ids]
    res = evaluate_val(model, batches, CPU, "bf16", LOG_SCALE)
    assert df["rank_full"].tolist() == res["ranks"].tolist()

    sat_ids = [v[2] for v in val_ids]
    sim = _similarity(g_ref, s_ref).numpy()
    expected_top = np.argsort(-sim, axis=1, kind="stable")[:, :min(10, n)]   # independent of torch.sort
    for i, cell in enumerate(df["top10_gallery_ids"]):
        ids = cell.split(" ")
        assert len(ids) == min(10, n) and set(ids) <= set(sat_ids)
        assert ids == [sat_ids[j] for j in expected_top[i]]


def test_save_val_artifacts_bad_val_ids(clip768, tmp_path):
    model = tiny_model(clip768)
    batches = make_batches(10, 4)
    val_ids = val_ids_for(batches)
    writer = new_writer(tmp_path)
    with pytest.raises(ValueError, match="entries"):
        save_val_artifacts(model, batches, val_ids[:-1], writer, CPU, "fp32")
    swapped = list(val_ids)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match="order"):
        save_val_artifacts(model, batches, swapped, writer, CPU, "fp32")
    assert not (writer.dir / "val").exists()                            # nothing written


def test_finalize_with_save_val_artifacts(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg, mode="debug", epochs=1)
    data = make_synthetic_data(cfg, n_train=32, n_val=20, image_size=IMG, seed=0)
    run_dir = run_train(cfg, data)
    assert finalize_val_artifacts(run_dir, data, CPU, cfg.precision, save_val_artifacts) is True
    val_dir = run_dir / "val"
    assert sorted(p.name for p in val_dir.iterdir()) == ["emb_ground.npz", "emb_satellite.npz", "ranks.csv"]
    assert len(Embeddings.load(val_dir / "emb_ground.npz")) == 20
    assert len(pd.read_csv(val_dir / "ranks.csv")) == 20
