"""Tests for g2s.train (loop, loss, optimizer, scheduler, run folder, pilot) and scripts/run_train.py args.

Tiny 24-block CLIP on CPU; ``g2s.model.build_model`` is replaced by a tiny builder (the same
idea as ``build_fn`` in test_checkpoint.py), which also covers ``load_checkpoint``'s default
build path. No network, WANDB_MODE=disabled. IDs follow exp2 design §13.
"""
from __future__ import annotations

import copy
import importlib.util
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import g2s.model as g2s_model
from g2s import artifacts as A
from g2s.artifacts import RunWriter
from g2s.config import PATH_KEYS, Config, load_config
from g2s.model import G2SModel
from g2s.train import (TrainData, finalize_val_artifacts, info_nce, make_scheduler, make_synthetic_data,
                       param_groups, prepare_run_dir, train)

REPO = Path(__file__).resolve().parents[1]
SWEEP = REPO / "configs" / "train" / "lrsweep_shared_g4s4_lr1e-5.yaml"
IMG = 28                      # tiny CLIP image size
CPU = torch.device("cpu")
VAL_OFFSET, PROBE_OFFSET = 10_000_000, 20_000_000   # landmark id offsets used by make_synthetic_data


@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")


@pytest.fixture
def paths_file(tmp_path) -> Path:
    vals = {k: str(tmp_path / k) for k in PATH_KEYS}
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump(vals), encoding="utf-8")
    return p


@pytest.fixture
def base_cfg(paths_file) -> Config:
    return load_config(SWEEP, paths_file, seed=427)


def make_cfg(base: Config, **over) -> Config:
    """Small-run config: batch 16, 3 epochs; ``over`` replaces any key (incl. mode/run_name)."""
    d = {**base.to_dict(), "batch_size": 16, "batch_size_val": 16, "epochs": 3, "num_workers": 0}
    mode = over.get("mode", d["mode"])
    d.update(debug=(mode == "debug"))
    if mode != "run" and "run_name" not in over:
        d["run_name"] = f"{mode}_{d['run_name']}"
    d.update(over)
    return Config(d)


@pytest.fixture
def tiny_build(tiny_clip, monkeypatch):
    """Replace build_model with the tiny CLIP (no reseeding: train() seeds right before the call)."""
    def fn(cfg):
        return G2SModel(copy.deepcopy(tiny_clip), cfg.tower, cfg.g_depth, cfg.s_depth, cfg.output_dim,
                        cfg.grad_ckpt, cfg.temperature, cfg.train_projection)
    monkeypatch.setattr(g2s_model, "build_model", fn)
    return fn


def synth(cfg: Config, n_train: int = 32, n_val: int = 32) -> TrainData:
    return make_synthetic_data(cfg, n_train=n_train, n_val=n_val, image_size=IMG, seed=0)


class FakeEval:
    """Returns ``val_mrrs[k]`` on the k-th per-epoch val call; records every call."""

    def __init__(self, val_mrrs=(0.1, 0.2, 0.3)):
        self.val_mrrs = list(val_mrrs)
        self.calls: list[dict] = []
        self.n_val_calls = 0

    def __call__(self, model, batches, device, precision, logit_scale):
        batches = list(batches)
        first_lid = int(batches[0][2][0])
        kind = "probe" if first_lid >= PROBE_OFFSET else ("pre" if len(self.calls) == 0 else "val")
        self.calls.append(dict(kind=kind, n_batches=len(batches), n=sum(len(b[2]) for b in batches),
                               device=device, precision=precision, logit_scale=float(logit_scale),
                               ids=[int(i) for b in batches for i in b[2]]))
        mrr = 0.0
        if kind == "val":
            mrr = self.val_mrrs[self.n_val_calls]
            self.n_val_calls += 1
        n = sum(len(b[2]) for b in batches)
        return {"val_loss": 1.0, "val_r1": mrr / 2, "val_mrr": mrr, "ranks": np.ones(n, dtype=np.int64)}


def run_train(cfg, data, eval_fn=None, **kw):
    writer = RunWriter(prepare_run_dir(cfg))
    return train(cfg, CPU, data, eval_fn=eval_fn, writer=writer, **kw), writer.dir


def trainable_names(m) -> list[str]:
    return [n for n, p in m.named_parameters() if p.requires_grad]


# ---------------------------------------------------------------- loss / optimizer / scheduler
def test_t10_info_nce_matches_official():
    # official: mmlandmarks/losses.py FullyContrastiveLoss.forward(outputs, logit_scale) multiplies
    # by logit_scale as given, so the exp of our log buffer is passed
    from mmlandmarks.losses import FullyContrastiveLoss
    torch.manual_seed(0)
    g, s = torch.randn(8, 16), torch.randn(8, 16)
    ls = torch.tensor(math.log(1 / 0.07))
    ref = FullyContrastiveLoss(device="cpu")((g, s), ls.exp())
    torch.testing.assert_close(info_nce(g, s, ls), ref, atol=1e-6, rtol=0)
    # bf16 inputs are computed in fp32
    assert info_nce(g.bfloat16(), s.bfloat16(), ls).dtype == torch.float32


@pytest.mark.parametrize("tower,gd,sd", [("shared", 4, 4), ("separate", 2, 4), ("shared", 0, 0)])
def test_t11_param_groups(tiny_clip, tower, gd, sd):
    m = G2SModel(copy.deepcopy(tiny_clip), tower, gd, sd, output_dim=16)
    groups = param_groups(m, 1e-4, 1e-5, 5e-4)
    names = {id(p): n for n, p in m.named_parameters()}
    seen = [id(p) for g in groups for p in g["params"]]
    trainable = [id(p) for p in m.parameters() if p.requires_grad]
    assert sorted(seen) == sorted(trainable) and len(seen) == len(set(seen))   # each exactly once
    assert id(m.logit_scale) not in seen
    by = {g["name"]: g for g in groups}
    for g in groups:
        assert g["lr"] == (1e-5 if g["name"].startswith("bb") else 1e-4)
        assert g["weight_decay"] == (0.0 if "nodecay" in g["name"] else 5e-4)
    if gd == sd == 0:
        assert set(by) == {"head_decay", "head_nodecay"}                       # E0: no backbone group
        return
    nodecay = [names[id(p)] for p in by["bb_nodecay"]["params"]]
    assert nodecay and all(n.endswith(".bias") or "norm" in n for n in nodecay)
    expected = [n for n, p in m.named_parameters()
                if p.requires_grad and n.startswith("branches.") and (n.endswith(".bias") or "norm" in n)]
    assert sorted(nodecay) == sorted(expected)


def test_scheduler_warmup_cosine():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1.0}])
    spe, cfg = 10, SimpleNamespace(epochs=3, warmup_epochs=1)
    sched = make_scheduler(opt, cfg, spe)
    lrs = []
    for _ in range(cfg.epochs * spe):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step()
    assert lrs[0] == pytest.approx(1 / spe)
    assert lrs[spe - 1] == pytest.approx(1.0)
    assert lrs[-1] < 0.01
    # design §8: lambda(warm - 1) = 1 (warmup end) and lambda(warm) = 1 (cosine start), then decreasing
    after = lrs[spe:]
    assert lrs[spe] == pytest.approx(1.0)
    assert all(a > b for a, b in zip(after, after[1:]))


# ---------------------------------------------------------------- training behaviour
def test_t7_frozen_and_temperature_unchanged(base_cfg, tiny_build, tiny_clip):
    cfg = make_cfg(base_cfg, tower="separate", g_depth=2, s_depth=4, mode="pilot", epochs=30)
    out, run_dir = run_train(cfg, synth(cfg, n_train=16), max_steps=30)
    m = out["model"]
    fresh = G2SModel(copy.deepcopy(tiny_clip), "separate", 2, 4, cfg.output_dim)
    fresh_p = dict(fresh.named_parameters())
    frozen = [(n, p) for n, p in m.named_parameters() if not p.requires_grad]
    assert frozen
    for n, p in frozen:
        assert torch.equal(p, fresh_p[n]), n
    assert torch.equal(m.logit_scale, torch.tensor(math.log(1 / 0.07)))      # buffer value unchanged
    assert torch.equal(m.logit_scale, fresh.logit_scale)
    loss = A.Run(run_dir).log_step()["loss"].to_numpy()
    assert len(loss) == 30
    assert loss[-5:].mean() < loss[:5].mean()


def test_t19_overfit_64_pairs(base_cfg, tiny_build):
    # 64 fixed pairs, one batch, repeated for 90 steps. Changed from the recipe to fit CPU test time:
    # lr_head 1e-3 / backbone 1e-4 (recipe 1e-4 / 1e-5 needs far more steps on the tiny random CLIP),
    # epochs 1000 so the cosine schedule stays ~flat within 90 steps, fp32 and grad_ckpt off
    # (bf16 reached the same loss curve but CPU bf16 autocast is ~2x slower; T8 covers grad_ckpt).
    cfg = make_cfg(base_cfg, mode="pilot", batch_size=64, epochs=1000, warmup_epochs=1,
                   lr_head=1e-3, backbone_lr=1e-4, precision="fp32", grad_ckpt=False)
    data = synth(cfg, n_train=64)
    out, run_dir = run_train(cfg, data, max_steps=90)
    final = A.Run(run_dir).log_step()["loss"].iloc[-1]
    m = out["model"].eval()
    g, s, _ = next(iter(data.epoch_batches(1)))
    with torch.no_grad():
        loss = info_nce(*m(g, s), m.logit_scale).item()
    assert loss < 0.1, (loss, final)


def test_same_seed_same_params(base_cfg, tiny_build):
    outs = []
    for i in range(2):
        cfg = make_cfg(base_cfg, mode="pilot", run_name=f"pilot_det{i}")
        outs.append(run_train(cfg, synth(cfg), max_steps=4)[0]["model"])
    a, b = (dict(m.named_parameters()) for m in outs)
    for n in a:
        assert torch.equal(a[n], b[n]), n


# ---------------------------------------------------------------- eval_fn contract
def test_eval_fn_calls(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg)                                       # run mode, train_probe on
    fake = FakeEval()
    run_train(cfg, synth(cfg), eval_fn=fake)
    kinds = [c["kind"] for c in fake.calls]
    assert len(kinds) == 1 + cfg.epochs * 2
    assert kinds == ["pre"] + ["val", "probe"] * cfg.epochs
    pre = fake.calls[0]
    assert pre["n_batches"] == 1 and pre["n"] == cfg.batch_size_val
    for c in fake.calls:
        assert c["device"] == CPU and c["precision"] == "bf16"
        assert c["logit_scale"] == pytest.approx(math.log(1 / 0.07))  # log value, receiver does exp
    assert fake.calls[1]["ids"] == list(range(VAL_OFFSET, VAL_OFFSET + 32))


def test_eval_fn_without_trainprobe(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg, train_probe=False, epochs=2)
    fake = FakeEval()
    _, run_dir = run_train(cfg, synth(cfg), eval_fn=fake)
    assert len(fake.calls) == 1 + cfg.epochs
    ep = A.Run(run_dir).log_epoch()
    assert ep["trainprobe_r1"].isna().all() and ep["trainprobe_mrr"].isna().all()
    assert ep["val_mrr"].notna().all()


def test_eval_fn_missing_key(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg)

    def bad(model, batches, device, precision, logit_scale):
        return {"val_loss": 1.0, "val_mrr": 0.5}

    with pytest.raises(ValueError, match=r"val_r1.*ranks|ranks.*val_r1"):
        run_train(cfg, synth(cfg), eval_fn=bad)


def test_eval_fn_required_in_run_mode(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg)
    with pytest.raises(ValueError, match="eval_fn"):
        run_train(cfg, synth(cfg), eval_fn=None)


def test_unimplemented_eval_fn_fails_before_training(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg)

    def not_done(*args):
        raise NotImplementedError

    with pytest.raises(NotImplementedError):
        _, _ = run_train(cfg, synth(cfg), eval_fn=not_done)
    run_dir = Path(cfg.output_dir) / cfg.run_name
    assert not (run_dir / A.LOG_STEP_FILE).exists()                  # 0 log_step rows


def test_best_checkpoint_tie_keeps_earlier(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg)
    out, run_dir = run_train(cfg, synth(cfg), eval_fn=FakeEval([0.1, 0.3, 0.3]))
    assert out["best_epoch"] == 2
    best = torch.load(run_dir / "ckpt_best.pt", weights_only=True)["meta"]
    last = torch.load(run_dir / "ckpt_last.pt", weights_only=True)["meta"]
    assert best["epoch"] == 2 and best["val_mrr"] == 0.3
    assert last["epoch"] == 3


# ---------------------------------------------------------------- run folder
@pytest.mark.parametrize("tower,gd,sd", [("separate", 2, 4), ("shared", 4, 4)])
def test_run_folder(base_cfg, tiny_build, tower, gd, sd):
    cfg = make_cfg(base_cfg, tower=tower, g_depth=gd, s_depth=sd, epochs=2)
    run_train(cfg, synth(cfg), eval_fn=FakeEval())
    run = A.load_run(cfg.run_name, output_dir=cfg.output_dir)
    assert run.config["run_name"] == cfg.run_name and run.config["manifest_sha256"] == "synthetic"
    assert "git_commit" in run.config
    for k in A.META_REQUIRED_KEYS:
        assert k in run.meta, k
    assert set(A.META_VERSION_KEYS) <= set(run.meta["versions"])
    assert all(isinstance(v, str) for v in run.meta["versions"].values())
    assert run.meta["peak_vram_gb"] is None and run.meta["epoch_time_s"] > 0
    assert run.meta["trainable_params"] == sum(
        p.numel() for p in tiny_build(cfg).parameters() if p.requires_grad)
    steps = run.log_step()
    assert tuple(steps.columns) == A.LOG_STEP_COLUMNS
    assert len(steps) == cfg.epochs * 2 and steps["step"].tolist() == list(range(len(steps)))
    assert tuple(run.log_epoch().columns) == A.LOG_EPOCH_COLUMNS
    assert run.ckpt_path("best").exists() and run.ckpt_path("last").exists()
    assert not run.has("val")                                          # val/ is finalize's job
    assert steps["gn_total"].notna().all() and steps["clipped"].isin([0, 1]).all()
    assert steps["gn_head_ground"].notna().all() and steps["gn_head_satellite"].notna().all()
    if tower == "separate":
        assert steps["gn_branch_ground"].notna().all() and steps["gn_branch_satellite"].notna().all()
        assert steps["gn_branch_shared"].isna().all()
    else:
        assert steps["gn_branch_shared"].notna().all()
        assert steps["gn_branch_ground"].isna().all() and steps["gn_branch_satellite"].isna().all()


# ---------------------------------------------------------------- pilot / max_steps
def test_pilot(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg, mode="pilot", epochs=20)
    fake = FakeEval()
    out, run_dir = run_train(cfg, synth(cfg), eval_fn=fake, max_steps=7)   # eval_fn ignored
    assert out["global_step"] == 7 and fake.calls == []
    run = A.Run(run_dir)
    assert len(run.log_step()) == 7
    assert not (run_dir / A.LOG_EPOCH_FILE).exists()
    assert not run.ckpt_path("best").exists() and not run.ckpt_path("last").exists()
    assert not run.has("val")
    st = run.meta["step_time_s"]
    assert st["n"] == 7 - 3 and st["mean"] > 0 and st["median"] > 0
    assert run.meta["epoch_time_s"] is None and run.meta["mode"] == "pilot"


def test_max_steps_rules(base_cfg, tiny_build):
    run_cfg = make_cfg(base_cfg)
    with pytest.raises(ValueError, match="max_steps"):
        run_train(run_cfg, synth(run_cfg), eval_fn=FakeEval(), max_steps=3)
    pilot_cfg = make_cfg(base_cfg, mode="pilot")
    with pytest.raises(ValueError, match="max_steps"):
        run_train(pilot_cfg, synth(pilot_cfg))


def test_debug_max_steps_stops_mid_epoch(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg, mode="debug")
    out, run_dir = run_train(cfg, synth(cfg), eval_fn=FakeEval(), max_steps=3)
    assert out["global_step"] == 3
    run = A.Run(run_dir)
    assert len(run.log_epoch()) == 2                                   # epoch 1 full, epoch 2 partial
    assert torch.load(run.ckpt_path("last"), weights_only=True)["meta"]["epoch"] == 2


# ---------------------------------------------------------------- finalize_val_artifacts
def test_finalize_val_artifacts(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg, epochs=1)
    data = synth(cfg)
    _, run_dir = run_train(cfg, data, eval_fn=FakeEval())
    got = {}

    def save_fn(model, batches, val_ids, writer, device, precision):
        got.update(ids=[int(i) for b in batches for i in b[2]], val_ids=val_ids, writer=writer,
                   device=device, precision=precision, model=model)

    assert finalize_val_artifacts(run_dir, data, CPU, cfg.precision, save_fn) is True
    assert got["ids"] == [v[0] for v in got["val_ids"]] == [v[0] for v in data.val_ids]
    assert isinstance(got["writer"], RunWriter) and got["writer"].dir == run_dir
    assert got["device"] == CPU and got["precision"] == "bf16"
    assert isinstance(got["model"], G2SModel)


def test_finalize_hf_cache(base_cfg, tiny_build, monkeypatch):
    """hf_cache replaces the checkpoint's stored cache path; None keeps the stored one."""
    cfg = make_cfg(base_cfg, epochs=1)
    data = synth(cfg)
    _, run_dir = run_train(cfg, data, eval_fn=FakeEval())
    built = []

    def spy(c):
        built.append(c.hf_cache)
        return tiny_build(c)
    monkeypatch.setattr(g2s_model, "build_model", spy)

    def save_fn(*args):
        pass

    assert finalize_val_artifacts(run_dir, data, CPU, cfg.precision, save_fn, hf_cache="/other/hf") is True
    assert built == ["/other/hf"]
    assert finalize_val_artifacts(run_dir, data, CPU, cfg.precision, save_fn) is True
    assert built == ["/other/hf", cfg.hf_cache] and cfg.hf_cache != "/other/hf"


def test_finalize_not_implemented(base_cfg, tiny_build, caplog):
    cfg = make_cfg(base_cfg, epochs=1)
    data = synth(cfg)
    _, run_dir = run_train(cfg, data, eval_fn=FakeEval())

    def save_fn(*args):
        raise NotImplementedError

    with caplog.at_level(logging.WARNING, logger="g2s.train"):
        assert finalize_val_artifacts(run_dir, data, CPU, cfg.precision, save_fn) is False
    assert "run_eval.py --split val" in caplog.text

    def broken(*args):
        raise KeyError("x")

    with pytest.raises(KeyError):
        finalize_val_artifacts(run_dir, data, CPU, cfg.precision, broken)


# ---------------------------------------------------------------- run folder preparation / CLI
@pytest.mark.parametrize("mode", ["pilot", "debug"])
def test_prepare_run_dir_force_scratch(base_cfg, mode):
    cfg = make_cfg(base_cfg, mode=mode)
    d = prepare_run_dir(cfg)
    (d / "old.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_run_dir(cfg)
    d2 = prepare_run_dir(cfg, force=True)
    assert d2 == d and d2.is_dir() and not (d2 / "old.txt").exists()


def test_prepare_run_dir_force_never_replaces_real_run(base_cfg):
    cfg = make_cfg(base_cfg)
    d = prepare_run_dir(cfg)
    (d / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_run_dir(cfg, force=True)
    assert (d / "keep.txt").exists()


def _run_train_script():
    spec = importlib.util.spec_from_file_location("run_train_script", REPO / "scripts" / "run_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("argv", [
    ["--synthetic"],                                   # synthetic without pilot
    ["--debug", "--synthetic", "--max-steps", "3"],    # synthetic in debug
    ["--max-steps", "3"],                              # run mode with max-steps
    ["--pilot"],                                       # pilot without max-steps
    ["--pilot", "--debug", "--max-steps", "3"],        # both modes
])
def test_run_train_args_rejected(argv):
    mod = _run_train_script()
    with pytest.raises(SystemExit):
        mod.parse_args(["--config", "c.yaml", "--seed", "427", *argv])


def test_run_train_args_ok():
    mod = _run_train_script()
    a = mod.parse_args(["--config", "c.yaml", "--seed", "427", "--pilot", "--synthetic", "--max-steps", "100",
                        "--device", "cuda", "--force"])
    assert a.pilot and a.synthetic and a.max_steps == 100 and a.force and a.device == "cuda"
    d = mod.parse_args(["--config", "c.yaml", "--seed", "427", "--debug", "--max-steps", "5"])
    assert d.debug and not d.pilot and d.paths == "configs/paths.yaml"


# ---------------------------------------------------------------- synthetic data
def test_synthetic_data_deterministic(base_cfg):
    cfg = make_cfg(base_cfg)
    a = make_synthetic_data(cfg, n_train=32, n_val=24, image_size=IMG, seed=3, device="cpu")
    b = make_synthetic_data(cfg, n_train=32, n_val=24, image_size=IMG, seed=3, device=torch.device("cpu"))
    for fa, fb in ((lambda d: d.epoch_batches(1), lambda d: d.epoch_batches(1)),
                   (lambda d: d.epoch_batches(1), lambda d: d.epoch_batches(2)),     # same pairs each epoch
                   (lambda d: d.val_batches(), lambda d: d.val_batches()),
                   (lambda d: d.trainprobe_batches(), lambda d: d.trainprobe_batches())):
        xa, xb = list(fa(a)), list(fb(b))
        assert len(xa) == len(xb) > 0
        for ba, bb in zip(xa, xb):
            for ta, tb in zip(ba, bb):
                assert torch.equal(ta, tb)
    g, s, lid = next(iter(a.epoch_batches(1)))
    assert g.shape == s.shape == (cfg.batch_size, 3, IMG, IMG) and g.dtype == s.dtype == torch.float32
    assert lid.dtype == torch.int64 and len(set(lid.tolist())) == len(lid)
    assert [len(x[2]) for x in a.val_batches()] == [16, 8]                           # drop_last=False
    c = make_synthetic_data(cfg, n_train=32, n_val=24, image_size=IMG, seed=4)
    assert not torch.equal(next(iter(c.epoch_batches(1)))[0], g)                     # seed matters
