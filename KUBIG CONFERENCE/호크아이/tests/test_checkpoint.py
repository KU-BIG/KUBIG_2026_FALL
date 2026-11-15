"""Tests for g2s.checkpoint (T14) with the tiny CLIP injected via build_fn. CPU, no network."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest
import torch
import yaml

from g2s import artifacts as A
from g2s.checkpoint import load_checkpoint, save_checkpoint
from g2s.config import PATH_KEYS, Config, load_config
from g2s.model import G2SModel

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def base_cfg(tmp_path) -> Config:
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump({k: f"/workspace/{k}" for k in PATH_KEYS}), encoding="utf-8")
    cfg = load_config(REPO / "configs/train/lrsweep_shared_g4s4_lr1e-5.yaml", p, seed=427)
    return cfg.with_runtime(manifest_sha256="0" * 64, git_commit="test")


def make_cfg(base: Config, tower: str, g: int, s: int) -> Config:
    return Config({**base.to_dict(), "tower": tower, "g_depth": g, "s_depth": s})


@pytest.fixture
def build_fn(tiny_clip):
    """Same structure as build_model, but on the tiny CLIP; heads get a different seed each call."""
    calls = []

    def fn(cfg):
        calls.append(cfg)
        torch.manual_seed(1000 + len(calls))
        return G2SModel(copy.deepcopy(tiny_clip), cfg.tower, cfg.g_depth, cfg.s_depth, cfg.output_dim,
                        cfg.grad_ckpt, cfg.temperature, cfg.train_projection)

    fn.calls = calls
    return fn


@pytest.fixture
def x():
    torch.manual_seed(5)
    return torch.randn(2, 3, 28, 28)   # [B, 3, H, W]


def trained_model(build_fn, cfg) -> G2SModel:
    """A model whose trainable params differ from the fresh build (simulates training)."""
    m = build_fn(cfg)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
    return m.eval()


def outputs(m: G2SModel, x: torch.Tensor):
    with torch.no_grad():
        return m.encode(x, "ground"), m.encode(x, "satellite"), *m(x, x)


@pytest.mark.parametrize("tower,g,s", [("shared", 2, 2), ("separate", 2, 4)])
def test_t14_round_trip(tmp_path, base_cfg, build_fn, x, tower, g, s):
    cfg = make_cfg(base_cfg, tower, g, s)
    m = trained_model(build_fn, cfg)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, m, cfg, epoch=3, extra={"val_mrr": 0.5})
    m2, meta = load_checkpoint(path, build_fn=build_fn)
    m2.eval()
    for a, b in zip(outputs(m, x), outputs(m2, x)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert (meta["tower"], meta["g_depth"], meta["s_depth"], meta["epoch"]) == (tower, g, s, 3)
    assert meta["val_mrr"] == 0.5 and meta["seed"] == 427 and meta["manifest_sha256"] == "0" * 64
    assert meta["config"] == cfg.to_dict()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("tower,g,s", [("shared", 0, 0), ("shared", 2, 2), ("separate", 2, 4)])
def test_state_has_only_trainable_keys(tmp_path, base_cfg, build_fn, tower, g, s):
    cfg = make_cfg(base_cfg, tower, g, s)
    m = build_fn(cfg)
    save_checkpoint(tmp_path / "c.pt", m, cfg, epoch=1)
    ckpt = torch.load(tmp_path / "c.pt", weights_only=True)
    trainable = sorted(n for n, p in m.named_parameters() if p.requires_grad)
    assert sorted(ckpt["state"]) == trainable == ckpt["meta"]["trainable_keys"]
    assert "logit_scale" not in ckpt["state"]
    assert not any(n.startswith("trunk.") for n in ckpt["state"])
    if g == s == 0:
        assert all(n.startswith(("ground_head.", "satellite_head.")) for n in ckpt["state"])


def test_shared_ckpt_into_separate_model_fails(tmp_path, base_cfg, build_fn, tiny_clip):
    cfg = make_cfg(base_cfg, "shared", 2, 2)
    save_checkpoint(tmp_path / "c.pt", build_fn(cfg), cfg, epoch=1)

    def separate_fn(c):
        return G2SModel(copy.deepcopy(tiny_clip), "separate", c.g_depth, c.s_depth, c.output_dim)

    with pytest.raises(RuntimeError, match="key mismatch"):
        load_checkpoint(tmp_path / "c.pt", build_fn=separate_fn)


def test_shape_mismatch_fails(tmp_path, base_cfg, build_fn):
    cfg = make_cfg(base_cfg, "separate", 2, 4)
    save_checkpoint(tmp_path / "c.pt", build_fn(cfg), cfg, epoch=1)
    ckpt = torch.load(tmp_path / "c.pt", weights_only=True)
    key = "ground_head.0.bias"
    ckpt["state"][key] = torch.zeros(ckpt["state"][key].numel() + 1)
    torch.save(ckpt, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError, match="shape mismatch"):
        load_checkpoint(tmp_path / "bad.pt", build_fn=build_fn)


def test_weights_only_loadable(tmp_path, base_cfg, build_fn):
    cfg = make_cfg(base_cfg, "separate", 2, 4)
    save_checkpoint(tmp_path / "c.pt", build_fn(cfg), cfg, epoch=1)
    ckpt = torch.load(tmp_path / "c.pt", weights_only=True)
    assert set(ckpt) == {"meta", "state"}
    for k in ("transformers_version", "torch_version", "git_commit", "git_dirty", "trainable_shapes"):
        assert k in ckpt["meta"]


def test_hf_cache_override(tmp_path, base_cfg, build_fn):
    cfg = make_cfg(base_cfg, "shared", 2, 2)
    save_checkpoint(tmp_path / "c.pt", build_fn(cfg), cfg, epoch=1)
    load_checkpoint(tmp_path / "c.pt", build_fn=build_fn, hf_cache="D:/g2s_local/cache/hf")
    assert build_fn.calls[-1].hf_cache == "D:/g2s_local/cache/hf"
    load_checkpoint(tmp_path / "c.pt", build_fn=build_fn)
    assert build_fn.calls[-1].hf_cache == "/workspace/hf_cache"


def test_manifest_sha_required(tmp_path, base_cfg, build_fn):
    cfg = Config({k: v for k, v in make_cfg(base_cfg, "shared", 2, 2).items() if k != "manifest_sha256"})
    with pytest.raises(ValueError, match="manifest_sha256"):
        save_checkpoint(tmp_path / "c.pt", build_fn(cfg), cfg, epoch=1)


def test_artifacts_load_model(tmp_path, base_cfg, build_fn, x):
    cfg = make_cfg(base_cfg, "separate", 2, 4)
    run_dir = A.create_run_dir("exp3_separate_g2s4_seed427", tmp_path)
    m = trained_model(build_fn, cfg)
    save_checkpoint(A.load_run(run_dir.name, output_dir=tmp_path).ckpt_path("best"), m, cfg, epoch=2)
    m2, meta = A.load_run(run_dir.name, output_dir=tmp_path).load_model(build_fn=build_fn)
    m2.eval()
    for a, b in zip(outputs(m, x), outputs(m2, x)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert meta["epoch"] == 2


# ---------------------------------------------------------------- real weights (Pod only)
REAL = os.environ.get("G2S_REAL_WEIGHTS") == "1"


@pytest.fixture
def real_cfg() -> Config:
    """lrsweep SH-L4 config with the real configs/paths.yaml (hf_cache)."""
    cfg = load_config(REPO / "configs/train/lrsweep_shared_g4s4_lr1e-5.yaml", REPO / "configs/paths.yaml", seed=427)
    return cfg.with_runtime(manifest_sha256="0" * 64, git_commit="test")


@pytest.mark.skipif(not REAL, reason="real CLIP weights: set G2S_REAL_WEIGHTS=1 (Pod)")
@pytest.mark.parametrize("tower", ["shared", "separate"])
def test_t14_real_weights_round_trip(tmp_path, real_cfg, tower):
    """T14 with real ViT-L: SH-L4 / SP-L4 save -> load_checkpoint (build_model) -> identical outputs."""
    from g2s.model import build_model

    cfg = make_cfg(real_cfg, tower, 4, 4)
    torch.manual_seed(427)
    m = build_model(cfg)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
    m.eval()
    save_checkpoint(tmp_path / "c.pt", m, cfg, epoch=1)
    m2, meta = load_checkpoint(tmp_path / "c.pt")
    m2.eval()
    torch.manual_seed(0)
    x = torch.randn(2, 3, cfg.img_size, cfg.img_size)          # [2, 3, 336, 336]
    for a, b in zip(outputs(m, x), outputs(m2, x)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert meta["tower"] == tower


@pytest.mark.skipif(not REAL, reason="real CLIP weights: set G2S_REAL_WEIGHTS=1 (Pod)")
def test_t14_real_weights_shared_into_separate_fails(tmp_path, real_cfg):
    from g2s.model import build_model

    cfg = make_cfg(real_cfg, "shared", 4, 4)
    save_checkpoint(tmp_path / "c.pt", build_model(cfg), cfg, epoch=1)

    def separate_fn(c):
        return build_model(Config({**c.to_dict(), "tower": "separate"}))

    with pytest.raises(RuntimeError, match="key mismatch"):
        load_checkpoint(tmp_path / "c.pt", build_fn=separate_fn)
