"""Tests for g2s.config (merge + validation) using the real configs/ files."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from g2s.config import (DEBUG_BACKBONE_LR, DEBUG_OVERRIDES, PATH_KEYS, Config, load_config)

REPO = Path(__file__).resolve().parents[1]
TRAIN = REPO / "configs" / "train"
BASE = yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))

DEPTH_GT0_MAIN = sorted(p.name for p in TRAIN.glob("exp*.yaml"))   # exp1 x3, exp2 x2, exp3 x3
FIXED_BACKBONE_LR = 3.0e-5   # base.yaml value fixed after the LR sweep (decision_log 2026-12-19)


@pytest.fixture
def paths_file(tmp_path) -> Path:
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump({k: f"D:/g2s_local/{k}" for k in PATH_KEYS}), encoding="utf-8")
    return p


@pytest.fixture
def null_base(tmp_path) -> Path:
    """Copy of the real base.yaml with only backbone_lr set back to null.

    The real base has a fixed LR since decision_log 2026-12-19, but the null rules
    (decision_log 2026-11-10) still exist in g2s.config and must stay tested.
    """
    p = tmp_path / "base_null_lr.yaml"
    p.write_text(yaml.safe_dump({**BASE, "backbone_lr": None}), encoding="utf-8")
    return p


def write_run(tmp_path: Path, name: str, data: dict) -> Path:
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


@pytest.mark.parametrize("name", ["e0_shared_g0s0.yaml", "lrsweep_shared_g4s4_lr3e-6.yaml",
                                  "lrsweep_shared_g4s4_lr1e-5.yaml", "lrsweep_shared_g4s4_lr3e-5.yaml"])
def test_loadable_configs(name, paths_file):
    cfg = load_config(TRAIN / name, paths_file, seed=427)
    assert cfg.run_name == f"{Path(name).stem}_seed427"
    assert cfg.seed == 427 and cfg.debug is False
    assert cfg.data_root == "D:/g2s_local/data_root"          # path values kept as-is
    for k, v in BASE.items():
        if k != "backbone_lr":
            assert cfg[k] == v


def test_debug_run_name(paths_file):
    cfg = load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=428, debug=True)
    assert cfg.run_name == "debug_e0_shared_g0s0_seed428"


def test_main_configs_count():
    assert len(DEPTH_GT0_MAIN) == 8


@pytest.mark.parametrize("name", DEPTH_GT0_MAIN)
def test_depth_gt0_requires_backbone_lr(name, paths_file, null_base):
    with pytest.raises(ValueError, match="backbone_lr"):
        load_config(TRAIN / name, paths_file, seed=427, base_path=null_base)


@pytest.mark.parametrize("name", DEPTH_GT0_MAIN)
def test_main_configs_use_fixed_backbone_lr(name, paths_file):
    cfg = load_config(TRAIN / name, paths_file, seed=427)
    assert cfg.mode == "run"
    assert cfg.backbone_lr == FIXED_BACKBONE_LR                 # decision_log 2026-12-19


def test_debug_fills_backbone_lr(paths_file, null_base):
    run = TRAIN / "exp2_separate_g4s4.yaml"
    cfg = load_config(run, paths_file, seed=427, debug=True, base_path=null_base)
    assert cfg.backbone_lr == DEBUG_BACKBONE_LR == 1e-5
    assert cfg.run_name.startswith("debug_")
    with pytest.raises(ValueError, match="backbone_lr"):
        load_config(run, paths_file, seed=427, debug=False, base_path=null_base)
    # a fixed base LR is not replaced (decision_log 2026-12-19)
    assert load_config(run, paths_file, seed=427, debug=True).backbone_lr == FIXED_BACKBONE_LR


@pytest.mark.parametrize("data,match", [
    ({"tower": "shared", "g_depth": 0, "s_depth": 0, "epochs": 30}, "epochs"),          # base key override
    ({"tower": "shared", "g_depth": 0, "s_depth": 0, "lr": 1e-5}, "lr"),                # unknown key
    ({"tower": "shared", "g_depth": 2, "s_depth": 4, "backbone_lr": 1e-5}, "shared"),   # shared g != s
    ({"tower": "separate", "g_depth": 6, "s_depth": 4, "backbone_lr": 1e-5}, "g_depth"),  # depth 6
    ({"tower": "seperate", "g_depth": 0, "s_depth": 0}, "tower"),                       # typo
])
def test_rule_violations(tmp_path, paths_file, data, match):
    with pytest.raises(ValueError, match=match):
        load_config(write_run(tmp_path, "bad_shared_g0s0", data), paths_file, seed=427)


def test_paths_key_missing(tmp_path):
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump({k: "x" for k in PATH_KEYS if k != "hf_cache"}), encoding="utf-8")
    with pytest.raises(ValueError, match="hf_cache"):
        load_config(TRAIN / "e0_shared_g0s0.yaml", p, seed=427)


def test_lrsweep_override_applied(paths_file):
    assert load_config(TRAIN / "lrsweep_shared_g4s4_lr3e-5.yaml", paths_file, seed=427).backbone_lr == 3e-5


def test_debug_overrides(paths_file):
    on = load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427, debug=True)
    off = load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427, debug=False)
    for k, v in DEBUG_OVERRIDES.items():
        assert on[k] == v
        assert off[k] == BASE[k]


def test_config_read_only_and_round_trip(paths_file):
    cfg = load_config(TRAIN / "lrsweep_shared_g4s4_lr1e-5.yaml", paths_file, seed=427)
    with pytest.raises(TypeError):
        cfg.epochs = 3
    with pytest.raises(TypeError):
        cfg["epochs"] = 3
    betas = cfg.adam_betas
    betas.append(0.5)                       # returned copy, original unchanged
    assert cfg.adam_betas == [0.9, 0.999]
    assert dict(cfg) == cfg.to_dict()
    assert Config(cfg.to_dict()) == cfg
    assert Config(yaml.safe_load(yaml.safe_dump(cfg.to_dict()))) == cfg


def test_config_from_dict_revalidates(paths_file):
    d = load_config(TRAIN / "lrsweep_shared_g4s4_lr1e-5.yaml", paths_file, seed=427).to_dict()
    d["s_depth"] = 2
    with pytest.raises(ValueError, match="shared"):
        Config(d)


def test_with_runtime(paths_file):
    cfg = load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427)
    rt = cfg.with_runtime(manifest_sha256="abc", git_commit="def")
    assert rt.manifest_sha256 == "abc" and rt.git_commit == "def"
    assert "manifest_sha256" not in cfg
    with pytest.raises(ValueError, match="seed"):
        cfg.with_runtime(seed=1)


def test_pilot_mode(paths_file, null_base):
    run = TRAIN / "exp2_separate_g4s4.yaml"
    filled = load_config(run, paths_file, seed=427, pilot=True, base_path=null_base)
    assert filled.backbone_lr == DEBUG_BACKBONE_LR              # null filled
    cfg = load_config(run, paths_file, seed=427, pilot=True)
    assert cfg.backbone_lr == FIXED_BACKBONE_LR                 # fixed base LR kept (decision_log 2026-12-19)
    assert cfg.run_name == "pilot_exp2_separate_g4s4_seed427"
    assert cfg.mode == "pilot" and cfg.debug is False
    for k in ("batch_size", "batch_size_val", "epochs", "num_workers"):
        assert cfg[k] == BASE[k]                                # base values kept (not DEBUG_OVERRIDES)
    sweep = load_config(TRAIN / "lrsweep_shared_g4s4_lr3e-5.yaml", paths_file, seed=427, pilot=True)
    assert sweep.backbone_lr == 3e-5                            # an explicit LR is not replaced


def test_debug_and_pilot_together_rejected(paths_file):
    with pytest.raises(ValueError, match="debug and pilot"):
        load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427, debug=True, pilot=True)


def test_mode_key(paths_file):
    assert load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427).mode == "run"
    dbg = load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427, debug=True)
    assert dbg.mode == "debug" and dbg.debug is True


@pytest.mark.parametrize("mode,debug", [("pilot", True), ("run", True), ("debug", False), ("fast", False)])
def test_mode_inconsistent_rejected(paths_file, mode, debug):
    d = load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427).to_dict()
    d.update(mode=mode, debug=debug)
    with pytest.raises(ValueError, match="mode"):
        Config(d)


def test_config_without_mode_still_valid(paths_file):
    d = load_config(TRAIN / "e0_shared_g0s0.yaml", paths_file, seed=427).to_dict()
    del d["mode"]                                               # configs of older checkpoints
    assert "mode" not in Config(d)
