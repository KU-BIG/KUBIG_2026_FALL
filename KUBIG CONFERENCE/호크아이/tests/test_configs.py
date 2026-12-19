"""Checks for configs/, .gitignore, repo layout and importability of g2s modules."""
from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"

BASE_KEYS = {
    "backbone", "backbone_revision", "output_dim", "train_projection", "temperature", "grad_ckpt",
    "last_sat_only", "outdoor_only", "n_val", "dataset_seed", "img_size", "drop_last",
    "epochs", "batch_size", "batch_size_val", "lr_head", "backbone_lr", "weight_decay",
    "adam_betas", "adam_eps", "warmup_epochs", "schedule", "clip_grad_norm", "precision",
    "select_metric", "grad_probe_every", "train_probe", "num_workers", "wandb_project",
    "allow_override",
}
PATH_KEYS = {"data_root", "manifest_dir", "output_dir", "analysis_dir", "korea_data_root", "hf_cache", "raw_tmp"}
TRAIN_NAME = re.compile(
    r"^(e0|lrsweep|exp1|exp2|exp3|korea)_(shared|separate)_g(0|2|4|8)s(0|2|4|8)(_lr[0-9.e-]+)?\.yaml$"
)


def _load(path: Path):
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def base() -> dict:
    return _load(CONFIGS / "base.yaml")


def test_base_has_all_keys(base):
    assert set(base) == BASE_KEYS


def test_base_fixed_values(base):
    assert base["allow_override"] == ["backbone_lr"]
    assert base["backbone_lr"] == 3.0e-5   # fixed after the LR sweep (decision_log 2026-12-19)
    assert base["temperature"] == 0.07
    assert base["train_projection"] is False


TRAIN_FILES = sorted((CONFIGS / "train").glob("*.yaml"))


def test_train_config_count():
    assert len(TRAIN_FILES) == 12


@pytest.mark.parametrize("path", TRAIN_FILES, ids=lambda p: p.name)
def test_train_config_matches_name(path, base):
    m = TRAIN_NAME.match(path.name)
    assert m, f"bad config name: {path.name}"
    _, tower, g, s, lr_part = m.groups()
    cfg = _load(path)
    assert set(cfg) <= {"tower", "g_depth", "s_depth"} | set(base["allow_override"])
    assert {"tower", "g_depth", "s_depth"} <= set(cfg)
    assert cfg["tower"] == tower
    assert cfg["g_depth"] == int(g)
    assert cfg["s_depth"] == int(s)
    if tower == "shared":
        assert cfg["g_depth"] == cfg["s_depth"]
    if path.name.startswith("lrsweep"):
        assert lr_part is not None
        assert float(cfg["backbone_lr"]) == float(lr_part[len("_lr"):])


def test_test_targets_only_r0():
    # only R0 is a test target until the team fixes the run list (A4, R0 approved at 11/26 meeting)
    assert _load(CONFIGS / "test_targets.yaml")["targets"] == [
        {"run": "R0_official", "checkpoint": "weights_best.pth"}]


def test_paths_example_keys():
    assert set(_load(CONFIGS / "paths.example.yaml")) == PATH_KEYS


def test_gitignore_entries():
    lines = {ln.strip() for ln in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()}
    for entry in ("configs/paths.yaml", "CLAUDE.md", ".claude/", "docs/"):
        assert entry in lines


def test_no_docs_in_repo():
    assert not (REPO / "docs").exists()
    assert not (REPO / "AGENTS.md").exists()


def _g2s_modules() -> list[str]:
    import g2s

    names = ["g2s"]
    names += [m.name for m in pkgutil.walk_packages(g2s.__path__, prefix="g2s.")]
    return names


@pytest.mark.parametrize("name", _g2s_modules())
def test_g2s_module_imports(name):
    importlib.import_module(name)
