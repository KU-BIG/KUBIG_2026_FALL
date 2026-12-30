"""Tests for scripts/run_analysis.py (config checks, test gate, output folder, stats end to end).

tmp_path only: a temporary paths.yaml, test_targets.yaml and analysis config per test.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from g2s.config import PATH_KEYS
from test_analysis_stats import RUN_NAMES, make_study, study_cfg

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_analysis_script", REPO / "scripts" / "run_analysis.py")
RA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RA)


@pytest.fixture
def env(tmp_path):
    """paths.yaml, empty test_targets.yaml and the folder layout."""
    paths = {k: str(tmp_path / k) for k in PATH_KEYS}
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump(paths), encoding="utf-8")
    targets = tmp_path / "test_targets.yaml"
    targets.write_text(yaml.safe_dump({"targets": [{"run": "R0_official", "checkpoint": "weights_best.pth"}]}),
                       encoding="utf-8")
    return {"tmp": tmp_path, "paths_file": p, "paths": paths, "targets": targets,
            "out_root": Path(paths["analysis_dir"])}


def write_cfg(env, cfg: dict, name: str | None = None) -> Path:
    p = env["tmp"] / (name or f"{cfg['analysis']}_{cfg['tag']}.yaml")
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def run_main(env, cfg_path: Path, *extra: str) -> dict:
    return RA.main(["--config", str(cfg_path), "--paths", str(env["paths_file"]), "--device", "cpu", *extra],
                   targets_path=env["targets"])


def test_stats_val_end_to_end(env):
    make_study(Path(env["paths"]["output_dir"]), "val")
    summary = run_main(env, write_cfg(env, study_cfg("val")))
    out = env["out_root"] / "stats" / "t"
    assert {p.name for p in out.iterdir()} == {"seed_values.csv", "decision.csv", "summary.json", "run_info.json"}
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == json.loads(json.dumps(summary))
    info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    assert set(info) >= {"git_commit", "git_dirty", "config", "runs", "started_at", "finished_at"}
    assert info["config"]["runs"] == study_cfg("val")["runs"] and "runtime" not in info["config"]
    assert info["runs"][RUN_NAMES["e0"][427]]["git_commit"] == "abc123"
    for k in ("started_at", "finished_at"):
        assert datetime.fromisoformat(info[k]).utcoffset() is not None   # ISO with UTC offset


def test_runtime_passed_to_module(env, monkeypatch):
    seen = {}

    def fake_run(cfg, runs, out_dir):
        seen.update(cfg=cfg, names=[r.name for r in runs], out_dir=out_dir)
        return {"ok": True}

    import g2s.analysis.stats as stats_mod
    monkeypatch.setattr(stats_mod, "run", fake_run)
    make_study(Path(env["paths"]["output_dir"]), "val")
    run_main(env, write_cfg(env, study_cfg("val")))
    assert seen["cfg"]["runtime"] == {"device": "cpu", "paths": env["paths"]}
    assert seen["names"] == study_cfg("val")["runs"]
    assert seen["out_dir"] == (env["out_root"] / "stats" / "t").resolve()


def test_test_gate_refuses_before_reading(env, monkeypatch):
    calls = []
    monkeypatch.setattr(RA, "load_run", lambda *a, **k: calls.append(a))
    cfg = study_cfg("test")
    with pytest.raises(ValueError, match="not in .*test_targets.*refused") as e:
        run_main(env, write_cfg(env, cfg))
    assert all(n in str(e.value) for n in cfg["runs"])               # every missing run listed
    assert calls == [] and not env["out_root"].exists()


def test_test_gate_passes_when_all_listed(env):
    make_study(Path(env["paths"]["output_dir"]), "test")
    cfg = study_cfg("test")
    env["targets"].write_text(yaml.safe_dump({"targets": [{"run": n} for n in cfg["runs"]]}), encoding="utf-8")
    summary = run_main(env, write_cfg(env, cfg))
    assert summary["split"] == "test"


@pytest.mark.parametrize("change,match", [
    (lambda c: c.update(extra=1), "unknown keys"),
    (lambda c: c.pop("runs"), "missing keys"),
    (lambda c: c.update(runs=[]), "non-empty list"),
    (lambda c: c.update(runs=c["runs"] + c["runs"][:1]), "listed twice"),
    (lambda c: c.update(analysis="plots"), "analysis"),
    (lambda c: c.update(split="train"), "split"),
    (lambda c: c.update(options=[1]), "options must be"),
])
def test_config_errors(env, change, match):
    cfg = study_cfg("val")
    change(cfg)
    with pytest.raises(ValueError, match=match):
        RA.load_analysis_config(write_cfg(env, cfg, "stats_t.yaml"))


def test_file_name_must_match(env):
    with pytest.raises(ValueError, match="file name must be stats_t.yaml"):
        RA.load_analysis_config(write_cfg(env, study_cfg("val"), "stats_other.yaml"))


@pytest.mark.parametrize("tag", ["..", "../x", "a/b", "a\\b", "", ".hidden"])
def test_bad_tag_refused(env, tag):
    cfg = study_cfg("val")
    cfg["tag"] = tag
    with pytest.raises(ValueError, match="tag"):
        RA.load_analysis_config(write_cfg(env, cfg, "stats_bad.yaml"))


def test_prepare_out_dir_escape_refused(env):
    with pytest.raises(ValueError, match="not inside"):
        RA.prepare_out_dir(env["out_root"], "stats", "../../escape", force=True)


def test_existing_results_and_force(env):
    make_study(Path(env["paths"]["output_dir"]), "val")
    cfg_path = write_cfg(env, study_cfg("val"))
    run_main(env, cfg_path)
    out = env["out_root"] / "stats" / "t"
    (out / "old_note.txt").write_text("x")
    with pytest.raises(FileExistsError, match="--force"):
        run_main(env, cfg_path)
    assert (out / "old_note.txt").exists()
    sibling = env["out_root"] / "stats" / "other"
    sibling.mkdir()
    (sibling / "keep.txt").write_text("keep")
    run_main(env, cfg_path, "--force")
    assert not (out / "old_note.txt").exists() and (out / "decision.csv").exists()
    assert (sibling / "keep.txt").read_text() == "keep"               # only the tag folder is deleted


def test_force_with_missing_run_keeps_old_results(env):
    make_study(Path(env["paths"]["output_dir"]), "val")
    run_main(env, write_cfg(env, study_cfg("val")))
    out = env["out_root"] / "stats" / "t"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    cfg = study_cfg("val")
    cfg["runs"].append("exp2_separate_g4s4_seed999")                  # no such run folder
    with pytest.raises(FileNotFoundError, match="seed999"):
        run_main(env, write_cfg(env, cfg), "--force")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
