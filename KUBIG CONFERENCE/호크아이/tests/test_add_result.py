"""Tests for scripts/add_result.py. tmp_path only: never reads or changes the repo's
results.csv or configs/test_targets.yaml (temporary copies are passed as arguments)."""
from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path

import pytest
import yaml

from g2s.config import PATH_KEYS
from test_analysis_stats import make_run, synthetic_ranks

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("add_result_script", REPO / "scripts" / "add_result.py")
AR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AR)

HEADER = ",".join(AR.RESULTS_COLUMNS)
NAME = "exp2_separate_g4s4_seed427"


@pytest.fixture
def env(tmp_path):
    paths = {k: str(tmp_path / k) for k in PATH_KEYS}
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump(paths), encoding="utf-8")
    targets = tmp_path / "test_targets.yaml"
    targets.write_text(yaml.safe_dump({"targets": [{"run": "R0_official"}]}), encoding="utf-8")
    results = tmp_path / "results.csv"
    results.write_bytes((HEADER + "\n").encode())
    return {"tmp": tmp_path, "paths_file": p, "out": Path(paths["output_dir"]), "targets": targets,
            "results": results}


def add(env, run: str = NAME, *extra: str) -> dict:
    return AR.main(["--run", run, "--paths", str(env["paths_file"]), "--results", str(env["results"]), *extra],
                   targets_path=env["targets"])


def rows(env) -> list[dict]:
    import csv
    with env["results"].open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def list_target(env, run: str = NAME):
    env["targets"].write_text(yaml.safe_dump({"targets": [{"run": "R0_official"}, {"run": run}]}), encoding="utf-8")


def test_new_row(env):
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    row = add(env, NAME, "--owner", "tester", "--wandb-url", "https://wandb.example/run1")
    (r,) = rows(env)
    assert r == row
    assert r["config"] == "exp2_separate_g4s4" and r["seed"] == "427" and r["owner"] == "tester"
    assert r["best_epoch"] == "2" and r["val_mrr"] == "0.42" and r["backbone_lr"] == "3e-05"
    assert r["gpu_hours"] == "1.500" and r["clip_ratio"] == "1.0000"        # 3 x 1800 s; all gn > 1
    assert r["trainable_params"] == "1312768" and r["peak_vram_gb"] == "12.6" and r["git_commit"] == "abc123"
    assert all(r[c] == "" for c in list(AR.TEST_COLUMNS) + list(AR.FULL_COLUMNS))
    assert len(r["date"]) == 10 and r["wandb_url"] == "https://wandb.example/run1"
    assert env["results"].read_bytes().count(b"\r") == 0


def test_e0_backbone_lr_empty(env):
    make_run(env["out"], "e0_shared_g0s0_seed428", 428, backbone_lr=None)
    assert add(env, "e0_shared_g0s0_seed428", "--owner", "t")["backbone_lr"] == ""


def test_owner_required_for_new_row(env):
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    with pytest.raises(ValueError, match="--owner is required"):
        add(env)
    assert env["results"].read_text() == HEADER + "\n"


def test_fill_test_values_second_call(env):
    ranks = synthetic_ranks(seed=1)
    run = make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    first = add(env, NAME, "--owner", "tester")
    # test evaluation happens later: add test/ files, list the run, call again without --owner
    from g2s.artifacts import RunWriter
    from test_analysis_stats import official_metrics
    import pandas as pd
    w = RunWriter(run.dir)
    w.write_ranks("test", ranks)
    w.write_metrics_official("test", official_metrics(ranks))
    w.write_retrieval_official("test", pd.DataFrame({"query_id": ranks["landmark_id"],
                                                     "rank_of_first_correct": ranks["rank_full"]}))
    list_target(env)
    os.utime(run.dir / "meta.json", (0, 0))                              # date would differ: kept anyway
    add(env)
    (r,) = rows(env)
    assert r["owner"] == "tester" and r["date"] == first["date"]
    m = official_metrics(ranks)
    assert r["test_R@1"] == repr(m["Recall@1"]) and r["test_mAP@1k"] == repr(m["mAP"])
    assert r["test_medR"] == repr(m["Median Rank"])
    assert r["full_R@1"] == f"{(ranks['rank_full'] <= 1).mean() * 100:.4f}"
    assert r["full_R@10"] == f"{(ranks['rank_full'] <= 10).mean() * 100:.4f}"


def test_listed_without_test_folder_leaves_test_empty(env):
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    list_target(env)
    assert add(env, NAME, "--owner", "t")["test_R@1"] == ""


def test_test_folder_but_not_listed_is_error(env):
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate", test_ranks=synthetic_ranks())
    with pytest.raises(ValueError, match="test/ exists but the run is not in"):
        add(env, NAME, "--owner", "t")


def test_conflict_leaves_file_unchanged(env):
    other = "e0_shared_g0s0_seed427,2026-12-19,someone,e0_shared_g0s0,427,zzz,,18,0.35127,,,,,,,,1312768,12.6,0.8,1.0,"
    env["results"].write_bytes((HEADER + "\n" + other + "\n").encode())
    run = make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    add(env, NAME, "--owner", "tester")
    before = env["results"].read_bytes()
    meta = (run.dir / "meta.json")
    meta.write_text(meta.read_text().replace('"abc123"', '"def456"'), encoding="utf-8")
    with pytest.raises(ValueError, match="git_commit: existing 'abc123' vs new 'def456'"):
        add(env)
    assert env["results"].read_bytes() == before
    assert not (env["tmp"] / "results.csv.tmp").exists()


def test_other_rows_kept_as_text(env):
    odd = '"e0_shared_g0s0_seed427",2026-12-19,"이병각",e0_shared_g0s0,427,zzz,,18,0.351270,,,,,,,,1312768,12.60,0.8,1.0,'
    env["results"].write_bytes((HEADER + "\n" + odd + "\n").encode("utf-8"))
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    add(env, NAME, "--owner", "tester")
    lines = env["results"].read_text(encoding="utf-8").split("\n")
    assert lines[0] == HEADER and lines[1] == odd and lines[2].startswith(NAME + ",") and lines[3] == ""


def test_wandb_url_kept_when_not_given_and_conflict_when_changed(env):
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    add(env, NAME, "--owner", "t", "--wandb-url", "u1")
    add(env)                                                            # no --wandb-url: kept
    assert rows(env)[0]["wandb_url"] == "u1"
    with pytest.raises(ValueError, match="wandb_url"):
        add(env, NAME, "--wandb-url", "u2")


@pytest.mark.parametrize("name,mode,match", [
    ("debug_exp2_separate_g4s4_seed427", "debug", "debug / pilot"),
    ("pilot_exp2_separate_g4s4_seed427", "pilot", "debug / pilot"),
    ("exp2_separate_g4s4_seed427", "pilot", "mode"),
])
def test_refused_runs(env, name, mode, match):
    make_run(env["out"], name, 427, g=4, s=4, tower="separate", mode=mode)
    with pytest.raises(ValueError, match=match):
        add(env, name, "--owner", "t")
    assert env["results"].read_text() == HEADER + "\n"


def test_r0_refused(env):
    with pytest.raises(ValueError, match="not a training run"):
        add(env, "R0_official", "--owner", "t")


def test_seed_name_mismatch(env):
    make_run(env["out"], NAME, 428, g=4, s=4, tower="separate")
    with pytest.raises(ValueError, match="_seed428"):
        add(env, NAME, "--owner", "t")


def test_header_mismatch(env):
    env["results"].write_text(HEADER.replace("clip_ratio", "clip") + "\n", encoding="utf-8")
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate")
    with pytest.raises(ValueError, match="header"):
        add(env, NAME, "--owner", "t")


def test_best_epoch_mismatch(env):
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate", meta_overrides={"best_epoch": 3})
    with pytest.raises(ValueError, match="best epoch 2"):
        add(env, NAME, "--owner", "t")


def test_long_val_mrr_passes_and_meta_value_written(env):
    mrrs = (0.1, 1 / 3, 0.2)
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate", val_mrrs=mrrs)
    assert add(env, NAME, "--owner", "t")["val_mrr"] == repr(1 / 3)


def test_val_mrr_mismatch(env):
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate", val_mrrs=(0.1, 1 / 3, 0.2),
             meta_overrides={"best_val_mrr": 1 / 3 + 1e-3})
    with pytest.raises(ValueError, match="best val_mrr"):
        add(env, NAME, "--owner", "t")


def test_clip_spread_warning(env, caplog):
    gn = tuple([2.0] * 4 + [1.5, 2.0, 9.0, 1.2, 1.1, 8.0, 1.3, 7.0])  # epoch >= 2 spread > 3
    make_run(env["out"], NAME, 427, g=4, s=4, tower="separate", gn=gn)
    with caplog.at_level(logging.INFO, logger="add_result"):
        add(env, NAME, "--owner", "t")
    assert any(r.levelno == logging.WARNING and "p90/p10" in r.getMessage() for r in caplog.records)
    assert len(rows(env)[0]) == len(AR.RESULTS_COLUMNS)                   # no extra column


def test_clip_spread_value():
    import pandas as pd
    df = pd.DataFrame({"epoch": [1, 1, 2, 2, 2, 2], "gn_total": [100.0, 0.1, 2.0, 2.0, 2.0, 2.0]})
    assert AR.clip_spread(df) == 1.0                                      # epoch 1 ignored
