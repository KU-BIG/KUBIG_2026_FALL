"""Tests for g2s.analysis.gradconflict (synthetic probe files under tmp_path, CPU)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from g2s.analysis import gradconflict as GC
from g2s.artifacts import RunWriter
from test_analysis_drift import _fake_runs_from_names
from test_analysis_stats import make_run
from test_run_analysis import RA, env, run_main, write_cfg  # noqa: F401  (env is a fixture)

REPO = Path(__file__).resolve().parents[1]

# 7 epochs of 3 steps (step i -> epoch 1 + i // 3), not the 31 steps of a real epoch
N_EP, STEPS_PER_EP = 7, 3
STEPS = [0, 3, 9, 18, 20]                        # epochs 1, 2, 4, 7, 7
COS23 = [0.9, 0.5, -0.2, -0.6, 0.1]
NORM_G = [1.0, 2.0, 3.0, 4.0, 5.0]
NORM_S = [2.0, 0.0, 3.0, 1.0, 10.0]


def probe_run(out: Path, name: str, seed: int, *, g: int = 2, tower: str = "shared", cos23=COS23,
              norm_s=NORM_S, steps=STEPS, write_probe: bool = True):
    run = make_run(out, name, seed, g=g, s=g, tower=tower, val_mrrs=tuple(0.1 * (i + 1) for i in range(N_EP)),
                   gn=tuple(1.0 for _ in range(N_EP * STEPS_PER_EP)))
    if write_probe:
        w = RunWriter(run.dir)
        for i, st in enumerate(steps):
            w.log_probe({"step": st, "block": "block22", "cos": -1.0, "norm_g": 1.0, "norm_s": 1.0})
            w.log_probe({"step": st, "block": "block23", "cos": cos23[i], "norm_g": NORM_G[i], "norm_s": norm_s[i]})
            w.log_probe({"step": st, "block": "all", "cos": 0.3, "norm_g": 2.0, "norm_s": 4.0})
    return run


def cfg_for(groups: dict[str, list]) -> dict:
    return {"analysis": "gradconflict", "tag": "t", "split": "val",
            "runs": [r.name for rs in groups.values() for r in rs],
            "options": {"groups": [{"name": k, "runs": [r.name for r in v]} for k, v in groups.items()]}}


@pytest.fixture
def out(tmp_path):
    (tmp_path / "out").mkdir()
    return tmp_path / "out"


def test_step_to_epoch(tmp_path):
    r = probe_run(tmp_path, "sh", 427)
    df, last = GC.probe_with_epoch(r)
    assert last == N_EP
    assert list(df[df.block == "block23"]["epoch"]) == [1, 2, 4, 7, 7]


def test_hand_example(tmp_path, out):
    r = probe_run(tmp_path / "runs", "sh", 427)
    summary = GC.run(cfg_for({"SH-L2": [r]}), [r], out)
    ep = pd.read_csv(out / "gradconflict_epoch.csv")
    assert list(ep.columns) == list(GC.EPOCH_COLUMNS)
    e23 = ep[ep.block == "block23"]
    assert list(e23["epoch"]) == [1, 2, 4, 7]
    assert list(e23["cos_mean"]) == pytest.approx([0.9, 0.5, -0.2, -0.25])
    assert list(e23["n_steps"]) == [1, 1, 1, 2]
    bl = pd.read_csv(out / "gradconflict_block.csv").set_index("block")
    assert list(bl.index) == ["block22", "block23", "all"]
    b = bl.loc["block23"]
    assert b["cos_mean"] == pytest.approx(0.14)
    assert b["neg_frac"] == pytest.approx(0.4)
    assert b["cos_last5"] == pytest.approx((-0.2 - 0.6 + 0.1) / 3)    # epochs >= 7 - 4
    assert b["norm_ratio_median"] == pytest.approx(0.75)               # norm_s = 0 row left out
    assert b["n_steps"] == 5
    # "all" is summarized from its own rows only (not an average of the blocks)
    assert bl.loc["all", "cos_mean"] == pytest.approx(0.3)
    assert bl.loc["all", "norm_ratio_median"] == pytest.approx(0.5)
    assert summary["figures"] == ["fig_gradconflict_epoch.png", "fig_gradconflict_block.png"]
    json.dumps(summary, allow_nan=False)


def test_group_summary(tmp_path, out):
    a = probe_run(tmp_path / "runs", "a", 427)
    b = probe_run(tmp_path / "runs", "b", 428, cos23=[0.1] * 5)
    GC.run(cfg_for({"SH-L2": [a, b]}), [a, b], out)
    g = pd.read_csv(out / "gradconflict_group.csv")
    row = g[(g.block == "block23") & (g.metric == "cos_mean")].iloc[0]
    assert row["n_seeds"] == 2 and row["mean"] == pytest.approx((0.14 + 0.1) / 2)
    assert row["min"] == pytest.approx(0.1) and row["max"] == pytest.approx(0.14)
    assert set(g["block"]) == {"block22", "block23", "all"}


def test_norm_ratio_none_when_all_norm_s_zero(tmp_path, out):
    r = probe_run(tmp_path / "runs", "sh", 427, norm_s=[0.0] * 5)
    summary = GC.run(cfg_for({"SH-L2": [r]}), [r], out)
    bl = pd.read_csv(out / "gradconflict_block.csv").set_index("block")
    assert pd.isna(bl.loc["block23", "norm_ratio_median"])
    g = [x for x in summary["group_summary"] if x["block"] == "block23" and x["metric"] == "norm_ratio_median"][0]
    assert g["n_seeds"] == 0 and g["mean"] is None
    json.dumps(summary, allow_nan=False)


def test_separate_refused(tmp_path, out):
    r = probe_run(tmp_path / "runs", "sp", 427, tower="separate", write_probe=False)
    with pytest.raises(ValueError, match="shared run with g_depth > 0"):
        GC.run(cfg_for({"SP-L2": [r]}), [r], out)


def test_missing_probe_names_run(tmp_path, out):
    r = probe_run(tmp_path / "runs", "noprobe", 427, write_probe=False)
    with pytest.raises(ValueError, match="noprobe.*probe_gradconflict.csv not found"):
        GC.run(cfg_for({"SH-L2": [r]}), [r], out)


def test_probe_step_not_in_log(tmp_path, out):
    r = probe_run(tmp_path / "runs", "sh", 427, steps=[0, 3, 9, 18, 999])
    with pytest.raises(ValueError, match="not in log_step"):
        GC.run(cfg_for({"SH-L2": [r]}), [r], out)


def test_nan_in_probe_names_run_and_column(tmp_path, out):
    r = probe_run(tmp_path / "runs", "nanrun", 427, cos23=[0.9, float("nan"), 0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="nanrun.*column cos.*NaN"):
        GC.run(cfg_for({"SH-L2": [r]}), [r], out)


def test_gradconflict_main_config():
    cfg = RA.load_analysis_config(REPO / "configs" / "analysis" / "gradconflict_main.yaml")
    assert cfg["split"] == "val"
    groups = GC._resolve_groups(cfg, _fake_runs_from_names(cfg["runs"]), GC.OPTION_KEYS)
    assert [g for g, _ in groups] == ["SH-L2", "SH-L4", "SH-L8"] and len(cfg["runs"]) == 7
    assert all(r.config["tower"] == "shared" and r.config["g_depth"] > 0 for _, rs in groups for r in rs)


def test_gradconflict_end_to_end(env):
    out_root = Path(env["paths"]["output_dir"])
    a = probe_run(out_root, "exp1_shared_g2s2_seed427", 427)
    cfg = cfg_for({"SH-L2": [a]})
    run_main(env, write_cfg(env, cfg))
    d = env["out_root"] / "gradconflict" / "t"
    assert {p.name for p in d.iterdir()} == {"gradconflict_epoch.csv", "gradconflict_block.csv",
                                            "gradconflict_group.csv", "fig_gradconflict_epoch.png",
                                            "fig_gradconflict_block.png", "summary.json", "run_info.json"}
