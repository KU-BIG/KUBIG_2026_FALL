"""Tests for g2s.analysis.overfit (synthetic log_epoch.csv / meta.json under tmp_path, CPU)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from g2s.analysis import overfit as O
from g2s.analysis import plots as P
from g2s.artifacts import LOG_EPOCH_COLUMNS, LOG_EPOCH_FILE
from test_analysis_drift import _fake_runs_from_names
from test_analysis_stats import make_run
from test_run_analysis import RA, env, run_main, write_cfg  # noqa: F401  (env is a fixture)

REPO = Path(__file__).resolve().parents[1]

HAND = {
    "train_loss": [2.0, 1.5, 1.2, 1.0],
    "val_loss": [2.2, 1.9, 1.9, 2.0],
    "val_r1": [0.20, 0.30, 0.31, 0.25],
    "val_mrr": [0.30, 0.42, 0.42, 0.35],          # tie at epochs 2 and 3 -> best epoch 2
    "trainprobe_r1": [0.25, 0.45, 0.50, 0.60],
    "trainprobe_mrr": [0.35, 0.55, 0.60, 0.70],
}


def log_run(out: Path, name: str, seed: int, cols: dict | None = None, *, g: int = 4, s: int = 4,
            tower: str = "shared", meta_overrides: dict | None = None, probe: bool = True):
    """Run folder whose log_epoch.csv holds ``cols`` (trainprobe columns empty if ``probe`` is False)."""
    cols = dict(cols or HAND)
    n = len(cols["val_mrr"])
    mrr = [0.0 if np.isnan(v) else v for v in cols["val_mrr"]]
    run = make_run(out, name, seed, g=g, s=s, tower=tower, val_mrrs=tuple(mrr), meta_overrides=meta_overrides)
    df = pd.DataFrame({"epoch": range(1, n + 1), **cols, "peak_vram_gb": 12.6, "epoch_time_s": 1800.0})
    if not probe:
        df["trainprobe_r1"] = np.nan
        df["trainprobe_mrr"] = np.nan
    df[list(LOG_EPOCH_COLUMNS)].to_csv(run.dir / LOG_EPOCH_FILE, index=False)
    return run


def curve_cols(best_epoch: int, gap_last_pp: float, n: int = 10) -> dict:
    """log_epoch columns with val_mrr peaking at ``best_epoch`` and a last-epoch gap of ``gap_last_pp``."""
    mrr = [0.3 + 0.01 * i if i < best_epoch else 0.3 + 0.01 * best_epoch - 0.005 * (i - best_epoch + 1)
           for i in range(1, n + 1)]
    r1 = [0.25] * n
    return {"train_loss": [1.0] * n, "val_loss": [1.5] * n, "val_r1": r1, "val_mrr": mrr,
            "trainprobe_r1": [0.25 + gap_last_pp / 100.0] * n, "trainprobe_mrr": [0.5] * n}


def cfg_for(groups: dict[str, list], rs_rule: dict | None = None) -> dict:
    opts = {"groups": [{"name": k, "runs": [r.name for r in v]} for k, v in groups.items()]}
    if rs_rule is not None:
        opts["rs_rule"] = rs_rule
    return {"analysis": "overfit", "tag": "t", "split": "val",
            "runs": [r.name for rs in groups.values() for r in rs], "options": opts}


@pytest.fixture
def out(tmp_path):
    (tmp_path / "out").mkdir()
    return tmp_path / "out"


# ---------------------------------------------------------------- per run
def test_hand_example(tmp_path, out):
    r = log_run(tmp_path / "runs", "sh", 427)
    summary = O.run(cfg_for({"SH-L4": [r]}), [r], out)
    ep = pd.read_csv(out / "overfit_epoch.csv")
    assert list(ep.columns) == list(O.EPOCH_COLUMNS)
    assert list(ep["retrieval_gap_pp"]) == pytest.approx([5.0, 15.0, 19.0, 35.0])
    assert list(ep["loss_gap_runcmp_only"]) == pytest.approx([0.2, 0.4, 0.7, 1.0])
    row = pd.read_csv(out / "overfit_run.csv").iloc[0]
    assert row["best_epoch"] == 2 and row["last_epoch"] == 4                # tie keeps the earlier epoch
    assert row["best_val_mrr"] == pytest.approx(0.42) and row["last_val_mrr"] == pytest.approx(0.35)
    assert row["val_mrr_drop"] == pytest.approx(0.07)                     # MRR stays on the 0-1 scale
    assert row["gap_best_pp"] == pytest.approx(15.0) and row["gap_last_pp"] == pytest.approx(35.0)
    assert row["loss_gap_runcmp_only_best"] == pytest.approx(0.4)
    assert row["loss_gap_runcmp_only_last"] == pytest.approx(1.0)
    assert "rs_rule" not in summary
    json.dumps(summary, allow_nan=False)


def test_meta_best_epoch_mismatch(tmp_path, out):
    r = log_run(tmp_path / "runs", "sh", 427, meta_overrides={"best_epoch": 3})
    with pytest.raises(ValueError, match="sh: first max of val_mrr is epoch 2"):
        O.run(cfg_for({"SH-L4": [r]}), [r], out)


def test_nan_val_mrr_names_run_and_column(tmp_path, out):
    cols = {**HAND, "val_mrr": [0.30, float("nan"), 0.42, 0.35]}
    r = log_run(tmp_path / "runs", "nanrun", 427, cols, meta_overrides={"best_epoch": 3})
    with pytest.raises(ValueError, match="nanrun.*column val_mrr.*NaN"):
        O.run(cfg_for({"SH-L4": [r]}), [r], out)


def test_train_probe_off_gap_none(tmp_path, out):
    r = log_run(tmp_path / "runs", "e0", 427, g=0, s=0, probe=False)
    summary = O.run(cfg_for({"E0": [r]}), [r], out)
    run_row = summary["runs"][0]
    assert run_row["gap_best_pp"] is None and run_row["gap_last_pp"] is None
    assert run_row["loss_gap_runcmp_only_last"] == pytest.approx(1.0)
    g = {x["metric"]: x for x in summary["group_summary"]}
    assert g["gap_last_pp"]["n_seeds"] == 0 and g["gap_last_pp"]["mean"] is None
    assert g["best_epoch"]["n_seeds"] == 1
    json.dumps(summary, allow_nan=False)


def test_partial_train_probe_refused(tmp_path, out):
    cols = {**HAND, "trainprobe_r1": [0.25, float("nan"), 0.5, 0.6]}
    r = log_run(tmp_path / "runs", "half", 427, cols)
    with pytest.raises(ValueError, match="half.*column trainprobe_r1"):
        O.run(cfg_for({"SH-L4": [r]}), [r], out)


# ---------------------------------------------------------------- RS rule
def _rows(group, best_epochs, gaps, seeds=(427, 428, 429)):
    return [{"run": f"{group}{s}", "group": group, "seed": s, "best_epoch": b, "gap_last_pp": g}
            for s, b, g in zip(seeds, best_epochs, gaps)]


def test_rs_boundaries_exact():
    # SP best epoch mean 3 = SH mean 7 - 4 (exact); gap diff = 10 pp (exact, with float noise)
    rows = _rows("SP", (2, 3, 4), (20.1, 20.2, 20.3)) + _rows("SH", (7, 7, 7), (10.1, 10.2, 10.3))
    r = O.rs_rule(rows, "SP", "SH")
    assert r["best_epoch_diff"] == pytest.approx(-4.0) and r["cond_best_epoch"]
    assert r["gap_last_diff_pp"] == pytest.approx(10.0) and r["cond_gap"]
    assert r["triggered"]


def test_rs_just_inside_not_triggered():
    rows = _rows("SP", (3, 4, 4), (20.0, 20.0, 19.97)) + _rows("SH", (7, 7, 7), (10.0, 10.0, 10.0))
    r = O.rs_rule(rows, "SP", "SH")
    assert r["best_epoch_diff"] == pytest.approx(-10 / 3)                  # only 3.33 epochs earlier
    assert not r["cond_best_epoch"] and not r["cond_gap"] and not r["triggered"]


def test_rs_one_condition_enough():
    rows = _rows("SP", (7, 7, 7), (30.0, 30.0, 30.0)) + _rows("SH", (7, 7, 7), (10.0, 10.0, 10.0))
    r = O.rs_rule(rows, "SP", "SH")
    assert not r["cond_best_epoch"] and r["cond_gap"] and r["triggered"]


def test_rs_needs_three_seeds():
    rows = _rows("SP", (2, 3), (20.0, 20.0), seeds=(427, 428)) + _rows("SH", (7, 7, 7), (10.0,) * 3)
    with pytest.raises(ValueError, match="SP must have seeds"):
        O.rs_rule(rows, "SP", "SH")


def test_rs_needs_train_probe():
    rows = _rows("SP", (2, 3, 4), (20.0, None, 20.0)) + _rows("SH", (7, 7, 7), (10.0,) * 3)
    with pytest.raises(ValueError, match="train_probe off"):
        O.rs_rule(rows, "SP", "SH")


def test_rs_through_run_and_curves_figure(tmp_path, out, monkeypatch):
    seen = {}
    real = P.save_figure

    def spy(fig, out_dir, name):
        seen[name] = [ax for ax in fig.axes if ax.get_visible()]
        return real(fig, out_dir, name)
    monkeypatch.setattr(P, "save_figure", spy)
    d = tmp_path / "runs"
    sp = [log_run(d, f"sp{s}", s, curve_cols(b, 22.0), tower="separate") for s, b in zip((427, 428, 429), (3, 3, 3))]
    sh = [log_run(d, f"sh{s}", s, curve_cols(b, 12.0)) for s, b in zip((427, 428, 429), (7, 7, 7))]
    e0 = [log_run(d, "e0", 427, g=0, s=0, probe=False)]
    groups = {"SP-L4": sp, "SH-L4": sh, "E0": e0}
    summary = O.run(cfg_for(groups, {"sp": "SP-L4", "sh": "SH-L4"}), sp + sh + e0, out)
    rs = summary["rs_rule"]
    assert rs["mean_best_epoch_sp"] == 3 and rs["mean_best_epoch_sh"] == 7
    assert rs["cond_best_epoch"] and rs["gap_last_diff_pp"] == pytest.approx(10.0) and rs["cond_gap"]
    axes = seen["fig_overfit_curves.png"]
    assert [a.get_title() for a in axes] == ["SP-L4", "SH-L4", "E0"]
    assert len({a.get_ylim() for a in axes}) == 1
    styles = [[ln.get_linestyle() for ln in a.get_lines()] for a in axes]
    assert styles == [["-", ":"], ["-", ":"], ["-"]]                        # E0: no train probe
    assert len(seen["fig_overfit_gap.png"]) == 1
    assert [ln.get_label() for ln in seen["fig_overfit_gap.png"][0].get_lines()][:2] == ["SP-L4", "SH-L4"]
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("rs,match", [({"sp": "SP-L4"}, "rs_rule"), ({"sp": "X", "sh": "SH-L4"}, "not a group"),
                                      ({"sp": "SH-L4", "sh": "SH-L4"}, "different")])
def test_rs_option_checks(tmp_path, out, rs, match):
    r = log_run(tmp_path / "runs", "sh", 427)
    with pytest.raises(ValueError, match=match):
        O.run(cfg_for({"SH-L4": [r]}, rs), [r], out)


# ---------------------------------------------------------------- config and end to end
def test_overfit_main_config():
    cfg = RA.load_analysis_config(REPO / "configs" / "analysis" / "overfit_main.yaml")
    assert cfg["split"] == "val" and len(cfg["runs"]) == 21
    groups = dict(O._resolve_groups(cfg, _fake_runs_from_names(cfg["runs"]), O.OPTION_KEYS))
    assert list(groups) == ["E0", "SH-L2", "SH-L4", "SH-L8", "SP-L2", "SP-L4", "G2S4", "G4S2", "G0S4"]
    rs = cfg["options"]["rs_rule"]
    assert rs == {"sp": "SP-L4", "sh": "SH-L4"}
    for k in ("sp", "sh"):
        assert sorted(r.config["seed"] for r in groups[rs[k]]) == list(O.RS_SEEDS)


def test_overfit_end_to_end(env):
    out_root = Path(env["paths"]["output_dir"])
    a = log_run(out_root, "exp1_shared_g4s4_seed428", 428)
    b = log_run(out_root, "e0_shared_g0s0_seed427", 427, g=0, s=0, probe=False)
    summary = run_main(env, write_cfg(env, cfg_for({"SH-L4": [a], "E0": [b]})))
    d = env["out_root"] / "overfit" / "t"
    assert {p.name for p in d.iterdir()} == {"overfit_epoch.csv", "overfit_run.csv", "overfit_group.csv",
                                            "fig_overfit_curves.png", "fig_overfit_gap.png",
                                            "summary.json", "run_info.json"}
    assert json.loads((d / "summary.json").read_text(encoding="utf-8")) == json.loads(json.dumps(summary))
