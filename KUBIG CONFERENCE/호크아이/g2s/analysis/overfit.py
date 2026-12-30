"""Overfitting curves and the RS rule (analysis A3).

Reads only ``log_epoch.csv`` and ``meta.json`` of each run.

- best epoch = first maximum of ``val_mrr`` (ties keep the earlier epoch, as in training); it
  must equal ``meta["best_epoch"]``
- ``retrieval_gap_pp`` = 100 · (trainprobe_r1 − val_r1), in percentage points. The train-probe
  set is evaluated exactly like val (no augmentation, same batch size), so this is the gap
  used for decisions. It is None for runs with ``train_probe`` off.
- ``loss_gap_runcmp_only`` = val_loss − train_loss. Train loss is the mean over batches of 512
  with augmentation, val loss uses batches of 128 without it, so the absolute value means
  nothing; use it **only to compare runs** with each other.
- MRR stays on the 0–1 scale of the log.

RS rule (exp2 design §12 A3, fixed before the runs; ``options.rs_rule: {sp, sh}``, both groups
with seeds 427, 428, 429): triggered if

- ``cond_best_epoch``: mean best epoch(SP) <= mean best epoch(SH) − ``RS_BEST_EPOCH_MARGIN``, or
- ``cond_gap``: mean last-epoch gap(SP) − mean last-epoch gap(SH) >= ``RS_GAP_MARGIN_PP``.

Exact boundaries count as met (``_EPS``). Val split only; CPU.

Spec: exp2 design §12 A3; repo guide §2-4.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from g2s.analysis.drift import _check_finite, _records, _resolve_groups, _summarize

OPTION_KEYS = ("groups", "rs_rule")
RS_BEST_EPOCH_MARGIN = 4
RS_GAP_MARGIN_PP = 10.0
RS_SEEDS = (427, 428, 429)
_EPS = 1e-9
REQUIRED_COLUMNS = ("epoch", "train_loss", "val_loss", "val_r1", "val_mrr")
PROBE_COLUMNS = ("trainprobe_r1", "trainprobe_mrr")
EPOCH_COLUMNS = ("run", "group", "seed", "epoch", "train_loss", "val_loss", "val_r1", "val_mrr",
                 "trainprobe_r1", "trainprobe_mrr", "retrieval_gap_pp", "loss_gap_runcmp_only")
RUN_COLUMNS = ("run", "group", "seed", "best_epoch", "last_epoch", "best_val_mrr", "last_val_mrr",
               "val_mrr_drop", "gap_best_pp", "gap_last_pp", "loss_gap_runcmp_only_best",
               "loss_gap_runcmp_only_last")
RUN_METRICS = RUN_COLUMNS[3:]


def _none(v: Any) -> Any:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def run_curves(run) -> pd.DataFrame:
    """``log_epoch`` with the two gap columns; NaN / inf only allowed as an all-empty train probe."""
    log = run.log_epoch()
    for col in REQUIRED_COLUMNS:
        if col not in log.columns:
            raise ValueError(f"{run.name}: log_epoch.csv has no column {col}")
        _check_finite(log[col], f"{run.name}: log_epoch.csv column {col}")
    if log.empty:
        raise ValueError(f"{run.name}: log_epoch.csv has no rows")
    if log["epoch"].duplicated().any() or not log["epoch"].is_monotonic_increasing:
        raise ValueError(f"{run.name}: log_epoch.csv epochs must be increasing and unique")
    flag = run.config.get("train_probe")
    probe_on = bool(log[list(PROBE_COLUMNS)].notna().any().any()) if flag is None else bool(flag)
    for col in PROBE_COLUMNS:
        if probe_on:
            _check_finite(log[col], f"{run.name}: log_epoch.csv column {col}")
        elif log[col].notna().any():
            raise ValueError(f"{run.name}: log_epoch.csv column {col} has values but train_probe is off")
    out = log[list(REQUIRED_COLUMNS) + list(PROBE_COLUMNS)].copy()
    out["epoch"] = out["epoch"].astype(int)
    out["retrieval_gap_pp"] = 100.0 * (out["trainprobe_r1"] - out["val_r1"]) if probe_on else np.nan
    out["loss_gap_runcmp_only"] = out["val_loss"] - out["train_loss"]
    return out


def run_summary(run, curves: pd.DataFrame) -> dict:
    """One ``overfit_run.csv`` row (without run / group / seed)."""
    mrr = curves["val_mrr"].to_numpy(dtype=np.float64)
    i_best = int(np.argmax(mrr))                         # first maximum
    best_epoch = int(curves["epoch"].iloc[i_best])
    if run.meta.get("best_epoch") != best_epoch:
        raise ValueError(f"{run.name}: first max of val_mrr is epoch {best_epoch}, "
                         f"meta best_epoch is {run.meta.get('best_epoch')!r}")
    best, last = curves.iloc[i_best], curves.iloc[-1]
    return {"best_epoch": best_epoch, "last_epoch": int(last["epoch"]),
            "best_val_mrr": float(best["val_mrr"]), "last_val_mrr": float(last["val_mrr"]),
            "val_mrr_drop": float(best["val_mrr"] - last["val_mrr"]),
            "gap_best_pp": _none(float(best["retrieval_gap_pp"])),
            "gap_last_pp": _none(float(last["retrieval_gap_pp"])),
            "loss_gap_runcmp_only_best": float(best["loss_gap_runcmp_only"]),
            "loss_gap_runcmp_only_last": float(last["loss_gap_runcmp_only"])}


def rs_rule(rows: list[dict], sp: str, sh: str) -> dict:
    """RS rule from ``overfit_run`` rows (dicts with group, seed, best_epoch, gap_last_pp)."""
    def pick(group: str) -> list[dict]:
        rs = [r for r in rows if r["group"] == group]
        seeds = sorted(int(r["seed"]) for r in rs)
        if seeds != list(RS_SEEDS):
            raise ValueError(f"rs_rule: group {group} must have seeds {list(RS_SEEDS)}, got {seeds}")
        for r in rs:
            if r["gap_last_pp"] is None:
                raise ValueError(f"rs_rule: {r['run']} has no train-probe gap (train_probe off)")
        return rs
    a, b = pick(sp), pick(sh)
    best_sp = float(np.mean([r["best_epoch"] for r in a]))
    best_sh = float(np.mean([r["best_epoch"] for r in b]))
    gap_sp = float(np.mean([r["gap_last_pp"] for r in a]))
    gap_sh = float(np.mean([r["gap_last_pp"] for r in b]))
    d_best, d_gap = best_sp - best_sh, gap_sp - gap_sh
    cond_best = d_best <= -RS_BEST_EPOCH_MARGIN + _EPS
    cond_gap = d_gap >= RS_GAP_MARGIN_PP - _EPS
    return {"sp": sp, "sh": sh, "mean_best_epoch_sp": best_sp, "mean_best_epoch_sh": best_sh,
            "best_epoch_diff": d_best, "mean_gap_last_pp_sp": gap_sp, "mean_gap_last_pp_sh": gap_sh,
            "gap_last_diff_pp": d_gap, "best_epoch_margin": RS_BEST_EPOCH_MARGIN,
            "gap_margin_pp": RS_GAP_MARGIN_PP, "cond_best_epoch": bool(cond_best),
            "cond_gap": bool(cond_gap), "triggered": bool(cond_best or cond_gap)}


def _band(ax, s: pd.DataFrame, color: str, linestyle: str, label: str) -> None:
    ax.plot(s.index, s["mean"], color=color, linestyle=linestyle, marker="o", ms=2.5, label=label)
    ax.fill_between(s.index, s["min"], s["max"], color=color, alpha=0.15, linewidth=0)


def _plot(epoch_df: pd.DataFrame, group_order: list[str], out_dir: Path) -> list[str]:
    from g2s.analysis import plots
    plots.set_style()
    import matplotlib.pyplot as plt

    colors = plots.group_colors(group_order)
    written = []
    fig, axes = plots.facet_axes(len(group_order))
    for ax, g in zip(axes, group_order):
        sub = epoch_df[epoch_df["group"] == g]
        _band(ax, sub.groupby("epoch")["val_r1"].agg(["mean", "min", "max"]), colors[g], "-", "val R@1")
        tp = sub.dropna(subset=["trainprobe_r1"])
        if len(tp):
            _band(ax, tp.groupby("epoch")["trainprobe_r1"].agg(["mean", "min", "max"]), colors[g], ":",
                  "train-probe R@1")
        ax.set_title(g)
        ax.legend(loc="lower right")
    fig.supxlabel("epoch")
    fig.supylabel("R@1 (0-1)")
    written.append(plots.save_figure(fig, out_dir, "fig_overfit_curves.png").name)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for g in group_order:
        sub = epoch_df[(epoch_df["group"] == g)].dropna(subset=["retrieval_gap_pp"])
        if len(sub):
            _band(ax, sub.groupby("epoch")["retrieval_gap_pp"].agg(["mean", "min", "max"]), colors[g], "-", g)
    ax.axhline(0.0, color="#999999", linewidth=0.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("train-probe R@1 − val R@1 (pp)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    written.append(plots.save_figure(fig, out_dir, "fig_overfit_gap.png").name)
    return written


def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """Write ``overfit_epoch.csv``, ``overfit_run.csv``, ``overfit_group.csv`` and two figures.

    ``options``: ``groups`` (list of ``{name, runs}``), optional ``rs_rule: {sp, sh}`` (group names).
    """
    groups = _resolve_groups(cfg, runs, OPTION_KEYS)
    rs_opt = (cfg.get("options") or {}).get("rs_rule")
    names = [g for g, _ in groups]
    if rs_opt is not None:
        if not isinstance(rs_opt, dict) or set(rs_opt) != {"sp", "sh"}:
            raise ValueError(f"options.rs_rule must be {{sp, sh}}, got {rs_opt!r}")
        for k in ("sp", "sh"):
            if rs_opt[k] not in names:
                raise ValueError(f"options.rs_rule.{k}: {rs_opt[k]!r} is not a group")
        if rs_opt["sp"] == rs_opt["sh"]:
            raise ValueError("options.rs_rule: sp and sh must be different groups")

    epoch_parts, run_rows = [], []
    for gname, rs in groups:
        for r in rs:
            curves = run_curves(r)
            ident = {"run": r.name, "group": gname, "seed": int(r.config["seed"])}
            epoch_parts.append(curves.assign(**ident))
            run_rows.append({**ident, **run_summary(r, curves)})
    epoch_df = pd.concat(epoch_parts, ignore_index=True)[list(EPOCH_COLUMNS)]
    run_df = pd.DataFrame(run_rows, columns=list(RUN_COLUMNS))
    long = run_df.melt(id_vars=["run", "group", "seed"], value_vars=list(RUN_METRICS),
                       var_name="metric", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    group_df = _summarize(long, ["group", "metric"])

    out_dir = Path(out_dir)
    epoch_df.to_csv(out_dir / "overfit_epoch.csv", index=False, lineterminator="\n")
    run_df.to_csv(out_dir / "overfit_run.csv", index=False, lineterminator="\n")
    group_df.to_csv(out_dir / "overfit_group.csv", index=False, lineterminator="\n")
    figures = _plot(epoch_df, names, out_dir)
    summary = {"groups": {g: {"runs": [r.name for r in rs], "seeds": [int(r.config["seed"]) for r in rs],
                              "n_seeds": len(rs)} for g, rs in groups},
               "runs": run_rows, "group_summary": _records(group_df), "figures": figures}
    if rs_opt is not None:
        summary["rs_rule"] = rs_rule(run_rows, rs_opt["sp"], rs_opt["sh"])
    return summary
