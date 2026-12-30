"""Gradient conflict between the Ground and Satellite paths of a shared branch (analysis A2).

Reads ``probe_gradconflict.csv`` (``step, block, cos, norm_g, norm_s``; written by
``g2s.analysis.probes.GradConflictProbe`` every ``grad_probe_every`` steps, per trained block
and for ``block = "all"``) and maps each probe step to its epoch through ``log_step.csv``.

Outputs, per run and block:

- ``gradconflict_epoch.csv``: mean cos per epoch (``cos_mean``, ``n_steps``)
- ``gradconflict_block.csv``: ``cos_mean`` over all probe steps, ``neg_frac`` (share of cos < 0),
  ``cos_last5`` (epochs >= E − 4, E = last epoch in ``log_step``), ``norm_ratio_median``
  (median of norm_g / norm_s over rows with norm_s > 0; None if there is none), ``n_steps``
- ``gradconflict_group.csv``: seed summary (n_seeds, mean, min, max) per group, block, metric

``block = "all"`` (all trained parameters together) is summarized only from its own rows; no
average over blocks is made. Only shared runs with g_depth > 0 have a probe. This module gives
numbers and figures only: it does not decide whether there "is" a conflict.

Val split only (no evaluation results are read); CPU.

Spec: exp2 design §10-3, §12 A2; repo guide §2-4.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from g2s.analysis.drift import _check_finite, _records, _resolve_groups, _summarize

OPTION_KEYS = ("groups",)
LAST_EPOCHS = 5
PROBE_VALUE_COLUMNS = ("cos", "norm_g", "norm_s")
EPOCH_COLUMNS = ("run", "group", "seed", "block", "epoch", "cos_mean", "n_steps")
BLOCK_COLUMNS = ("run", "group", "seed", "block", "cos_mean", "neg_frac", "cos_last5",
                 "norm_ratio_median", "n_steps")
BLOCK_METRICS = ("cos_mean", "neg_frac", "cos_last5", "norm_ratio_median")


def _block_key(block: str) -> tuple[int, int]:
    if block.startswith("block"):
        return (0, int(block[5:]))
    return (1, 0) if block == "out" else (2, 0)          # "all" last


def probe_with_epoch(run) -> tuple[pd.DataFrame, int]:
    """Probe rows with an ``epoch`` column, and the last epoch of ``log_step``."""
    probe = run.probe_gradconflict()
    if probe is None:
        raise ValueError(f"{run.name}: probe_gradconflict.csv not found (grad_probe_every was 0?)")
    if probe.empty:
        raise ValueError(f"{run.name}: probe_gradconflict.csv has no rows")
    for col in PROBE_VALUE_COLUMNS:
        _check_finite(probe[col], f"{run.name}: probe_gradconflict.csv column {col}")
    log = run.log_step()[["step", "epoch"]]
    _check_finite(log["step"], f"{run.name}: log_step.csv column step")
    _check_finite(log["epoch"], f"{run.name}: log_step.csv column epoch")
    if log["step"].duplicated().any():
        raise ValueError(f"{run.name}: log_step.csv has a repeated step")
    missing = sorted(set(probe["step"]) - set(log["step"]))
    if missing:
        raise ValueError(f"{run.name}: probe steps not in log_step.csv: {missing[:5]}")
    df = probe.merge(log, on="step", how="left", validate="many_to_one")
    df["epoch"] = df["epoch"].astype(int)
    return df, int(log["epoch"].max())


def summarize_run(df: pd.DataFrame, last_epoch: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(epoch rows, block rows) of one run's probe (``probe_with_epoch`` output)."""
    blocks = sorted(df["block"].unique(), key=_block_key)
    epoch_rows, block_rows = [], []
    for block in blocks:
        b = df[df["block"] == block]
        for ep, e in b.groupby("epoch", sort=True):
            epoch_rows.append({"block": block, "epoch": int(ep), "cos_mean": float(e["cos"].mean()),
                               "n_steps": int(len(e))})
        last = b[b["epoch"] >= last_epoch - (LAST_EPOCHS - 1)]
        pos = b[b["norm_s"] > 0]
        block_rows.append({
            "block": block,
            "cos_mean": float(b["cos"].mean()),
            "neg_frac": float((b["cos"] < 0).mean()),
            "cos_last5": float(last["cos"].mean()) if len(last) else None,
            "norm_ratio_median": float((pos["norm_g"] / pos["norm_s"]).median()) if len(pos) else None,
            "n_steps": int(len(b)),
        })
    return pd.DataFrame(epoch_rows), pd.DataFrame(block_rows)


def _plot(epoch_df: pd.DataFrame, block_df: pd.DataFrame, group_order: list[str], out_dir: Path) -> list[str]:
    from g2s.analysis import plots
    plots.set_style()
    import matplotlib.pyplot as plt

    colors = plots.group_colors(group_order)
    written = []

    fig, ax = plt.subplots(figsize=(6, 3.4))
    a = epoch_df[epoch_df["block"] == "all"]
    for g in group_order:
        s = a[a["group"] == g].groupby("epoch")["cos_mean"].agg(["mean", "min", "max"])
        if len(s):
            ax.plot(s.index, s["mean"], marker="o", ms=3, color=colors[g], label=g)
            ax.fill_between(s.index, s["min"], s["max"], color=colors[g], alpha=0.15, linewidth=0)
    ax.axhline(0.0, color="#999999", linewidth=0.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("cos(grad G-path, grad S-path), all blocks")
    ax.legend()
    written.append(plots.save_figure(fig, out_dir, "fig_gradconflict_epoch.png").name)

    b = block_df[block_df["block"] != "all"]
    blocks = sorted(b["block"].unique(), key=_block_key)
    xs = np.arange(len(blocks))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, metric, label in ((axes[0], "cos_mean", "mean cos"), (axes[1], "norm_ratio_median", "median norm_g / norm_s")):
        for g in group_order:
            s = (b[b["group"] == g].groupby("block")[metric].agg(["mean", "min", "max"]).reindex(blocks))
            if s["mean"].notna().any():
                ax.plot(xs, s["mean"].to_numpy(float), marker="o", ms=3, color=colors[g], label=g)
                ax.fill_between(xs, s["min"].to_numpy(float), s["max"].to_numpy(float),
                                color=colors[g], alpha=0.15, linewidth=0)
        ax.set_xticks(xs, blocks, rotation=45)
        ax.set_ylabel(label)
    axes[0].axhline(0.0, color="#999999", linewidth=0.8)
    axes[1].axhline(1.0, color="#999999", linewidth=0.8)
    axes[0].legend()
    written.append(plots.save_figure(fig, out_dir, "fig_gradconflict_block.png").name)
    return written


def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """Write the three CSVs and two figures to ``out_dir``; return a summary dict.

    ``options.groups``: list of ``{name, runs}``. Every run must be shared with g_depth > 0
    and have a probe file.
    """
    groups = _resolve_groups(cfg, runs, OPTION_KEYS)
    for _, rs in groups:
        for r in rs:
            if r.config["tower"] != "shared" or int(r.config["g_depth"]) <= 0:
                raise ValueError(f"{r.name}: gradient conflict needs a shared run with g_depth > 0 "
                                 f"(tower={r.config['tower']}, g_depth={r.config['g_depth']})")
    epoch_parts, block_parts = [], []
    for gname, rs in groups:
        for r in rs:
            df, last_epoch = probe_with_epoch(r)
            ep, bl = summarize_run(df, last_epoch)
            ident = {"run": r.name, "group": gname, "seed": int(r.config["seed"])}
            epoch_parts.append(ep.assign(**ident))
            block_parts.append(bl.assign(**ident))
    epoch_df = pd.concat(epoch_parts, ignore_index=True)[list(EPOCH_COLUMNS)]
    block_df = pd.concat(block_parts, ignore_index=True)[list(BLOCK_COLUMNS)]
    long = block_df.melt(id_vars=["run", "group", "seed", "block"], value_vars=list(BLOCK_METRICS),
                         var_name="metric", value_name="value")
    long["order"] = long["block"].map(_block_key)
    long = long.sort_values(["order"], kind="stable").drop(columns="order")
    group_df = _summarize(long, ["group", "block", "metric"])

    out_dir = Path(out_dir)
    epoch_df.to_csv(out_dir / "gradconflict_epoch.csv", index=False, lineterminator="\n")
    block_df.to_csv(out_dir / "gradconflict_block.csv", index=False, lineterminator="\n")
    group_df.to_csv(out_dir / "gradconflict_group.csv", index=False, lineterminator="\n")
    figures = _plot(epoch_df, block_df, [g for g, _ in groups], out_dir)
    return {"last_epochs": LAST_EPOCHS,
            "groups": {g: {"runs": [r.name for r in rs], "seeds": [int(r.config["seed"]) for r in rs],
                           "n_seeds": len(rs)} for g, rs in groups},
            "group_summary": _records(group_df), "figures": figures}
