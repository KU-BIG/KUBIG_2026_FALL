"""Parameter drift relative to pretrained CLIP (analysis A1).

Per trained block (``block<n>``, absolute index of the 24 blocks) and ``out`` (= post_layernorm):

- ``relative_drift`` = ||θ − θ0|| / ||θ0|| for each trained branch (shared / ground / satellite)
- ``gs_distance`` = ||θG − θS|| / ||θ0|| and ``update_cos`` = cos(θG − θ0, θS − θ0) on blocks
  trained by **both** separate branches (``branch = pair``); ``update_cos`` is None when an
  update is exactly zero

Blocks use only their 2-D weight matrices; ``out`` uses its 1-D LayerNorm parameters. All in
float64. θ0 is the pretrained CLIP vision model (``g2s.evaluate._pretrained_vision``) at the
checkpoint's ``backbone_revision``, loaded once per analysis.

Checkpoint keys ``branches.<b>.layers.{i}.*`` are block ``fork + i`` with
``fork = n_layers − max(g_depth, s_depth)`` (common to both branches; ``g2s.model``,
``g2s.analysis.probes.block_index``). Heads are not part of the drift.

How to read it: AdamW normalizes the update size per parameter, so a larger drift does not
mean that "more adaptation was needed". How much the representation changed is measured by
CKA, not here.

Reads ``ckpt_last.pt`` (``options.checkpoint: last``, default) or ``ckpt_best.pt`` with
``torch.load(weights_only=True)`` (``state`` and ``meta`` only). Val split only; CPU.

Spec: exp2 design §7-1, §12 A1; repo guide §2-4.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OPTION_KEYS = ("groups", "checkpoint")
CHECKPOINTS = ("last", "best")
BLOCK_PARAM_NDIM = 2            # blocks: weight matrices only (exp2 §12 A1)
HEAD_PREFIXES = ("ground_head.", "satellite_head.")
SEPARATE_BRANCHES = ("ground", "satellite")
DRIFT_COLUMNS = ("run", "group", "seed", "branch", "block", "metric", "value")
GROUP_COLUMNS = ("group", "branch", "block", "metric", "n_seeds", "mean", "min", "max")
_KEY = re.compile(r"^branches\.(shared|ground|satellite)\.(?:layers\.(\d+)|(post_layernorm))\.(.+)$")


# ---------------------------------------------------------------- shared helpers (per module)
def _check_finite(values: Any, where: str) -> None:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{where}: NaN or inf value")


def _resolve_groups(cfg: dict, runs: list, option_keys: tuple[str, ...]) -> list[tuple[str, list]]:
    """``options.groups`` -> [(name, [Run, ...])]; structure must match inside a group, seeds unique."""
    if cfg.get("split") != "val":
        raise ValueError(f"split must be 'val' (no test results are read), got {cfg.get('split')!r}")
    opts = cfg.get("options") or {}
    unknown = sorted(set(opts) - set(option_keys))
    if unknown:
        raise ValueError(f"options: unknown keys {unknown} (allowed {list(option_keys)})")
    groups = opts.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("options.groups must be a non-empty list of {name, runs}")
    by_name = {r.name: r for r in runs}
    seen_groups, seen_runs, out = set(), {}, []
    for g in groups:
        if not isinstance(g, dict) or set(g) != {"name", "runs"} or not isinstance(g["name"], str):
            raise ValueError(f"options.groups: each entry needs exactly name, runs; got {g!r}")
        name = g["name"]
        if name in seen_groups:
            raise ValueError(f"options.groups: group {name!r} listed twice")
        seen_groups.add(name)
        members = g["runs"]
        if not isinstance(members, list) or not members or not all(isinstance(m, str) for m in members):
            raise ValueError(f"options.groups: {name}.runs must be a non-empty list of run names")
        for m in members:
            if m not in by_name:
                raise ValueError(f"options.groups: {name} has run {m!r} that is not in 'runs'")
            if m in seen_runs:
                raise ValueError(f"options.groups: run {m} is in both {seen_runs[m]} and {name}")
            seen_runs[m] = name
        rs = [by_name[m] for m in members]
        shapes = {(r.config["tower"], int(r.config["g_depth"]), int(r.config["s_depth"])) for r in rs}
        if len(shapes) != 1:
            raise ValueError(f"options.groups: {name} mixes structures {sorted(shapes)} (tower, g_depth, s_depth)")
        seeds = [int(r.config["seed"]) for r in rs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"options.groups: {name} has a repeated seed {seeds}")
        out.append((name, rs))
    missing = [n for n in by_name if n not in seen_runs]
    if missing:
        raise ValueError(f"options.groups: runs not in any group: {missing}")
    return out


def _summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Seed summary of ``value`` per ``keys``: n_seeds, mean, min, max (None values skipped)."""
    rows = []
    for k, sub in df.groupby(keys, sort=False):
        v = sub["value"].dropna().to_numpy(dtype=np.float64)
        rows.append({**dict(zip(keys, k)), "n_seeds": int(v.size),
                     "mean": float(v.mean()) if v.size else None,
                     "min": float(v.min()) if v.size else None,
                     "max": float(v.max()) if v.size else None})
    return pd.DataFrame(rows, columns=[*keys, "n_seeds", "mean", "min", "max"])


def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe records (NaN -> None)."""
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
            for r in df.astype(object).to_dict("records")]


def _block_sort_key(block: str) -> tuple[int, int]:
    return (0, int(block[5:])) if block.startswith("block") else (1, 0)


# ---------------------------------------------------------------- checkpoint -> blocks
def load_trained(run: Any, which: str) -> tuple[dict, dict]:
    """``(state, meta)`` of ``ckpt_<which>.pt`` via ``torch.load(weights_only=True)``."""
    import torch
    if which not in CHECKPOINTS:
        raise ValueError(f"options.checkpoint must be one of {list(CHECKPOINTS)}, got {which!r}")
    ckpt = torch.load(run.ckpt_path(which), map_location="cpu", weights_only=True)
    return ckpt["state"], ckpt["meta"]


def branch_blocks(state: dict, fork: int) -> dict[str, dict[str, dict[str, Any]]]:
    """branch -> block -> {HF key of the pretrained model: tensor}. Heads are skipped;
    any other non-branch key (e.g. visual_projection) raises ``ValueError``."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, t in state.items():
        if key.startswith(HEAD_PREFIXES):
            continue
        m = _KEY.match(key)
        if m is None:
            raise ValueError(f"checkpoint key {key!r} has no pretrained counterpart in the drift map")
        branch, layer, _, rest = m.groups()
        if layer is not None:
            n = fork + int(layer)
            block, hf = f"block{n}", f"vision_model.encoder.layers.{n}.{rest}"
        else:
            block, hf = "out", f"vision_model.post_layernorm.{rest}"
        out.setdefault(branch, {}).setdefault(block, {})[hf] = t
    return out


def _flat(tensors: dict[str, Any], block: str) -> tuple[list[str], Any]:
    """Selected keys (sorted) and their float64 concatenation."""
    import torch
    keys = sorted(k for k, t in tensors.items() if block == "out" or t.ndim == BLOCK_PARAM_NDIM)
    if not keys:
        raise ValueError(f"{block}: no parameters to compare")
    return keys, torch.cat([tensors[k].detach().double().flatten() for k in keys])


def block_drift(state: dict, meta: dict, ref_state: dict, n_layers: int, run_name: str = "run") -> list[dict]:
    """Drift rows ``{branch, block, metric, value}`` of one checkpoint against ``ref_state``."""
    import torch
    g, s = int(meta["g_depth"]), int(meta["s_depth"])
    if max(g, s) == 0:
        raise ValueError(f"{run_name}: depth 0 run (E0) has no trained backbone block")
    fork = n_layers - max(g, s)
    blocks = branch_blocks(state, fork)
    flat: dict[tuple[str, str], tuple[list[str], Any]] = {}
    ref_flat: dict[str, Any] = {}
    rows: list[dict] = []
    for branch in sorted(blocks):
        for block in sorted(blocks[branch], key=_block_sort_key):
            tensors = blocks[branch][block]
            for k, t in tensors.items():
                if k not in ref_state:
                    raise ValueError(f"{run_name}: {branch}/{block}: {k} not in the pretrained model")
                if tuple(t.shape) != tuple(ref_state[k].shape):
                    raise ValueError(f"{run_name}: {branch}/{block}: {k} shape {tuple(t.shape)} != "
                                     f"pretrained {tuple(ref_state[k].shape)}")
                if not bool(torch.isfinite(t).all()):
                    raise ValueError(f"{run_name}: {branch}/{block}: {k} has NaN or inf")
            keys, theta = _flat(tensors, block)
            theta0 = torch.cat([ref_state[k].detach().double().flatten() for k in keys])
            n0 = float(theta0.norm())
            rel = float((theta - theta0).norm()) / n0 if n0 > 0 else math.inf
            _check_finite(rel, f"{run_name}: {branch}/{block} relative_drift")
            flat[(branch, block)] = (keys, theta)
            ref_flat[block] = (theta0, n0)
            rows.append({"branch": branch, "block": block, "metric": "relative_drift", "value": rel})
    if set(blocks) == set(SEPARATE_BRANCHES):
        common = sorted(set(blocks["ground"]) & set(blocks["satellite"]), key=_block_sort_key)
        for block in common:
            kg, tg = flat[("ground", block)]
            ks, ts = flat[("satellite", block)]
            if kg != ks:
                raise ValueError(f"{run_name}: {block}: ground and satellite keys differ")
            theta0, n0 = ref_flat[block]
            gs = float((tg - ts).norm()) / n0
            ug, us = tg - theta0, ts - theta0
            ng, ns = float(ug.norm()), float(us.norm())
            cos = None if ng == 0 or ns == 0 else float(torch.dot(ug, us)) / (ng * ns)
            _check_finite(gs, f"{run_name}: pair/{block} gs_distance")
            if cos is not None:
                _check_finite(cos, f"{run_name}: pair/{block} update_cos")
            rows.append({"branch": "pair", "block": block, "metric": "gs_distance", "value": gs})
            rows.append({"branch": "pair", "block": block, "metric": "update_cos", "value": cos})
    return rows


# ---------------------------------------------------------------- figures
def _plot(df: pd.DataFrame, group_order: list[str], out_dir: Path) -> list[str]:
    from g2s.analysis import plots
    plots.set_style()
    import matplotlib.pyplot as plt

    blocks = sorted(df["block"].unique(), key=_block_sort_key)
    x = {b: i for i, b in enumerate(blocks)}
    stats = df.groupby(["group", "branch", "block", "metric"])["value"].agg(["mean", "min", "max"]).reset_index()
    written = []

    rel = stats[stats.metric == "relative_drift"]
    fig, axes = plots.facet_axes(len(group_order))
    for ax, g in zip(axes, group_order):
        sub = rel[rel.group == g]
        for branch in ("shared", "ground", "satellite"):
            b = sub[sub.branch == branch].set_index("block").reindex(blocks)   # untrained block -> gap
            if b["mean"].notna().any():
                xs = np.arange(len(blocks))
                ax.plot(xs, b["mean"].to_numpy(float), marker="o", ms=3, color=plots.BRANCH_COLORS[branch],
                        linestyle=plots.BRANCH_LINESTYLES[branch], label=branch)
                ax.fill_between(xs, b["min"].to_numpy(float), b["max"].to_numpy(float),
                                color=plots.BRANCH_COLORS[branch], alpha=0.15, linewidth=0)
        ax.set_title(g)
        ax.legend(loc="upper left")
    for ax in axes:
        ax.set_xticks(range(len(blocks)), blocks, rotation=45)
    fig.supxlabel("block")
    fig.supylabel("relative drift ||θ−θ0|| / ||θ0||")
    written.append(plots.save_figure(fig, out_dir, "fig_drift_relative.png").name)

    pair = stats[stats.branch == "pair"]
    colors = plots.group_colors(group_order)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, metric, label in ((a1, "gs_distance", "||θG−θS|| / ||θ0||"), (a2, "update_cos", "cos(θG−θ0, θS−θ0)")):
        for g in group_order:
            b = pair[(pair.group == g) & (pair.metric == metric)].set_index("block").reindex(blocks)
            if b["mean"].notna().any():
                xs = np.arange(len(blocks))
                ax.plot(xs, b["mean"].to_numpy(float), marker="o", ms=3, color=colors[g], label=g)
                ax.fill_between(xs, b["min"].to_numpy(float), b["max"].to_numpy(float),
                                color=colors[g], alpha=0.15, linewidth=0)
        ax.set_xticks(range(len(blocks)), blocks, rotation=45)
        ax.set_title(metric)
        ax.set_ylabel(label)
    if a2.get_legend_handles_labels()[0]:
        a2.legend()
    written.append(plots.save_figure(fig, out_dir, "fig_drift_pair.png").name)
    return written


# ---------------------------------------------------------------- run
def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """Write ``drift.csv``, ``drift_group.csv`` and two figures to ``out_dir``; return a summary dict.

    ``options``: ``groups`` (list of ``{name, runs}``), ``checkpoint`` (``last`` / ``best``).
    Structure and seed come from ``run.config``; the checkpoint meta must agree. E0 (depth 0)
    and runs with a different backbone / revision are refused.
    """
    from g2s.evaluate import _pretrained_vision   # lazy: loads torch and transformers

    groups = _resolve_groups(cfg, runs, OPTION_KEYS)
    which = (cfg.get("options") or {}).get("checkpoint", "last")
    if which not in CHECKPOINTS:
        raise ValueError(f"options.checkpoint must be one of {list(CHECKPOINTS)}, got {which!r}")
    for _, rs in groups:                                   # refuse E0 before loading anything
        for r in rs:
            if max(int(r.config["g_depth"]), int(r.config["s_depth"])) == 0:
                raise ValueError(f"{r.name}: depth 0 run (E0) has no trained backbone block")
    hf_cache = cfg["runtime"]["paths"]["hf_cache"]

    ref_state, ref_id, n_layers = None, None, None
    rows: list[dict] = []
    for gname, rs in groups:
        for r in rs:
            state, meta = load_trained(r, which)
            for k in ("tower", "g_depth", "s_depth"):
                if meta.get(k) != r.config[k]:
                    raise ValueError(f"{r.name}: checkpoint meta {k}={meta.get(k)!r} != config.yaml {r.config[k]!r}")
            rid = (meta["backbone"], meta["backbone_revision"])
            if ref_state is None:
                vision = _pretrained_vision(rid[0], rid[1], hf_cache)
                ref_state = {k: v for k, v in vision.state_dict().items()}
                n_layers = len(vision.vision_model.encoder.layers)
                ref_id = rid
                del vision
            elif rid != ref_id:
                raise ValueError(f"{r.name}: backbone/revision {rid} differs from {ref_id}; θ0 must be the same")
            for row in block_drift(state, meta, ref_state, n_layers, r.name):
                rows.append({"run": r.name, "group": gname, "seed": int(r.config["seed"]), **row})
            del state

    df = pd.DataFrame(rows, columns=list(DRIFT_COLUMNS))
    df["value"] = pd.to_numeric(df["value"], errors="raise")          # None (update_cos only) -> NaN
    group_df = _summarize(df, ["group", "branch", "block", "metric"])
    out_dir = Path(out_dir)
    df.to_csv(out_dir / "drift.csv", index=False, lineterminator="\n")
    group_df.to_csv(out_dir / "drift_group.csv", index=False, lineterminator="\n")
    figures = _plot(df, [g for g, _ in groups], out_dir)
    return {"checkpoint": which, "backbone": ref_id[0], "backbone_revision": ref_id[1], "n_layers": n_layers,
            "groups": {g: {"runs": [r.name for r in rs], "seeds": [int(r.config["seed"]) for r in rs],
                           "n_seeds": len(rs)} for g, rs in groups},
            "group_summary": _records(group_df), "figures": figures}
