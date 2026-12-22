"""Shared statistics: 3-seed exploratory decision rule, landmark-level bootstrap.

Analyses use these functions instead of re-implementing statistics (repo guide §2-4).
The decision rule is an exploratory rule fixed before seeing data (protocol A3,
exp2 design §3-4); the bootstrap interval is auxiliary.

Units: every metric value here is in percent (0-100) and every delta in percentage
points (pp), like the official ``Recall@k`` / ``mAP``.

This module does not import torch (the test path imports ``g2s.evaluate`` lazily).

Spec: repo guide §2-4; protocol A1-A3; exp2 design §3-2, §3-4, §11-3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DECISION_METRICS = ("R@1", "mAP@1k")      # test decision metrics (exp2 §3-4)
AUXILIARY_METRICS = ("full_R@1",)         # test auxiliary metric (exp2 §3-4, §11-3)
VAL_METRICS = ("R@1", "MRR")              # val: reference only (H8: selection is val, decision is test)
SPLIT_METRICS = {"test": DECISION_METRICS + AUXILIARY_METRICS, "val": VAL_METRICS}
MIN_THRESHOLD_PP = 1.0                    # protocol A3: |mean(delta)| must exceed max(sigma, 1.0pp)
REQUIRED_SEEDS = (427, 428, 429)          # protocol T15: the rule applies only to these 3 seeds
OFFICIAL_TOL_PP = 0.05                    # max |query mean - official value| before we refuse
AP_TOPK = 1000                            # = g2s.evaluate.TEST_TOPK (official mAP cutoff, protocol A1)
OPTION_KEYS = ("n_boot", "boot_seed", "e0_runs", "comparisons")
_BOOT_CHUNK = 500                         # bootstrap replicates drawn at once (500 x 1000 int64 = 4 MB)

SEED_VALUES_COLUMNS = ("comparison", "metric", "role", "seed", "a_run", "b_run", "a", "b", "delta")
DECISION_COLUMNS = ("comparison", "metric", "role", "n_seeds", "mean_delta", "std_delta", "sigma_e0",
                    "sigma", "threshold", "boot_lo", "boot_hi", "verdict")


# ---------------------------------------------------------------- per-query values
def per_query_values(ranks: pd.DataFrame, split: str) -> dict[str, np.ndarray]:
    """Per-query metric values (percent) from a ``ranks.csv`` table.

    These values are used only for the bootstrap and for checking against the official
    numbers. They do not replace the official metrics (H2): representative test values
    always come from ``metrics_official.json``.

    - test: ``R@1 = 100 * (rank_official <= 1)``; ``mAP@1k = 100 * AP`` with AP restored from
      the ranks (one positive per landmark in the gallery, official ``_average_precision``):
      ``rank_full > 1000 -> 0``, ``rank_official == 1 -> 1``, else ``1 / (2 * rank_official)``;
      ``full_R@1 = 100 * (rank_full <= 1)``
    - val: ``R@1 = 100 * (rank_official <= 1)``, ``MRR = 100 / rank_full``

    ``ValueError`` for another split, an empty table or ranks < 1.
    """
    if split not in SPLIT_METRICS:
        raise ValueError(f"split must be one of {list(SPLIT_METRICS)}, got {split!r}")
    if len(ranks) == 0:
        raise ValueError("ranks table is empty")
    r_off = np.asarray(ranks["rank_official"], dtype=np.int64)
    r_full = np.asarray(ranks["rank_full"], dtype=np.int64)
    if r_off.min() < 1 or r_full.min() < 1:
        raise ValueError("ranks are 1-based; found a rank < 1")
    r1 = 100.0 * (r_off <= 1)
    if split == "val":
        return {"R@1": r1, "MRR": 100.0 / r_full}
    ap = np.where(r_off == 1, 1.0, 1.0 / (2.0 * r_off))
    ap = np.where(r_full > AP_TOPK, 0.0, ap)       # positive cut off by the top-1000 list
    return {"R@1": r1, "mAP@1k": 100.0 * ap, "full_R@1": 100.0 * (r_full <= 1)}


# ---------------------------------------------------------------- decision rule
def _sample_std(x: Any) -> float | None:
    """Sample standard deviation (ddof=1); None for fewer than 2 values (no NaN in JSON)."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.std(x, ddof=1)) if x.size >= 2 else None


def paired_delta(a_by_seed: dict[int, float], b_by_seed: dict[int, float], sigma_e0: float) -> dict[str, Any]:
    """Seed-wise paired deltas (a - b, pp), mean, sigma and the exploratory decision rule.

    sigma = max(sigma_e0, sample std of the deltas), ddof=1; threshold = max(sigma, 1.0pp).
    Only with seeds exactly {427, 428, 429}:
    ``a_better`` if all deltas > 0 and mean > threshold, ``b_better`` if all < 0 and
    mean < -threshold, else ``inconclusive`` (all comparisons strict). Any other seed set
    gives ``trend_only``. With one seed ``std_delta`` is None.
    This is an exploratory rule, not a hypothesis test.

    ``ValueError`` if the two sides have different seed sets or no seeds.

    Spec: protocol A3; exp2 design §3-4.
    """
    if set(a_by_seed) != set(b_by_seed):
        raise ValueError(f"seed sets differ: a {sorted(a_by_seed)} vs b {sorted(b_by_seed)}")
    if not a_by_seed:
        raise ValueError("no seeds to compare")
    seeds = sorted(int(s) for s in a_by_seed)
    a = [float(a_by_seed[s]) for s in seeds]
    b = [float(b_by_seed[s]) for s in seeds]
    delta = [x - y for x, y in zip(a, b)]
    mean = float(np.mean(delta))
    std = _sample_std(delta)
    sigma = max(float(sigma_e0), std if std is not None else 0.0)
    threshold = max(sigma, MIN_THRESHOLD_PP)
    if tuple(seeds) != REQUIRED_SEEDS:
        verdict = "trend_only"
    elif all(d > 0 for d in delta) and mean > threshold:
        verdict = "a_better"
    elif all(d < 0 for d in delta) and mean < -threshold:
        verdict = "b_better"
    else:
        verdict = "inconclusive"
    return {"seeds": seeds, "a": a, "b": b, "delta": delta, "n_seeds": len(seeds),
            "mean_delta": mean, "std_delta": std, "sigma_e0": float(sigma_e0),
            "sigma": sigma, "threshold": threshold, "verdict": verdict}


# ---------------------------------------------------------------- bootstrap
def landmark_bootstrap(values: Any, landmark_ids: Any, n_boot: int, seed: int) -> dict[str, float]:
    """Bootstrap 95% interval resampling whole landmarks (official ``query_id`` = landmark id).

    Each replicate draws the landmarks with replacement and keeps all queries of each drawn
    landmark. The statistic is ``sum(values) / number of queries`` (query-weighted, like
    the official metrics), not a mean of landmark means. Computed from per-landmark sums
    and counts, ``_BOOT_CHUNK`` replicates at a time, so memory stays small.

    Only ``np.random.default_rng(seed)`` is used (no global RNG). Returns ``mean`` (statistic
    on the full sample), ``lo`` (2.5%), ``hi`` (97.5%), ``n_landmarks``, ``n_queries``, ``n_boot``.

    Spec: protocol A3 (auxiliary interval); exp2 design §3-4.
    """
    v = np.asarray(values, dtype=np.float64)
    lid = np.asarray(landmark_ids)
    if v.ndim != 1 or v.size == 0:
        raise ValueError(f"values must be a non-empty 1-D array, got shape {v.shape}")
    if lid.shape != v.shape:
        raise ValueError(f"landmark_ids shape {lid.shape} != values shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    _, inverse = np.unique(lid, return_inverse=True)
    sums = np.bincount(inverse, weights=v)                     # [L]
    counts = np.bincount(inverse).astype(np.float64)           # [L]
    n_lm = len(sums)
    rng = np.random.default_rng(seed)
    stats = np.empty(int(n_boot), dtype=np.float64)
    for start in range(0, int(n_boot), _BOOT_CHUNK):
        m = min(_BOOT_CHUNK, int(n_boot) - start)
        idx = rng.integers(0, n_lm, size=(m, n_lm))            # [m, L]
        stats[start:start + m] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": float(v.sum() / v.size), "lo": float(lo), "hi": float(hi),
            "n_landmarks": int(n_lm), "n_queries": int(v.size), "n_boot": int(n_boot)}


def group_aggregate(df: Any, by: list[str], metric: str) -> Any:
    """Aggregate a per-query metric by group columns (e.g. category)."""
    raise NotImplementedError


# ---------------------------------------------------------------- run (stats analysis)
def _check_options(cfg: dict, names: list[str]) -> dict:
    split = cfg.get("split")
    if split not in SPLIT_METRICS:
        raise ValueError(f"stats: split must be one of {list(SPLIT_METRICS)}, got {split!r}")
    opts = cfg.get("options") or {}
    unknown = sorted(set(opts) - set(OPTION_KEYS))
    missing = [k for k in OPTION_KEYS if k not in opts]
    if unknown or missing:
        raise ValueError(f"stats options: unknown {unknown}, missing {missing} (allowed {list(OPTION_KEYS)})")
    for k in ("n_boot", "boot_seed"):
        if isinstance(opts[k], bool) or not isinstance(opts[k], int):
            raise ValueError(f"stats options: {k} must be int, got {opts[k]!r}")
    if opts["n_boot"] < 1:
        raise ValueError("stats options: n_boot must be >= 1")
    known = set(names)

    def check_list(what: str, value: Any) -> list[str]:
        if not isinstance(value, list) or not value or not all(isinstance(x, str) for x in value):
            raise ValueError(f"stats options: {what} must be a non-empty list of run names")
        if len(set(value)) != len(value):
            raise ValueError(f"stats options: {what} lists a run twice")
        absent = [x for x in value if x not in known]
        if absent:
            raise ValueError(f"stats options: {what} has runs not in 'runs': {absent}")
        return value

    check_list("e0_runs", opts["e0_runs"])
    comps = opts["comparisons"]
    if not isinstance(comps, list) or not comps:
        raise ValueError("stats options: comparisons must be a non-empty list")
    seen = set()
    for c in comps:
        if not isinstance(c, dict) or set(c) != {"name", "a", "b"}:
            raise ValueError(f"stats options: each comparison needs exactly name, a, b; got {c!r}")
        if not isinstance(c["name"], str) or c["name"] in seen:
            raise ValueError(f"stats options: comparison name missing or duplicated: {c['name']!r}")
        seen.add(c["name"])
        check_list(f"{c['name']}.a", c["a"])
        check_list(f"{c['name']}.b", c["b"])
    return opts


def _seed_map(names: list[str], by_name: dict, what: str) -> dict[int, str]:
    """seed (from config.yaml) -> run name; ``ValueError`` if a seed repeats."""
    out: dict[int, str] = {}
    for n in names:
        s = int(by_name[n].config["seed"])
        if s in out:
            raise ValueError(f"stats: {what} has two runs with seed {s}: {out[s]}, {n}")
        out[s] = n
    return out


def _run_values(run: Any, split: str) -> tuple[dict[str, np.ndarray], dict[str, float], pd.DataFrame]:
    """(per-query values, representative values, ids) for one run."""
    ranks = run.ranks(split)
    per_q = per_query_values(ranks, split)
    ids = ranks[["query_image_id", "landmark_id"]].reset_index(drop=True)
    if split == "val":
        return per_q, {m: float(v.mean()) for m, v in per_q.items()}, ids
    from g2s.evaluate import full_gallery_recall   # lazy: g2s.evaluate imports torch

    official = run.metrics_official(split)
    rep = {"R@1": float(official["Recall@1"]), "mAP@1k": float(official["mAP"])}
    rank_full = np.asarray(run.retrieval_official(split)["rank_of_first_correct"])
    rep["full_R@1"] = float(full_gallery_recall(rank_full, (1,))["full_R@1"])
    for m, v in rep.items():
        diff = float(per_q[m].mean()) - v
        if abs(diff) > OFFICIAL_TOL_PP:
            raise ValueError(f"stats: {run.name} {m}: query mean {per_q[m].mean():.4f} differs from the "
                             f"official value {v:.4f} by {diff:+.4f}pp (> {OFFICIAL_TOL_PP}pp)")
    return per_q, rep, ids


def _role(split: str, metric: str) -> str:
    if split == "val":
        return "reference"
    return "decision" if metric in DECISION_METRICS else "auxiliary"


def _csv_value(v: Any) -> Any:
    return "" if v is None else v


def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """Exploratory 3-seed decision and landmark bootstrap for each comparison.

    ``cfg["options"]``: ``n_boot``, ``boot_seed``, ``e0_runs`` (the 3 E0 runs, seeds 427-429),
    ``comparisons`` (list of ``{name, a, b}``, a/b = run name lists paired by
    ``run.config["seed"]``; delta = a - b). Runs are never matched by name.

    Representative values: test uses ``metrics_official.json`` (``Recall@1``, ``mAP``) as-is
    and ``full_R@1`` from ``retrieval_official.csv`` ``rank_of_first_correct``; the
    per-query means must agree within 0.05pp. val uses ``ranks.csv`` (reference only).
    ``sigma_e0`` = sample std of the E0 values per metric. The bootstrap input is the
    seed mean of per-query a - b; all runs must list the same (query_image_id, landmark_id)
    in the same order.

    Roles: test ``R@1`` / ``mAP@1k`` = decision, ``full_R@1`` = auxiliary; val = reference.
    ``metric_disagreement`` (test only) is true when the two decision verdicts differ.

    Writes ``seed_values.csv`` and ``decision.csv`` to ``out_dir`` and returns a JSON-safe dict.
    This is an exploratory decision rule (protocol A3), reported with all seed values.

    Spec: protocol A3; exp2 design §3-2, §3-4.
    """
    split = cfg.get("split")
    by_name = {r.name: r for r in runs}
    opts = _check_options(cfg, list(by_name))
    metrics = SPLIT_METRICS[split]
    e0 = _seed_map(opts["e0_runs"], by_name, "e0_runs")
    if tuple(sorted(e0)) != REQUIRED_SEEDS:
        raise ValueError(f"stats: e0_runs seeds must be {list(REQUIRED_SEEDS)}, got {sorted(e0)}")

    used = list(dict.fromkeys(opts["e0_runs"] + [n for c in opts["comparisons"] for n in c["a"] + c["b"]]))
    per_q: dict[str, dict[str, np.ndarray]] = {}
    rep: dict[str, dict[str, float]] = {}
    ids0: pd.DataFrame | None = None
    for name in used:
        per_q[name], rep[name], ids = _run_values(by_name[name], split)
        if ids0 is None:
            ids0, first = ids, name
        elif not ids.equals(ids0):
            raise ValueError(f"stats: {name} has a different (query_image_id, landmark_id) order than {first}; "
                             "runs must come from the same query set in the same order")
    landmark_ids = ids0["landmark_id"].to_numpy()

    sigma_e0 = {m: _sample_std([rep[e0[s]][m] for s in REQUIRED_SEEDS]) for m in metrics}
    seed_rows, decision_rows = [], []
    summary: dict[str, Any] = {"split": split, "n_boot": opts["n_boot"], "boot_seed": opts["boot_seed"],
                               "sigma_e0": sigma_e0, "comparisons": {}}
    for c in opts["comparisons"]:
        a_map = _seed_map(c["a"], by_name, f"{c['name']}.a")
        b_map = _seed_map(c["b"], by_name, f"{c['name']}.b")
        if set(a_map) != set(b_map):
            raise ValueError(f"stats: {c['name']}: seed sets differ: a {sorted(a_map)} vs b {sorted(b_map)}")
        seeds = sorted(a_map)
        out_metrics: dict[str, Any] = {}
        for m in metrics:
            pd_res = paired_delta({s: rep[a_map[s]][m] for s in seeds},
                                  {s: rep[b_map[s]][m] for s in seeds}, sigma_e0[m])
            diff = np.mean([per_q[a_map[s]][m] - per_q[b_map[s]][m] for s in seeds], axis=0)   # [Nq]
            boot = landmark_bootstrap(diff, landmark_ids, opts["n_boot"], opts["boot_seed"])
            role = _role(split, m)
            out_metrics[m] = {**pd_res, "role": role, "a_runs": [a_map[s] for s in seeds],
                              "b_runs": [b_map[s] for s in seeds], "boot_mean": boot["mean"],
                              "boot_lo": boot["lo"], "boot_hi": boot["hi"],
                              "n_landmarks": boot["n_landmarks"], "n_queries": boot["n_queries"]}
            for s, a, b, d in zip(seeds, pd_res["a"], pd_res["b"], pd_res["delta"]):
                seed_rows.append({"comparison": c["name"], "metric": m, "role": role, "seed": s,
                                  "a_run": a_map[s], "b_run": b_map[s], "a": a, "b": b, "delta": d})
            decision_rows.append({"comparison": c["name"], "metric": m, "role": role,
                                  **{k: _csv_value(pd_res[k]) for k in
                                     ("n_seeds", "mean_delta", "std_delta", "sigma_e0", "sigma", "threshold")},
                                  "boot_lo": boot["lo"], "boot_hi": boot["hi"], "verdict": pd_res["verdict"]})
        disagreement = (out_metrics["R@1"]["verdict"] != out_metrics["mAP@1k"]["verdict"]
                        if split == "test" else None)
        summary["comparisons"][c["name"]] = {"metric_disagreement": disagreement, "metrics": out_metrics}

    out_dir = Path(out_dir)
    pd.DataFrame(seed_rows, columns=list(SEED_VALUES_COLUMNS)).to_csv(
        out_dir / "seed_values.csv", index=False, lineterminator="\n")
    pd.DataFrame(decision_rows, columns=list(DECISION_COLUMNS)).to_csv(
        out_dir / "decision.csv", index=False, lineterminator="\n")
    return summary
