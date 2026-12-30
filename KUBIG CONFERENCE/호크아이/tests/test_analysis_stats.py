"""Tests for g2s.analysis.stats (decision rule, AP restoration, landmark bootstrap, run).

Synthetic run folders written with RunWriter under tmp_path only. ``make_run`` is also
used by test_run_analysis.py and test_add_result.py.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from g2s.analysis import stats as S
from g2s.artifacts import META_VERSION_KEYS, RANKS_COLUMNS, Run, RunWriter

REPO = Path(__file__).resolve().parents[1]
SEEDS = (427, 428, 429)


# ---------------------------------------------------------------- synthetic run folders
def synthetic_ranks(n_landmarks: int = 30, seed: int = 0, split: str = "test", skill: float = 0.0) -> pd.DataFrame:
    """ranks.csv rows with an uneven number of queries per landmark (1-4).
    ``skill`` shifts ranks down (better); the (query_image_id, landmark_id) order is fixed."""
    counts = (np.arange(n_landmarks) % 4) + 1                         # 1,2,3,4,1,...
    lids = np.repeat(np.arange(100, 100 + n_landmarks), counts).astype(np.int64)
    n = len(lids)
    rng = np.random.default_rng(seed)
    r_off = np.maximum(1, rng.integers(1, 8, size=n) - int(round(skill * 3 * rng.random())))
    if split == "val":
        r_full = r_off.copy()
    else:
        r_full = r_off + rng.integers(0, 1500, size=n) * (rng.random(n) < 0.3)   # some beyond 1000
    return pd.DataFrame({
        "query_image_id": [f"q{i:05d}" for i in range(n)],
        "landmark_id": lids,
        "rank_official": r_off.astype(np.int64),
        "rank_full": r_full.astype(np.int64),
        "top10_gallery_ids": ["g0 g1"] * n,
    }, columns=list(RANKS_COLUMNS))


def official_metrics(ranks: pd.DataFrame) -> dict:
    """metrics_official.json content consistent with ``ranks`` (percent)."""
    pq = S.per_query_values(ranks, "test")
    return {"Median Rank": float(np.median(ranks["rank_full"])), "mAP": float(pq["mAP@1k"].mean()),
            "Recall@1": float(pq["R@1"].mean()),
            "Recall@5": float((ranks["rank_official"] <= 5).mean() * 100),
            "Recall@10": float((ranks["rank_official"] <= 10).mean() * 100)}


def make_run(output_dir: Path, name: str, seed: int, *, g: int = 0, s: int = 0, tower: str = "shared",
             mode: str = "run", backbone_lr: float | None = 3e-5, val_ranks: pd.DataFrame | None = None,
             test_ranks: pd.DataFrame | None = None, metrics: dict | None = None,
             val_mrrs: tuple[float, ...] = (0.30, 0.42, 0.41), meta_overrides: dict | None = None,
             gn: tuple[float, ...] | None = None) -> Run:
    """A complete synthetic run folder (config, meta, logs, val/ and optionally test/)."""
    d = Path(output_dir) / name
    d.mkdir(parents=True)
    w = RunWriter(d)
    w.write_config({"tower": tower, "g_depth": g, "s_depth": s, "backbone_lr": backbone_lr,
                    "seed": seed, "run_name": name, "mode": mode, "debug": mode == "debug"})
    n_ep = len(val_mrrs)
    best = int(np.argmax(val_mrrs))
    meta = {"git_commit": "abc123", "versions": {k: "x" for k in META_VERSION_KEYS}, "backbone": "clip",
            "backbone_revision": "rev", "manifest_sha256": "m", "seed": seed, "trainable_params": 1312768,
            "peak_vram_gb": 12.6, "epoch_time_s": 120.0, "mode": mode, "run_name": name,
            "best_epoch": best + 1, "best_val_mrr": float(val_mrrs[best])}
    meta.update(meta_overrides or {})
    w.write_meta(meta)
    for ep in range(1, n_ep + 1):
        w.log_epoch({"epoch": ep, "train_loss": 1.0, "val_loss": 1.0, "val_r1": 0.2, "val_mrr": val_mrrs[ep - 1],
                     "peak_vram_gb": 12.6, "epoch_time_s": 1800.0})
    gn = gn if gn is not None else tuple(2.0 + 0.1 * (i % 5) for i in range(4 * n_ep))
    for i, v in enumerate(gn):
        w.log_step({"step": i, "epoch": 1 + i * n_ep // len(gn), "loss": 1.0, "lr_head": 1e-4,
                    "gn_total": v, "clipped": int(v > 1.0)})
    w.write_ranks("val", val_ranks if val_ranks is not None else synthetic_ranks(split="val", seed=seed))
    if test_ranks is not None:
        w.write_ranks("test", test_ranks)
        w.write_metrics_official("test", metrics if metrics is not None else official_metrics(test_ranks))
        w.write_retrieval_official("test", pd.DataFrame({
            "query_id": test_ranks["landmark_id"], "query_path": test_ranks["query_image_id"],
            "rank_of_first_correct": test_ranks["rank_full"]}))
    return Run(d)


RUN_NAMES = {  # group -> seed -> name, like configs/analysis/stats_exp2*.yaml
    "e0": {s: f"e0_shared_g0s0_seed{s}" for s in SEEDS},
    "shl4": {427: "lrsweep_shared_g4s4_lr3e-5_seed427", 428: "exp1_shared_g4s4_seed428",
             429: "exp1_shared_g4s4_seed429"},
    "spl4": {s: f"exp2_separate_g4s4_seed{s}" for s in SEEDS},
    "spl2": {427: "exp2_separate_g2s2_seed427"},
}
GROUP_ARGS = {"e0": dict(g=0, s=0, backbone_lr=None), "shl4": dict(g=4, s=4),
              "spl4": dict(g=4, s=4, tower="separate"), "spl2": dict(g=2, s=2, tower="separate")}
GROUP_SKILL = {"e0": 0.0, "shl4": 1.0, "spl4": 1.3, "spl2": 1.1}


def make_study(output_dir: Path, split: str) -> list[Run]:
    """10 synthetic runs with the names / seeds of the exp2 stats configs."""
    runs = []
    for group, by_seed in RUN_NAMES.items():
        for seed, name in by_seed.items():
            ranks = synthetic_ranks(seed=seed * 10 + len(group), split=split, skill=GROUP_SKILL[group])
            kw = {"val_ranks": ranks} if split == "val" else {"test_ranks": ranks}
            runs.append(make_run(output_dir, name, seed, **GROUP_ARGS[group], **kw))
    return runs


def study_cfg(split: str, n_boot: int = 300) -> dict:
    names = [n for by in RUN_NAMES.values() for n in by.values()]
    g = {k: list(v.values()) for k, v in RUN_NAMES.items()}
    return {"analysis": "stats", "tag": "t", "split": split, "runs": names, "options": {
        "n_boot": n_boot, "boot_seed": 0, "e0_runs": g["e0"], "comparisons": [
            {"name": "spl4_vs_shl4", "a": g["spl4"], "b": g["shl4"]},
            {"name": "shl4_vs_e0", "a": g["shl4"], "b": g["e0"]},
            {"name": "spl2_vs_shl4", "a": g["spl2"], "b": [RUN_NAMES["shl4"][427]]},
        ]}}


# ---------------------------------------------------------------- paired_delta
def _by_seed(*values):
    return dict(zip(SEEDS, values))


@pytest.mark.parametrize("a,b,sigma_e0,verdict", [
    ((12.0, 12.5, 13.0), (10.0, 10.0, 10.0), 0.5, "a_better"),
    ((10.0, 10.0, 10.0), (12.0, 12.5, 13.0), 0.5, "b_better"),
    ((12.0, 9.0, 13.0), (10.0, 10.0, 10.0), 0.1, "inconclusive"),     # mixed signs
    ((11.0, 11.0, 11.0), (10.0, 10.0, 10.0), 0.5, "inconclusive"),     # mean == threshold (strict)
    ((9.0, 9.0, 9.0), (10.0, 10.0, 10.0), 0.5, "inconclusive"),        # -mean == threshold
    ((11.5, 11.5, 11.5), (10.0, 10.0, 10.0), 2.0, "inconclusive"),     # > 1pp but < sigma
    ((12.0, 10.0, 13.0), (10.0, 10.0, 10.0), 0.1, "inconclusive"),     # a delta is exactly 0
])
def test_paired_delta_rules(a, b, sigma_e0, verdict):
    assert S.paired_delta(_by_seed(*a), _by_seed(*b), sigma_e0)["verdict"] == verdict


def test_paired_delta_hand_example():
    r = S.paired_delta(_by_seed(10.88, 11.37, 10.19), _by_seed(10.0, 10.0, 10.0), 0.787)
    assert r["delta"] == pytest.approx([0.88, 1.37, 0.19])
    assert r["mean_delta"] == pytest.approx(0.8133, abs=1e-4)
    assert r["std_delta"] == pytest.approx(0.593, abs=1e-3)
    assert r["sigma"] == pytest.approx(0.787) and r["threshold"] == 1.0
    assert r["verdict"] == "inconclusive" and r["n_seeds"] == 3


def test_paired_delta_sigma_uses_delta_std():
    r = S.paired_delta(_by_seed(13.0, 15.0, 17.0), _by_seed(10.0, 10.0, 10.0), 0.5)
    assert r["sigma"] == pytest.approx(2.0) and r["threshold"] == pytest.approx(2.0)
    assert r["verdict"] == "a_better"


def test_paired_delta_one_seed_and_two_seeds():
    one = S.paired_delta({427: 12.0}, {427: 10.0}, 0.5)
    assert one["verdict"] == "trend_only" and one["std_delta"] is None
    assert one["sigma"] == 0.5 and one["threshold"] == 1.0
    json.dumps(one, allow_nan=False)                                   # no NaN anywhere
    two = S.paired_delta({427: 15.0, 428: 15.0}, {427: 10.0, 428: 10.0}, 0.5)
    assert two["verdict"] == "trend_only" and two["std_delta"] == 0.0
    other = S.paired_delta({1: 15.0, 2: 15.0, 3: 15.0}, {1: 10.0, 2: 10.0, 3: 10.0}, 0.5)
    assert other["verdict"] == "trend_only"                             # not seeds 427-429


def test_paired_delta_seed_mismatch():
    with pytest.raises(ValueError, match="seed sets differ"):
        S.paired_delta({427: 1.0, 428: 1.0}, {427: 1.0, 429: 1.0}, 0.5)


# ---------------------------------------------------------------- AP restoration
def _official_ap(r_full: int, r_off: int, topk: int = 1000) -> float:
    """Official ``_average_precision`` on a ranked list with one positive at full rank
    ``r_full`` and ``r_full - r_off`` junk (-1) items above it."""
    from mmlandmarks.metrics import _average_precision

    n_junk = r_full - r_off
    size = max(r_full, topk) + 5
    labels = np.full(size, 7, dtype=np.int64)                          # other landmarks
    labels[:n_junk] = -1                                               # junk first, then negatives
    labels[r_full - 1] = 3                                             # the positive
    index = np.arange(size)                                            # already ranked
    return _average_precision(index, np.argwhere(labels == 3), np.argwhere(labels == -1), topk=topk)


def test_ap_matches_official():
    rng = np.random.default_rng(0)
    r_off = rng.integers(1, 400, size=600)
    r_full = r_off + rng.integers(0, 1200, size=600)
    pairs = list(zip(r_full, r_off)) + [(1000, 1), (1000, 600), (1001, 1), (1001, 600), (1, 1), (999, 999)]
    df = pd.DataFrame({"query_image_id": [str(i) for i in range(len(pairs))], "landmark_id": 1,
                       "rank_official": [p[1] for p in pairs], "rank_full": [p[0] for p in pairs],
                       "top10_gallery_ids": ""})
    ours = S.per_query_values(df, "test")["mAP@1k"] / 100
    official = np.array([_official_ap(int(f), int(o)) for f, o in pairs])
    np.testing.assert_allclose(ours, official, rtol=0, atol=1e-12)
    assert ours[-6] == pytest.approx(1.0) and ours[-4] == 0.0          # 1000 kept, 1001 cut


def test_per_query_values_val_and_errors():
    df = synthetic_ranks(split="val")
    v = S.per_query_values(df, "val")
    assert set(v) == {"R@1", "MRR"}
    np.testing.assert_allclose(v["MRR"], 100 / df["rank_full"].to_numpy())
    with pytest.raises(ValueError, match="split"):
        S.per_query_values(df, "test_korea")
    with pytest.raises(ValueError, match="1-based"):
        S.per_query_values(df.assign(rank_full=0), "val")


# ---------------------------------------------------------------- bootstrap
def _loop_bootstrap(values, lids, n_boot, seed):
    uniq = np.unique(lids)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        vals = np.concatenate([values[lids == uniq[j]] for j in pick])
        out.append(vals.mean())
    return np.percentile(out, [2.5, 97.5])


def test_bootstrap_query_weighted_and_matches_loop():
    lids = np.array([1, 2, 2, 2, 3, 3, 4, 5, 5, 5, 5])
    values = np.array([0, 100, 100, 100, 0, 100, 0, 100, 0, 0, 100], dtype=float)
    r = S.landmark_bootstrap(values, lids, n_boot=1200, seed=3)    # > one chunk
    assert r["mean"] == pytest.approx(values.mean())                  # query mean, not landmark mean
    assert r["mean"] != pytest.approx(np.mean([values[lids == u].mean() for u in np.unique(lids)]))
    assert (r["n_landmarks"], r["n_queries"], r["n_boot"]) == (5, 11, 1200)
    lo, hi = _loop_bootstrap(values, lids, 1200, 3)
    assert (r["lo"], r["hi"]) == pytest.approx((lo, hi), abs=1e-12)


def test_bootstrap_reproducible_and_constant():
    rng = np.random.default_rng(1)
    lids = rng.integers(0, 50, size=400)
    values = rng.random(400) * 100
    assert S.landmark_bootstrap(values, lids, 500, 9) == S.landmark_bootstrap(values, lids, 500, 9)
    assert S.landmark_bootstrap(values, lids, 500, 9) != S.landmark_bootstrap(values, lids, 500, 10)
    const = S.landmark_bootstrap(np.full(400, 2.5), lids, 300, 0)
    assert const["lo"] == const["hi"] == const["mean"] == pytest.approx(2.5)


def test_bootstrap_full_size_is_fast():
    import time
    rng = np.random.default_rng(0)
    lids = rng.integers(0, 1000, size=18_688)
    t = time.perf_counter()
    S.landmark_bootstrap(rng.random(18_688), lids, 10_000, 0)
    assert time.perf_counter() - t < 10


def test_bootstrap_errors():
    with pytest.raises(ValueError, match="shape"):
        S.landmark_bootstrap([1.0, 2.0], [1], 10, 0)
    with pytest.raises(ValueError, match="n_boot"):
        S.landmark_bootstrap([1.0], [1], 0, 0)
    with pytest.raises(ValueError, match="non-empty"):
        S.landmark_bootstrap([], [], 10, 0)


# ---------------------------------------------------------------- run
@pytest.mark.parametrize("split", ["test", "val"])
def test_run_end_to_end(tmp_path, split):
    runs = make_study(tmp_path / "runs", split)
    out = tmp_path / "out"
    out.mkdir()
    summary = S.run(study_cfg(split), runs, out)
    json.dumps(summary, allow_nan=False)
    seed_values = pd.read_csv(out / "seed_values.csv")
    decision = pd.read_csv(out / "decision.csv")
    assert tuple(seed_values.columns) == S.SEED_VALUES_COLUMNS
    assert tuple(decision.columns) == S.DECISION_COLUMNS
    metrics = S.SPLIT_METRICS[split]
    assert len(decision) == 3 * len(metrics)
    main = summary["comparisons"]["spl4_vs_shl4"]
    by_name = {r.name: r for r in runs}
    for m in metrics:
        res = main["metrics"][m]
        assert res["seeds"] == list(SEEDS) and res["verdict"] in ("a_better", "b_better", "inconclusive")
        a427 = by_name[RUN_NAMES["spl4"][427]]
        expected = (a427.metrics_official("test")[{"R@1": "Recall@1", "mAP@1k": "mAP"}[m]]
                    if split == "test" and m != "full_R@1" else
                    S.per_query_values(a427.ranks(split), split)[m].mean())
        assert res["a"][0] == pytest.approx(expected)
        assert res["boot_lo"] <= res["boot_mean"] <= res["boot_hi"]
        assert res["role"] == ("reference" if split == "val" else
                               "auxiliary" if m == "full_R@1" else "decision")
    e0 = [S.per_query_values(by_name[n].ranks(split), split)["R@1"].mean() for n in RUN_NAMES["e0"].values()]
    assert summary["sigma_e0"]["R@1"] == pytest.approx(np.std(e0, ddof=1))
    assert summary["comparisons"]["spl2_vs_shl4"]["metrics"]["R@1"]["verdict"] == "trend_only"
    row = decision[(decision.comparison == "spl2_vs_shl4") & (decision.metric == "R@1")].iloc[0]
    assert pd.isna(row["std_delta"])                                   # empty cell, not NaN text
    if split == "test":
        assert isinstance(main["metric_disagreement"], bool)
    else:
        assert main["metric_disagreement"] is None
    assert len(seed_values[seed_values.comparison == "spl4_vs_shl4"]) == 3 * len(metrics)


def test_run_bootstrap_uses_seed_mean_of_query_deltas(tmp_path):
    runs = make_study(tmp_path / "runs", "val")
    out = tmp_path / "out"
    out.mkdir()
    res = S.run(study_cfg("val"), runs, out)["comparisons"]["spl4_vs_shl4"]["metrics"]["MRR"]
    by = {r.name: r for r in runs}
    diff = np.mean([S.per_query_values(by[RUN_NAMES["spl4"][s]].ranks("val"), "val")["MRR"]
                    - S.per_query_values(by[RUN_NAMES["shl4"][s]].ranks("val"), "val")["MRR"] for s in SEEDS], axis=0)
    boot = S.landmark_bootstrap(diff, runs[0].ranks("val")["landmark_id"].to_numpy(), 300, 0)
    assert (res["boot_lo"], res["boot_hi"]) == (boot["lo"], boot["hi"])
    assert res["mean_delta"] == pytest.approx(boot["mean"])         # same queries in every run


def test_run_query_order_mismatch(tmp_path):
    runs = make_study(tmp_path / "runs", "val")
    p = runs[5].dir / "val" / "ranks.csv"
    df = pd.read_csv(p, dtype={"query_image_id": str})
    df.iloc[::-1].to_csv(p, index=False)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="different .*order"):
        S.run(study_cfg("val"), runs, out)


def test_run_official_value_mismatch(tmp_path):
    runs = make_study(tmp_path / "runs", "test")
    p = runs[4].dir / "test" / "metrics_official.json"
    m = json.loads(p.read_text())
    m["mAP"] += 0.06
    p.write_text(json.dumps(m))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="mAP@1k.*official value"):
        S.run(study_cfg("test"), runs, out)
    m["mAP"] -= 0.02                                                   # 0.04pp: allowed
    p.write_text(json.dumps(m))
    S.run(study_cfg("test"), runs, out)


@pytest.mark.parametrize("change,match", [
    (lambda c: c["options"].update(extra=1), "unknown"),
    (lambda c: c["options"].pop("e0_runs"), "missing"),
    (lambda c: c["options"]["comparisons"][0]["a"].append("nope_seed427"), "not in 'runs'"),
    (lambda c: c["options"]["comparisons"].append(dict(c["options"]["comparisons"][0])), "duplicated"),
    (lambda c: c["options"].update(e0_runs=c["options"]["e0_runs"][:2]), "e0_runs seeds"),
    (lambda c: c["options"]["comparisons"][0].update(b=c["options"]["comparisons"][0]["b"][:2]), "seed sets differ"),
    (lambda c: c.update(split="test_korea"), "split"),
    (lambda c: c["options"].update(n_boot=True), "n_boot"),
])
def test_run_option_errors(tmp_path, change, match):
    runs = make_study(tmp_path / "runs", "val")
    cfg = study_cfg("val")
    change(cfg)
    with pytest.raises(ValueError, match=match):
        S.run(cfg, runs, tmp_path)


def test_run_seed_from_config_not_name(tmp_path):
    runs = make_study(tmp_path / "runs", "val")
    cfg_path = runs[0].dir / "config.yaml"                             # e0 seed427 folder says seed 428
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["seed"] = 428
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="two runs with seed 428"):
        S.run(study_cfg("val"), [Run(r.dir) for r in runs], tmp_path)


def test_stats_does_not_import_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import g2s.analysis.stats; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False", out.stderr


def test_no_significance_wording():
    text = (REPO / "g2s" / "analysis" / "stats.py").read_text(encoding="utf-8")
    assert "유의성 검정" not in text and "significan" not in text.lower()
