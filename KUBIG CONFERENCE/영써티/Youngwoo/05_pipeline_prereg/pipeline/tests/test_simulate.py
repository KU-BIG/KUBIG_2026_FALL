"""[P3] 시뮬레이션 생성기 (실행 없이 생성만 확인).
- BB-dm: 블록마다 팩터별(그리고 Rm) 평균 0 (1e-12), 블록 길이 평균 ≈ 63, 같은 시드 → 같은 결과.
- [P3b] BB-dm: 길이 1 블록 0개(뒤 블록에 합침), 블록 안 분산 보정 √(L/(L−1)) (결과의 ddof=0 분산 = 원 값의 ddof=1 분산).
- 생성기 기준 선택: 기본(SPEC_MAIN) = v4 capw, Rm = base size VW. "orig" 사양은 이전 기준(base_korea_v3)을 그대로 쓴다.
- simulate_p3 의 NV, BB, N 은 simulate_v2 와 같은 결과.
"""
import numpy as np

from common import record
from pipeline.config import SPEC_CA, SPEC_MAIN
from pipeline.data import load_data
from pipeline.simulate import (V3_DIR, block_demean, bbdm_eps, load_base, merge_short_blocks, simulate_p3, simulate_v2,
                               stationary_bootstrap_blocks)


def _block_check(base, T, seed, label):
    """bbdm_eps 한 번: 블록 평균, 길이 1 블록, 분산 보정 확인. 같은 시드로 원 인덱스(idx)와 합치기 전 블록을 다시 만든다."""
    eps, rm, bid = bbdm_eps(np.random.default_rng(seed), base, T)
    idx, bid_raw = stationary_bootstrap_blocks(np.random.default_rng(seed), T, len(base["zK"]), 63)
    nb = int(bid.max()) + 1
    cnt = np.bincount(bid, minlength=nb)
    me = np.zeros((nb, eps.shape[1])); np.add.at(me, bid, eps); me /= cnt[:, None]
    mr = np.bincount(bid, weights=rm, minlength=nb) / cnt
    # 분산 보정: 블록마다 Σ out² / L  =  Σ (x − x̄)² / (L − 1)
    x, xr = base["zK"][idx], base["rmK"][idx]
    ss_out = np.zeros((nb, eps.shape[1])); np.add.at(ss_out, bid, eps ** 2)
    xc = block_demean(x, bid)
    ss_in = np.zeros((nb, eps.shape[1])); np.add.at(ss_in, bid, xc ** 2)
    rel_z = np.abs(ss_out / cnt[:, None] - ss_in / (cnt[:, None] - 1)) / np.maximum(ss_in / (cnt[:, None] - 1), 1e-300)
    xrc = block_demean(xr, bid)
    ssr_out = np.bincount(bid, weights=rm ** 2, minlength=nb); ssr_in = np.bincount(bid, weights=xrc ** 2, minlength=nb)
    rel_r = np.abs(ssr_out / cnt - ssr_in / (cnt - 1)) / np.maximum(ssr_in / (cnt - 1), 1e-300)
    contiguous = bool((np.diff(bid) >= 0).all() and (np.diff(bid) <= 1).all())
    raw_cnt = np.bincount(bid_raw)
    r = {"case": label, "seed": seed, "T": T, "n_blocks_raw": len(raw_cnt), "n_len1_raw": int((raw_cnt == 1).sum()),
         "n_blocks": nb, "n_len1_blocks": int((cnt == 1).sum()), "min_len": int(cnt.min()), "mean_block_len": float(cnt.mean()),
         "max_abs_block_mean_z": float(np.abs(me).max()), "max_abs_block_mean_rm": float(np.abs(mr).max()),
         "max_rel_var_err_z": float(rel_z.max()), "max_rel_var_err_rm": float(rel_r.max()),
         "blocks_contiguous_in_time": contiguous,
         "merged_only_len1": int(len(raw_cnt) - nb) <= int((raw_cnt == 1).sum())}
    r["pass"] = (r["max_abs_block_mean_z"] <= 1e-12 and r["max_abs_block_mean_rm"] <= 1e-12 and r["n_len1_blocks"] == 0
                 and r["max_rel_var_err_z"] <= 1e-12 and r["max_rel_var_err_rm"] <= 1e-12 and contiguous and r["merged_only_len1"])
    return r


def test_bbdm_block_means():
    """실제 길이(2,533일) 시드 3개 + 긴 표본(T = 200,000; 길이 1 블록이 실제로 생겨 합쳐지는지 확인)."""
    base = load_base(SPEC_MAIN)
    T = len(base["days"])
    rows = [_block_check(base, T, seed, "real_T") for seed in (1, 2, 3)]
    rows += [_block_check(base, 200_000, seed, "long_T") for seed in (21, 22)]
    record(rows, "simulate_bbdm_block_means.csv")
    assert all(r["pass"] for r in rows), rows
    assert sum(r["n_len1_raw"] for r in rows if r["case"] == "long_T") > 0, "긴 표본에서 길이 1 블록이 생기지 않아 합치기를 확인하지 못함"
    return rows


def test_bbdm_merge_toy():
    """merge_short_blocks 규칙: 길이 1 블록은 바로 뒤 블록에, 끝 블록이면 앞 블록에. 연속된 길이 1 블록은 서로 합쳐진다."""
    cases = [
        ([0, 1, 1, 2, 3, 3, 3, 4], [0, 0, 0, 1, 1, 1, 1, 1]),      # 첫 블록(1) → 뒤, 가운데(1) → 뒤, 끝(1) → 앞
        ([0, 1, 2, 2], [0, 0, 1, 1]),                              # 1, 1 → 서로 합쳐 2
        ([0, 0, 1, 1, 1], [0, 0, 1, 1, 1]),                        # 바꿀 것 없음
        ([0, 0, 1], [0, 0, 0]),                                    # 끝 블록 길이 1 → 앞
        ([0, 1, 2, 3, 3], [0, 0, 1, 1, 1]),                        # 1,1 → 2 ; 1 → 뒤 블록(2)과 합쳐 3
    ]
    rows = []
    for inp, want in cases:
        got = merge_short_blocks(np.array(inp)).tolist()
        rows.append({"input": str(inp), "expected": str(want), "got": str(got), "pass": got == want})
    x = np.array([1.0, 3.0, 2.0, 4.0, 9.0]); b = np.array([0, 0, 1, 1, 1])
    out = block_demean(x, b, var_correct=True)
    want = np.r_[np.array([-1.0, 1.0]) * np.sqrt(2), (np.array([2.0, 4.0, 9.0]) - 5.0) * np.sqrt(1.5)]
    rows.append({"input": "block_demean var_correct toy", "expected": str(want.round(6).tolist()), "got": str(out.round(6).tolist()),
                 "pass": bool(np.abs(out - want).max() < 1e-14)})
    record(rows, "simulate_bbdm_merge_toy.csv")
    assert all(r["pass"] for r in rows), rows
    return rows


def test_bbdm_block_length():
    """긴 표본(T = 500,000)에서 끝 블록을 뺀 블록 길이 평균 ≈ 63 (기하분포, sd ≈ 62.5 / √블록수 ≈ 0.7)."""
    rows = []
    for seed in (11, 12):
        idx, bid = stationary_bootstrap_blocks(np.random.default_rng(seed), 500_000, 2533, 63)
        cnt = np.bincount(bid)[:-1]
        se = cnt.std(ddof=1) / np.sqrt(len(cnt))
        inside = (np.diff(idx) % 2533 == 1) | (np.diff(bid) == 1)          # 블록 안에서는 다음 날(원형)
        rows.append({"seed": seed, "n_blocks": len(cnt), "mean_len": float(cnt.mean()), "se": float(se),
                     "contiguous_within_blocks": bool(inside.all()), "pass": abs(cnt.mean() - 63) < 4 * se and bool(inside.all())})
    record(rows, "simulate_bbdm_block_length.csv")
    assert all(r["pass"] for r in rows), rows
    return rows


def test_bbdm_reproducible():
    base = load_base(SPEC_MAIN)
    a, ta = simulate_p3("sc1", 123, base, "BBdm", 3.0, 0.5)
    b, tb = simulate_p3("sc1", 123, base, "BBdm", 3.0, 0.5)
    c, _ = simulate_p3("sc1", 124, base, "BBdm", 3.0, 0.5)
    d2, _ = simulate_p3("c_t2_d252", 123, base, "BBdm", 3.0, 0.5)
    rows = [{"item": "same seed ls_d", "max_abs_diff": float(np.abs(a.ls_d.values - b.ls_d.values).max())},
            {"item": "same seed mkt_d", "max_abs_diff": float(np.abs(a.mkt_d.values - b.mkt_d.values).max())},
            {"item": "same seed ls_m", "max_abs_diff": float(np.abs(a.ls_m.values - b.ls_m.values).max())},
            {"item": "different seed differs", "max_abs_diff": float(np.abs(a.ls_d.values - c.ls_d.values).max())},
            {"item": "Sc2 grid cell runs", "max_abs_diff": float(np.isfinite(d2.ls_d.values).all())}]
    rows[0]["pass"] = rows[0]["max_abs_diff"] == 0.0
    rows[1]["pass"] = rows[1]["max_abs_diff"] == 0.0
    rows[2]["pass"] = rows[2]["max_abs_diff"] == 0.0
    rows[3]["pass"] = rows[3]["max_abs_diff"] > 0
    rows[4]["pass"] = rows[4]["max_abs_diff"] == 1.0
    record(rows, "simulate_bbdm_repro.csv")
    assert all(r["pass"] for r in rows), rows
    return rows


def test_generator_base_selection():
    rows = []
    bm = load_base(SPEC_MAIN)
    d = load_data(SPEC_MAIN)
    rows.append({"item": "main base scheme/rm", "value": f"{bm['scheme']}/{bm['rm']}", "pass": str(bm["scheme"]) == "capw" and str(bm["rm"]) == "base"})
    rows.append({"item": "main base factors = load_data columns", "value": "", "pass": list(bm["factors"]) == list(d.ls_d.columns)})
    rows.append({"item": "main base rmK = load_data mkt_d", "value": float(np.abs(bm["rmK"] - d.mkt_d.values).max()),
                 "pass": float(np.abs(bm["rmK"] - d.mkt_d.values).max()) == 0.0})
    rows.append({"item": "main base mean h^2 = 1", "value": float((bm["hNV"] ** 2).mean()), "pass": abs((bm["hNV"] ** 2).mean() - 1) < 1e-12})
    rows.append({"item": "main C is a correlation matrix", "value": float(np.abs(np.diag(bm["C"]) - 1).max()),
                 "pass": float(np.abs(np.diag(bm["C"]) - 1).max()) < 1e-12})
    bb = load_base(SPEC_MAIN.with_(scheme="base"))
    rows.append({"item": "base vs capw C differ", "value": float(np.abs(bb["C"] - bm["C"]).max()), "pass": float(np.abs(bb["C"] - bm["C"]).max()) > 0})
    rows.append({"item": "base vs capw rmK same (rm=base)", "value": float(np.abs(bb["rmK"] - bm["rmK"]).max()),
                 "pass": float(np.abs(bb["rmK"] - bm["rmK"]).max()) == 0.0})
    if (V3_DIR / "base_korea_v3.npz").exists():
        bo = load_base(SPEC_CA)
        rows.append({"item": "orig spec -> base_korea_v3 (unchanged)", "value": "", "pass": "hNV" in bo and bo["C"].shape == (44, 44)})
    # NV, BB, N: simulate_p3 = simulate_v2
    for g in ("NV", "BB", "N"):
        a, _ = simulate_p3("sc2w", 77, bm, g, 1.0, 0.5)
        b, _ = simulate_v2("sc2w", 77, bm, g, 1.0, 0.5)
        md = float(np.abs(a.ls_d.values - b.ls_d.values).max())
        rows.append({"item": f"simulate_p3 {g} = simulate_v2", "value": md, "pass": md == 0.0})
    x = np.arange(12.0).reshape(6, 2); bid = np.array([0, 0, 1, 1, 1, 2])
    bdm = block_demean(x, bid)
    rows.append({"item": "block_demean toy", "value": float(np.abs(bdm[[0, 2, 5]] - [[-1, -1], [-2, -2], [0, 0]]).max()),
                 "pass": np.allclose(bdm[[0, 2, 5]], [[-1, -1], [-2, -2], [0, 0]])})
    record(rows, "simulate_base_selection.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows
