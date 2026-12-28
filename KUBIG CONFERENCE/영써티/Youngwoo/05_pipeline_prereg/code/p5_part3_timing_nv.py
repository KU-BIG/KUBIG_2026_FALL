r"""[P5 Part 3] 미국 실행 시간 다시 재기 (프로토콜 v1.1 후보 10절 반복 수 규칙, 4단계 Q6 답). 실제 미국 수익률은 쓰지 않는다.
- 가상 자료: NV Sc1 (simulate.simulate_v2 의 NV, 국면 없음). 시간 측정 전용 기준:
    C  = 한국 주 자료(v4 + capw, Rm = base) 상관행렬 C(44 × 44)를 단위행렬 블록으로 N(= 50) 까지 늘린 블록 대각 행렬
    h  = 한국 NV 변동성 경로(평균 h² = 1)를 미국 패널 길이까지 반복해 붙인 것 (np.resize)
    λ⁰, Q⁰ = C 의 고유분해. 정적 프리미엄 = 한국 NV 선택점(p2sim v3: SR 3.0, η₀ 0.5). 달력 = 미국 HKS 패널 일별 날짜.
- 사양: config.SPEC_US (= SPEC_MAIN + scheme hks + window_days 2520 + numba, oos_start 1976-11).
- 1회 = 자료 생성 + run (OOS 전체 + 사후 IS 적합) + compute_stats(periods=("us",), joint_T=True). 12 프로세스 풀 하나를 다시 쓴다.
- 3회. 한 회가 3회 중앙값보다 20% 넘게 길면 그 회만 같은 시드로 한 번 더 돌리고 둘 다 적는다.
  T = 3회 평균(다시 돈 회는 다시 돈 값), R = min(100, ⌊259,200 / (18 × T)⌋). R < 30 이면 칸 수 10 으로 다시.
사용: python work/code/p5_part3_timing_nv.py [--reps 3]
출력: work/results/p5/timing/us_timing_nv.csv, us_timing_nv_summary.csv
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.config import PERIODS, SPEC_US, SPEC_MAIN  # noqa: E402
from pipeline.data import hks_panel, hks_raw  # noqa: E402
from pipeline.diagnostics import compute_stats  # noqa: E402
from pipeline.portfolio import pca  # noqa: E402
from pipeline.run import run  # noqa: E402
from pipeline.simulate import load_base, simulate_v2  # noqa: E402

OUT = ROOT / "work/results/p5/timing"
SEED0 = 59_000_000                 # 시간 측정 전용 시드 (프로토콜 실행에는 쓰지 않음)
BUDGET = 72 * 3600
SR_STATIC, ETA0 = 3.0, 0.5         # 한국 NV 선택점 (p2sim v3). 시간 측정에는 영향이 거의 없다
RERUN_RATIO = 1.2


def us_timing_base():
    P = hks_panel()
    raw = hks_raw()
    days = raw["ls_d"].loc[P["panel_start"]:P["last_month"] + pd.offsets.MonthEnd(0)].index
    months = days.to_period("M").unique().to_timestamp()
    N = len(P["factors"])
    bk = load_base(SPEC_MAIN)                                       # 한국 주 자료 기준 (C, hNV)
    CK, hK = bk["C"], bk["hNV"]
    NK = CK.shape[0]
    C = np.eye(N)
    C[:NK, :NK] = CK
    lam0, Q0 = pca(C)
    h = np.resize(hK, len(days))
    base = dict(C=C, lam0=lam0, Q0=Q0, factors=np.array(P["factors"]), days=np.array(days, dtype="datetime64[ns]"),
                months=np.array(months, dtype="datetime64[ns]"), hNV=h)
    info = dict(N=N, NK=NK, days=len(days), first_day=str(days[0].date()), last_day=str(days[-1].date()), hK_len=len(hK),
                h_repeats=len(days) / len(hK), h2_mean=float((h ** 2).mean()), C_min_eig=float(lam0.min()),
                panel_start=f"{P['panel_start']:%Y-%m}", first_scored=f"{P['first_scored']:%Y-%m}", korea_source=str(bk["source"]))
    assert info["first_scored"] == SPEC_US.oos_start and PERIODS["us"][0][:7] == SPEC_US.oos_start
    return base, info


def one(base, seed, pool):
    t0 = time.perf_counter()
    data, truth = simulate_v2("sc1", seed, base, gen="NV", sr_static=SR_STATIC, eta0=ETA0)
    t1 = time.perf_counter()
    out = run(SPEC_US, data, pool=pool, save=False, verbose=False)
    t2 = time.perf_counter()
    st = compute_stats(out, None, periods=("us",), joint_T=True)
    t3 = time.perf_counter()
    D = out["dump"]
    return dict(seed=seed, rebalances=len(D["t"]), first_rebalance=str(pd.Timestamp(D["t"][0]).date()),
                last_scored=str(pd.Timestamp(D["t_next"][-1]).date()), sec_generate=t1 - t0, sec_oos=out["seconds"],
                sec_run_total=t2 - t1, sec_stats=t3 - t2, sec_total=t3 - t0, n_fallback=out["n_fallback"], n_stats=len(st),
                has_PC31_N=any(k.endswith(f"PC31-{base['C'].shape[0]}.b") for k in st))


def main(reps, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    base, info = us_timing_base()
    print(info, flush=True)
    rows = []
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        for r in range(reps):
            row = dict(rep=r, attempt=0, **one(base, SEED0 + r, pool))
            rows.append(row)
            print(f"rep {r}: total {row['sec_total']:.1f}s (OOS {row['sec_oos']:.1f}s, stats {row['sec_stats']:.1f}s)", flush=True)
        med = float(np.median([x["sec_total"] for x in rows]))
        for x in list(rows):
            if x["sec_total"] > RERUN_RATIO * med:
                y = dict(rep=x["rep"], attempt=1, **one(base, x["seed"], pool))
                rows.append(y)
                print(f"rep {x['rep']} rerun (was {x['sec_total']:.1f}s > 1.2 x median {med:.1f}s): {y['sec_total']:.1f}s", flush=True)
    finally:
        pool.shutdown()
    df = pd.DataFrame(rows)
    df["median_first3"] = med
    df["over_20pct"] = df.sec_total > RERUN_RATIO * med
    use = df.sort_values("attempt").groupby("rep").tail(1)                    # 다시 돈 회는 다시 돈 값
    df["used_for_T"] = df.index.isin(use.index)
    T = float(use.sec_total.mean())
    R18 = min(100, math.floor(BUDGET / (18 * T)))
    R10 = min(100, math.floor(BUDGET / (10 * T)))
    df.to_csv(OUT / "us_timing_nv.csv", index=False)
    summ = dict(**info, workers=workers, sr_static=SR_STATIC, eta0=ETA0, window=SPEC_US.window_days, engine=SPEC_US.jm_engine,
                T=T, R_18cells=R18, R_10cells=R10, n_reruns=int((df.attempt == 1).sum()))
    pd.DataFrame([summ]).to_csv(OUT / "us_timing_nv_summary.csv", index=False)
    print(df.to_string())
    print(f"T = {T:.1f}s; R(18 cells) = min(100, floor(259200 / (18 x {T:.1f}))) = {R18}; R(10 cells) = {R10}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    main(a.reps, a.workers)
