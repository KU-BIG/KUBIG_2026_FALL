r"""[P4 Part 7] 미국 실행 시간 측정 (프로토콜 v1 후보 10절의 반복 수 규칙). 실제 미국 수익률은 쓰지 않는다.
- 가상 자료: HKS 패널(6번 규칙)의 거래일 달력과 남은 팩터 수 N. 롱숏 z ~ N(0, 1) iid (팩터·날 독립, 국면 없음),
  Rm ~ N(0, 0.01²) 독립 (simulate.simulate 의 Rm 과 같은 크기). 월별 = 그달 일별 합 (simulate 와 같음).
- 사양: SPEC_MAIN (symfeat7, λ 10, ncand 2, vs_warmup drop) + window_days 2520 + jm_engine, oos_start = 첫 채점 달.
- 1회 = 자료 생성 + run (OOS 전체 + 사후 IS 적합) + compute_stats. 같은 작업자 풀(12 프로세스)을 3회 동안 다시 쓴다.
- compute_stats 는 축 묶음이 44개 팩터로 고정돼 있어(diagnostics.R_IDX 등) 이 스크립트 안에서만 N 에 맞춰 바꾼다(시간 측정용).
- R = min(100, ⌊72시간 / (18 × T)⌋). R < 30 이면 칸 수 10 으로 다시.
사용: python work/code/p4_part7_timing.py --engine numba [--panel protocol|end2018-01] [--reps 3]
출력: work/results/p4/timing/us_timing_{panel}_{engine}.csv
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
import pipeline.diagnostics as dg  # noqa: E402
from pipeline.config import PERIODS, SPEC_MAIN, US_WINDOW_DAYS  # noqa: E402
from pipeline.data import Data, hks_panel, hks_raw  # noqa: E402
from pipeline.run import run  # noqa: E402

OUT = ROOT / "work/results/p4/timing"
SEED0 = 49_000_000                 # 시간 측정 전용 시드 (프로토콜 실행에는 쓰지 않음)
BUDGET = 72 * 3600


def calendar(panel_name):
    raw = hks_raw()
    P = hks_panel(10, raw, end=None if panel_name == "protocol" else panel_name.replace("end", ""))
    days = raw["ls_d"].loc[P["panel_start"]:P["last_month"] + pd.offsets.MonthEnd(0)].index
    return days, len(P["factors"]), P


def synth(days, N, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((len(days), N))
    rm = rng.standard_normal(len(days)) * 0.01
    ls_d = pd.DataFrame(z, index=days, columns=[f"f{j:02d}" for j in range(N)])
    mkt_d = pd.Series(rm, index=days)
    per = days.to_period("M")
    ls_m = ls_d.groupby(per).sum(); ls_m.index = ls_m.index.to_timestamp()
    mkt_m = mkt_d.groupby(per).sum(); mkt_m.index = mkt_m.index.to_timestamp()
    return Data(ls_d, mkt_d, ls_m, mkt_m, None, source=f"synthN01:seed{seed}")


def patch_diagnostics(N):
    dg.R_IDX = range(5, N)
    dg.GROUPS = {**dg.GROUPS, "PC21-44": range(20, N)}


def main(engine, panel_name, reps, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    days, N, P = calendar(panel_name)
    patch_diagnostics(N)
    PERIODS["us"] = (f"{P['first_scored']:%Y-%m-%d}", f"{P['last_month'] + pd.offsets.MonthEnd(0):%Y-%m-%d}")
    spec = SPEC_MAIN.with_(window_days=US_WINDOW_DAYS, jm_engine=engine, oos_start=f"{P['first_scored']:%Y-%m}", scheme="hks")
    print(f"panel {panel_name}: {days[0].date()} ~ {days[-1].date()}, {len(days)} days, N {N}, first scored {P['first_scored']:%Y-%m}, "
          f"engine {engine}, workers {workers}", flush=True)
    rows = []
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        for r in range(reps):
            t0 = time.perf_counter()
            data = synth(days, N, SEED0 + r)
            t1 = time.perf_counter()
            out = run(spec, data, pool=pool, save=False, verbose=False)
            t2 = time.perf_counter()
            st = dg.compute_stats(out, None, periods=("us",), joint_T=True)
            t3 = time.perf_counter()
            D = out["dump"]
            rows.append(dict(rep=r, seed=SEED0 + r, engine=engine, panel=panel_name, N=N, days=len(days), rebalances=len(D["t"]),
                             first_rebalance=str(pd.Timestamp(D["t"][0]).date()), last_scored=str(pd.Timestamp(D["t_next"][-1]).date()),
                             train_days_first=int(len(data.ls_d.loc[:D["t"][0]])), window=US_WINDOW_DAYS,
                             sec_generate=t1 - t0, sec_oos=out["seconds"], sec_run_total=t2 - t1, sec_stats=t3 - t2, sec_total=t3 - t0,
                             n_fallback=out["n_fallback"], n_stats=len(st)))
            print(f"rep {r}: total {t3 - t0:.1f}s (run {t2 - t1:.1f}s = OOS {out['seconds']:.1f}s + IS; stats {t3 - t2:.1f}s)", flush=True)
    finally:
        pool.shutdown()
    df = pd.DataFrame(rows)
    T = float(df.sec_total.mean())
    R18 = min(100, math.floor(BUDGET / (18 * T)))
    R10 = min(100, math.floor(BUDGET / (10 * T)))
    df["T_mean"], df["R_18cells"], df["R_10cells"] = T, R18, R10
    df.to_csv(OUT / f"us_timing_{panel_name}_{engine}.csv", index=False)
    print(f"T = {T:.1f}s; R(18 cells) = min(100, floor(259200 / (18 x {T:.1f}))) = {R18}; R(10 cells) = {R10}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="numba", choices=["python", "numba"])
    ap.add_argument("--panel", default="protocol")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    main(a.engine, a.panel, a.reps, a.workers)
