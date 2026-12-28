r"""[P4 Part 3·5] 덤프 비교.
Part 3: baseline_v4(bfill) → baseline_v5(drop) 변화. v 가 달라진 (달, 팩터) 칸 수, 실시간 국면 판정(bull, s_last)이 달라진 칸 수,
        사후(IS) 라벨이 달라진 (날, 팩터) 칸 수, 전략별 SR 차이(full 88개월, pre 78개월). 결합 통계는 계산하지 않는다.
Part 5: baseline_v5(jm_engine python) 대 p4/accel(jm_engine numba): 덤프 전 항목 최대 차이 (국면 0, 실수 1e-12 이하 조건).
출력: work/results/p4/{v4_v5_change.csv, v4_v5_sr.csv, accel_identity.csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.config import PERIODS  # noqa: E402
from pipeline.portfolio import sr_stats  # noqa: E402

V4, V5, ACC = ROOT / "work/results/baseline_v4", ROOT / "work/results/baseline_v5", ROOT / "work/results/p4/accel"
OUT = ROOT / "work/results/p4"
RUNS = ("capw_nc2", "capw_nc10", "base_nc2", "base_nc10")
OOS_KEYS = ("beta", "sd", "Q", "lam_e", "v", "mu", "vV", "y", "s_last", "m01", "obj", "obj2", "v2", "bull", "bull2", "W", "W_raw", "mkt_next")
IS_KEYS = ("S_all", "m01", "means", "Qf", "lam_f", "pos", "beta", "sd")
REGIME_KEYS = {"s_last", "bull", "bull2", "S_all", "pos"}


def load(d):
    return (dict(np.load(d / "oos_dump.npz", allow_pickle=True)), dict(np.load(d / "is_dump.npz", allow_pickle=True)),
            pd.read_csv(d / "strategy_returns.csv", index_col=0, parse_dates=True))


def maxdiff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    a, b = a.astype(float), b.astype(float)
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any():
        return np.inf
    return float(np.abs(a[~na] - b[~na]).max()) if (~na).any() else 0.0


def part3():
    rows, srs = [], []
    for r in RUNS:
        o4, i4, R4 = load(V4 / r)
        o5, i5, R5 = load(V5 / r)
        assert (o4["t_next"] == o5["t_next"]).all() and list(o4["factors"]) == list(o5["factors"])
        nv = o4["v"].size
        dv = np.abs(o5["v"] - o4["v"])
        S4, S5 = i4["S_all"], i5["S_all"]
        rows.append(dict(run=r, cells=nv,
                         v_changed=int((dv > 0).sum()), v_changed_gt_1e12=int((dv > 1e-12).sum()),
                         v_max_abs_change=float(dv.max()), v_median_abs_change=float(np.median(dv)),
                         bull_changed=int((o4["bull"] != o5["bull"]).sum()), s_last_changed=int((o4["s_last"] != o5["s_last"]).sum()),
                         bull2_changed=int((o4["bull2"] != o5["bull2"]).sum()),
                         beta_sd_Q_mu_y_maxdiff=max(maxdiff(o4[k], o5[k]) for k in ("beta", "sd", "Q", "lam_e", "mu", "y")),
                         is_days=S4.shape[0], is_cells_compared=int((S5[21:] >= 0).size),
                         is_label_changed=int((S4[21:] != S5[21:]).sum()), is_label_dropped=int((S5 == -1).sum()),
                         # 라벨 0/1 은 임의라서, 국면 평균이 높은 쪽(bull)인지로 바꿔 비교한 값도 낸다
                         is_bull_changed=int(((S4 == np.nanargmax(i4["m01"], 1)[None, :]) != (S5 == np.nanargmax(i5["m01"], 1)[None, :]))[21:].sum()),
                         rt_bull_share_v4=float(o4["bull"].mean()), rt_bull_share_v5=float(o5["bull"].mean())))
        strat = [c for c in R4.columns if not c.startswith("to_")]
        for p, (a, b) in (("full", PERIODS["full"]), ("pre", PERIODS["pre2026"])):
            m = (R4.index >= a) & (R4.index <= b)
            for c in strat:
                s4, s5 = sr_stats(R4.loc[m, c])["SR"], sr_stats(R5.loc[m, c])["SR"]
                srs.append(dict(run=r, period=p, months=int(m.sum()), strategy=c, SR_v4=s4, SR_v5=s5, diff=s5 - s4))
    ch, sr = pd.DataFrame(rows), pd.DataFrame(srs)
    ch.to_csv(OUT / "v4_v5_change.csv", index=False)
    sr.to_csv(OUT / "v4_v5_sr.csv", index=False)
    pd.set_option("display.width", 250)
    print(ch.to_string())
    print(sr.pivot_table(index=["strategy"], columns=["run", "period"], values="diff").round(3).to_string())
    return ch, sr


def part5():
    rows = []
    for r in RUNS:
        if not (ACC / r / "oos_dump.npz").exists():
            print("no accel run", r)
            continue
        o5, i5, R5 = load(V5 / r)
        oa, ia, Ra = load(ACC / r)
        for k in OOS_KEYS:
            rows.append(dict(run=r, item=f"oos.{k}", max_abs_diff=maxdiff(oa[k], o5[k]), kind="regime" if k in REGIME_KEYS else "real"))
        for k in IS_KEYS:
            rows.append(dict(run=r, item=f"is.{k}", max_abs_diff=maxdiff(ia[k], i5[k]), kind="regime" if k in REGIME_KEYS else "real"))
        rows.append(dict(run=r, item="strategy_returns", max_abs_diff=maxdiff(Ra.values, R5.values) if list(Ra.columns) == list(R5.columns) else np.inf,
                         kind="real"))
        obj_rel = float((np.abs(oa["obj"] - o5["obj"]) / np.abs(o5["obj"])).max())
        rows.append(dict(run=r, item="oos.obj (relative)", max_abs_diff=obj_rel, kind="real"))
    df = pd.DataFrame(rows)
    df["pass"] = np.where(df.kind == "regime", df.max_abs_diff == 0, df.max_abs_diff <= 1e-12)
    df["exact"] = df.max_abs_diff == 0
    df.to_csv(OUT / "accel_identity.csv", index=False)
    print(df.groupby("run").agg(items=("item", "size"), passed=("pass", "sum"), exact=("exact", "sum"), worst=("max_abs_diff", "max")).to_string())
    bad = df[~df["pass"]]
    if len(bad):
        print(bad.to_string())
    return df


if __name__ == "__main__":
    which = sys.argv[1:] or ["3", "5"]
    if "3" in which:
        part3()
    if "5" in which:
        part5()
