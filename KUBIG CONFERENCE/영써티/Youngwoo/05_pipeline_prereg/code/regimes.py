"""팩터별 국면 탐색: run_mvp.py 와 같은 jump model 로 44개 anomaly 의 국면을 뽑아 저장한다.

사용: python3 code/analysis/regimes.py [--lam 50] [--volscale]   (프로젝트 루트에서 실행)
출력: results/regimes_lam{lam}/
- regimes_insample.csv : 일별 사후 국면 (전체 기간 2016-07~2026-10 한 번 적합). 1 = 상승(평균 높은 쪽), 0 = 하락
- regimes_realtime.csv : 월말 실시간 국면 (2019-06~2026-09 매달 그 날까지 데이터로 적합, 마지막 날 국면)
- views_realtime.csv   : 그 시점의 다음 달 예상치 v (월 표준편차 단위, run_mvp.py 의 v 와 같음)
- regime_stats.csv     : 팩터별 국면 평균, 상승 비율, 연간 전환 횟수, 평균 지속일, 실시간-사후 일치율
- regimes_insample.png : 사후 국면 지도
표준화(시장 beta 제거, sd)는 run_mvp.py 처럼 그 시점 학습창에서 추정한다. 사후 국면은 전체 기간 추정치를 쓴다.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_mvp import OOS_START, ROOT, adjust, features, jm_best, load  # noqa: E402


def fit(args):
    """z(일별 표준화 수익) → 국면 열(1=상승)과 상승/하락 국면 평균(일)"""
    z, lam, vs = args
    zf = z / np.sqrt((z ** 2).ewm(halflife=63, min_periods=21).mean().shift(1)).bfill() if vs else z   # 전날까지 최근 변동성(반감기 63일)으로 나눔
    X = features(zf).values
    X = (X - X.mean(0)) / X.std(0)
    s = jm_best(X, lam)
    m = [z.values[s == k].mean() if (s == k).any() else np.nan for k in (0, 1)]
    if m[0] > m[1]:          # 평균이 높은 쪽을 1(상승)로 통일
        s, m = 1 - s, m[::-1]
    return s, m[1], m[0]


def spells(s):
    """국면 연속 구간 길이 목록"""
    b = np.flatnonzero(np.diff(s)) + 1
    return np.diff(np.r_[0, b, len(s)])


def main(lam, vs=False):
    out = ROOT / "work" / "results" / (f"regimes_lam{int(lam)}" + ("_vs" if vs else ""))   # [P0] 원본: ROOT/"results"
    out.mkdir(parents=True, exist_ok=True)
    d = load("daily")
    ls, mkt = d["ls"], d["mkt"]
    names = list(ls.columns)
    pool = ProcessPoolExecutor()

    # ---- 사후 국면 (전체 기간 한 번)
    beta, sd = adjust(ls, mkt, ls.index)
    Z = (ls - np.outer(mkt, beta)) / sd
    res = list(pool.map(fit, [(Z[c], lam, vs) for c in names]))
    S = pd.DataFrame({c: r[0] for c, r in zip(names, res)}, index=ls.index)
    S.to_csv(out / "regimes_insample.csv")
    yrs = len(S) / 252
    stats = pd.DataFrame({
        "bull_mean_mo": [r[1] * np.sqrt(21) for r in res],          # 월 표준편차 단위
        "bear_mean_mo": [r[2] * np.sqrt(21) for r in res],
        "bull_share": S.mean().values,
        "switches_per_yr": [(np.diff(S[c]) != 0).sum() / yrs for c in names],
        "mean_spell_days": [spells(S[c].values).mean() for c in names],
    }, index=names)

    # ---- 실시간 국면 (매달 말, 그 날까지의 데이터만)
    months = pd.date_range(pd.Timestamp(OOS_START) - pd.offsets.MonthBegin(1), ls.index[-1], freq="MS")[:-1]
    RT, V = {}, {}
    for t in months:
        t_end = t + pd.offsets.MonthEnd(0)
        tr = ls.index[ls.index <= t_end]
        b, s_ = adjust(ls, mkt, tr)
        Zt = (ls.loc[tr] - np.outer(mkt.loc[tr], b)) / s_
        rr = list(pool.map(fit, [(Zt[c], lam, vs) for c in names]))
        RT[t_end] = [r[0][-1] for r in rr]
        V[t_end] = [(r[1] if r[0][-1] == 1 else r[2]) * np.sqrt(21) for r in rr]
        print(t_end.date(), "상승 국면 팩터 수", int(sum(RT[t_end])), flush=True)
    RT = pd.DataFrame(RT, index=names).T
    V = pd.DataFrame(V, index=names).T
    RT.to_csv(out / "regimes_realtime.csv")
    V.to_csv(out / "views_realtime.csv")
    last_day = [S.index[S.index <= t].max() for t in RT.index]   # 그 달 마지막 거래일의 사후 국면과 비교
    stats["realtime_agree"] = (RT.values == S.loc[last_day].values).mean(0)
    stats["realtime_bull_share"] = RT.mean().values
    stats.round(3).to_csv(out / "regime_stats.csv")

    # ---- 점검
    assert set(np.unique(S.values)) <= {0, 1} and (stats.bull_mean_mo >= stats.bear_mean_mo).all()
    print(stats.round(2).sort_values("switches_per_yr").to_string())
    print("\n평균: 연간 전환 %.1f회, 평균 지속 %.0f일, 실시간-사후 일치 %.0f%%"
          % (stats.switches_per_yr.mean(), stats.mean_spell_days.mean(), stats.realtime_agree.mean() * 100))

    # ---- 그림: 사후 국면 지도
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = stats.sort_values("bull_share").index
    fig, ax = plt.subplots(figsize=(13, 10))
    ax.imshow(S[order].T.values, aspect="auto", cmap="RdYlGn", interpolation="nearest", vmin=-0.3, vmax=1.3)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    yi = [i for i, dt in enumerate(S.index) if dt.month == 1 and (i == 0 or S.index[i - 1].month == 12)]
    ax.set_xticks(yi, [S.index[i].year for i in yi])
    ax.axvline(S.index.searchsorted(pd.Timestamp(OOS_START)), color="k", lw=1, ls="--")
    ax.set_title(f"Factor regimes (in-sample jump model, lambda={lam:g}{', vol-scaled' if vs else ''}); green = bull, red = bear; dashed = OOS start")
    fig.tight_layout()
    fig.savefig(out / "regimes_insample.png", dpi=130)
    print("저장:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=50.0)
    ap.add_argument("--volscale", action="store_true", help="특징을 최근 변동성으로 나눈 값으로 만든다(국면 평균 v 는 원래 z)")
    a = ap.parse_args()
    main(a.lam, a.volscale)
