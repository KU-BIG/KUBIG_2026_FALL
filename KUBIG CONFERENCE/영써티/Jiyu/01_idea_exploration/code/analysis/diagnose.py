"""허위 성분 진단 (설계 문서 2.3절): run_mvp.py 결과 폴더의 pc_panel.csv, factor_panel.csv, strategy_returns.csv 로 계산한다.

사용: python3 code/analysis/diagnose.py results/mvp_lam10_vs_sym_capw [--k 5]   (프로젝트 루트)
출력: 같은 폴더의 diagnose.txt

① 축별 사전 위험 비중: 월마다 e_i^2/lam_i 의 비중 (e = Q'v), 평균
② H1' 축별 예측 회귀: Q_i'y = a_i + b_g e_i (절편은 축마다, 기울기는 큰 축 1~k / 작은 축 k+1~N), 월 군집 표준오차
③ H3' 축 순위 구간별: 예측 크기 |e/lam| 평균, 부호 적중률, 기울기 b
④ H2' 팩터 x 월 패널: y = a + gamma*v^S + eta*v^T (v^S = 정적 평균 mu, v^T = v - mu), 월 군집 표준오차, eta - gamma 검정
⑤ 하위 기간 SR (2019-07~2025-12 / 2026)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--k", type=int, default=5)
a = ap.parse_args()
D, K = Path(a.dir), a.k

G = pd.read_csv(D / "pc_panel.csv", index_col="month", parse_dates=True)
N = sum(c.startswith("lam") for c in G.columns)
f, y, lam = (G[[f"{p}{j}" for j in range(N)]].values for p in ("f", "y", "lam"))
BINS = [(1, K), (K + 1, 15), (16, 30), (31, N)]
lines = [f"{D.name}: {len(G)}개월, PC {N}개, k={K}\n"]

# ① 사전 위험 비중
risk = f ** 2 / lam
share = (risk / risk.sum(1, keepdims=True)).mean(0)
lines.append("== ① 축별 사전 위험 비중 (월 평균) ==")
lines.append(f"PC1-{K}: {share[:K].sum():.3f} | PC{K + 1}-{N}: {share[K:].sum():.3f}")
lines.append("  " + " | ".join(f"PC{lo}-{hi}: {share[lo - 1:hi].sum():.3f}" for lo, hi in BINS) + "\n")

# ② H1', ③ H3'
P = pd.DataFrame({"month": np.repeat(G.index.values, N), "axis": np.tile(np.arange(1, N + 1), len(G)),
                  "e": f.ravel(), "y": y.ravel(), "bet": (f / lam).ravel()})


def slope(df, groups):
    """y = a_axis + sum_g b_g * e * 1[g]. 반환: {g: (b, se, t)}"""
    df = df.copy()
    for g, (lo, hi) in groups.items():
        df[g] = df.e * df.axis.between(lo, hi)
    m = smf.ols("y ~ C(axis) - 1 + " + " + ".join(groups), df).fit(cov_type="cluster", cov_kwds={"groups": df.month.astype("int64")})
    return {g: (m.params[g], m.bse[g], m.tvalues[g]) for g in groups}


lines.append("== ② H1' 축별 예측 회귀 (절편은 축마다, 월 군집 SE). 완벽한 예측이면 b=1 ==")
for g, (b, se, t) in slope(P, {"big": (1, K), "small": (K + 1, N)}).items():
    lines.append(f"{g:5s}: b={b:7.3f}  se={se:.3f}  t={t:6.2f}  95% CI [{b - 1.96 * se:.3f}, {b + 1.96 * se:.3f}]")
lines.append("")

lines.append("== ③ H3' 축 순위 구간별 ==")
lines.append(f"{'구간':>8s} {'|e/lam| 평균':>12s} {'부호 적중률':>10s} {'b':>8s} {'t':>7s}")
bs = slope(P, {f"g{lo}_{hi}": (lo, hi) for lo, hi in BINS})
for lo, hi in BINS:
    s = P[P.axis.between(lo, hi) & (P.e != 0)]
    b, se, t = bs[f"g{lo}_{hi}"]
    lines.append(f"{f'PC{lo}-{hi}':>8s} {s.bet.abs().mean():12.3f} {(np.sign(s.e) == np.sign(s.y)).mean():10.3f} {b:8.3f} {t:7.2f}")
lines.append("")

# ④ H2'
F = pd.read_csv(D / "factor_panel.csv", parse_dates=["month"]).assign(vS=lambda x: x.mu, vT=lambda x: x.v - x.mu)
m = smf.ols("y ~ vS + vT", F).fit(cov_type="cluster", cov_kwds={"groups": F.month.astype("int64")})
d = m.t_test("vT - vS = 0")
lines.append("== ④ H2' 정적 평균 vs 타이밍 성분 (팩터 x 월, 월 군집 SE) ==")
lines.append(f"gamma(정적) = {m.params.vS:.3f} (t {m.tvalues.vS:.2f}) | eta(타이밍) = {m.params.vT:.3f} (t {m.tvalues.vT:.2f})")
lines.append(f"eta - gamma = {float(d.effect[0]):.3f} (t {float(d.tvalue[0][0]):.2f}) | 관측 {int(m.nobs)}\n")

# ⑤ 하위 기간 SR
R = pd.read_csv(D / "strategy_returns.csv", index_col="month", parse_dates=True)
R = R[[c for c in R.columns if not c.startswith("to_")]]
sr = lambda r: r.mean() / r.std() * np.sqrt(12)
T = pd.DataFrame({"전체": R.apply(sr), "2019-07~2025-12": R.loc[:"2025-12"].apply(sr), "2026": R.loc["2026-01":].apply(sr)})
lines.append("== ⑤ 하위 기간 연율 SR (2026 은 10개월) ==")
lines.append(T.round(3).to_string())

txt = "\n".join(lines)
(D / "diagnose.txt").write_text(txt)
print(txt)
