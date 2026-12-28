"""원래 z vs 변동성 조정 z 의 PCA 축 비교 (run_mvp.py 와 같은 Z, 같은 학습창). 사용: python3 code/analysis/pca_compare.py code/analysis  (프로젝트 루트)"""   # [P0] 원본은 docstring 닫는 따옴표가 없어 SyntaxError
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
from run_mvp import OOS_START, adjust, load  # noqa: E402

K = 5
d = load("daily"); ls, mkt = d["ls"], d["mkt"]


def pca(Z):
    e, Q = np.linalg.eigh(Z.cov().values)
    return e[::-1], Q[:, ::-1]


def volscale(Z):
    return Z / np.sqrt((Z ** 2).ewm(halflife=63, min_periods=21).mean().shift(1)).bfill()


def sim(Qa, Qb, k=K):
    """상위 k축 공간 겹침: 1 = 같은 공간, k/N 근처 = 무관"""
    return np.linalg.norm(Qa[:, :k].T @ Qb[:, :k]) ** 2 / k


def Zof(tr):
    b, s = adjust(ls, mkt, tr)
    return (ls.loc[tr] - np.outer(mkt.loc[tr], b)) / s


# 1) 전체 기간
Z = Zof(ls.index); Zs = volscale(Z)
e, Q = pca(Z); es, Qs = pca(Zs)
print("전체 기간: 상위 5축 공간 겹침 %.3f (무관하면 약 %.3f)" % (sim(Q, Qs), K / Q.shape[0]))
print("축별 |cos| (j번째 축끼리):", np.round(np.abs((Q[:, :K] * Qs[:, :K]).sum(0)), 2))
print("설명 비율 상위5 원래:", np.round(e[:K] / e.sum(), 3), "합", round(e[:K].sum() / e.sum(), 3))
print("설명 비율 상위5 조정:", np.round(es[:K] / es.sum(), 3), "합", round(es[:K].sum() / es.sum(), 3))
load1 = pd.DataFrame({"orig_PC1": Q[:, 0], "vs_PC1": Qs[:, 0]}, index=ls.columns)
load1 *= np.sign(load1.sum())
print("PC1 적재 상위:\n", load1.reindex(load1.orig_PC1.abs().sort_values(ascending=False).index).head(8).round(2).to_string())

# 2) 실시간(확장창) 매달: 원래 vs 조정, 그리고 원래 축이 2025-12 → 2026 사이 얼마나 바뀌었나
months = pd.date_range(pd.Timestamp(OOS_START) - pd.offsets.MonthBegin(1), ls.index[-1], freq="MS")[:-1]
rows = []
for t in months:
    tr = ls.index[ls.index <= t + pd.offsets.MonthEnd(0)]
    Zt = Zof(tr); _, Qa = pca(Zt); _, Qb = pca(volscale(Zt))
    rows.append((t.strftime("%Y-%m"), sim(Qa, Qb), Qa))
r = pd.Series({m: s for m, s, _ in rows})
print("\n실시간 매달 상위5축 겹침(원래 vs 조정): 평균 %.3f, 최소 %.3f (%s)" % (r.mean(), r.min(), r.idxmin()))
print(r.groupby(r.index.str[:4]).mean().round(3).to_string())
Qd = {m: Qa for m, _, Qa in rows}
print("\n원래 축의 2026 변화: 2025-12 vs 2026-09 겹침 %.3f | 2024-12 vs 2025-12 겹침 %.3f"
      % (sim(Qd["2025-12"], Qd["2026-09"]), sim(Qd["2024-12"], Qd["2025-12"])))
_, Qp = pca(Zof(ls.index[ls.index < "2026-01-01"]))
print("2026 이전만으로 구한 축 vs 전체 기간 축 겹침: 원래 %.3f" % sim(Qp, Q))
