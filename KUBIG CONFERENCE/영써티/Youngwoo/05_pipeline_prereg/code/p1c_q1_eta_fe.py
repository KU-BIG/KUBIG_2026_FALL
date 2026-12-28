"""[P1c-Q1] η̂ 차이의 기준 추정량: (log e_V² − log e_S²)를 log λ에 달 고정효과로 회귀, Driscoll–Kraay t.

사용: python work/code/p1c_q1_eta_fe.py   (덤프 후처리만, 새 국면 추정 없음)
출력: work/results/p1c/p1c_q1_eta_diff_fe.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[2]
R1, R1B, OUT = ROOT / "work/results/p1/runs", ROOT / "work/results/p1b/runs", ROOT / "work/results/p1c"


def dk_reg(f, y, L):
    """p1b/p1c와 같은 함수: 풀링 OLS y = a + b f, Driscoll–Kraay Bartlett(L), L=0 = 달 군집."""
    Tn, mm = f.shape
    X = np.stack([np.ones(f.size), f.ravel()], 1); yy = y.ravel()
    XtX = X.T @ X
    beta = np.linalg.solve(XtX, X.T @ yy)
    e = yy - X @ beta
    g = (X * e[:, None]).reshape(Tn, mm, 2).sum(1)
    S = g.T @ g
    for l in range(1, L + 1):
        G = g[l:].T @ g[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    Vb = np.linalg.solve(XtX, np.linalg.solve(XtX, S).T)
    return beta[1], beta[1] / np.sqrt(Vb[1, 1])


rows = []
for nm, path in (("A_s0", R1 / "A_s0"), ("B_s0", R1 / "B_s0"), ("CA_s0", R1B / "CA_s0")):
    D = np.load(path / "oos_dump.npz", allow_pickle=True)
    Q, lam, v, mu = D["Q"], D["lam_e"], D["v"], D["mu"]
    tn = pd.to_datetime(D["t_next"])
    eS = np.einsum("tij,ti->tj", Q, mu); eM = np.einsum("tij,ti->tj", Q, v); eT = eM - eS
    L2 = {v_: np.log(e ** 2) for v_, e in (("S", eS), ("M", eM), ("T", eT))}
    ll = np.log(lam)
    xc = ll - ll.mean(1, keepdims=True)                                     # 달 고정효과 = 달 안에서 평균 제거
    PER = {"full": np.ones(len(tn), bool), "pre2026": np.asarray(tn <= "2025-12-31")}
    for p, mk in PER.items():
        for lab, d in (("M - S", L2["M"] - L2["S"]), ("T - S", L2["T"] - L2["S"]), ("M", L2["M"]), ("S", L2["S"]), ("T", L2["T"])):
            dc = d - d.mean(1, keepdims=True)
            b0, t0 = dk_reg(xc[mk], dc[mk], 0)
            b3, t3 = dk_reg(xc[mk], dc[mk], 3)
            rows.append({"run": nm, "period": p, "target": lab, "b_FE": b0, "t_DK0": t0, "t_DK3": t3, "n_months": int(mk.sum())})
R = pd.DataFrame(rows)
R.to_csv(OUT / "p1c_q1_eta_diff_fe.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
