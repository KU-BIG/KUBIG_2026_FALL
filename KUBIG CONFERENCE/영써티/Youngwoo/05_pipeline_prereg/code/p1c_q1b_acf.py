"""[P1c-Q1 확인] 달별 η̂ 차이(M − S, T − S)의 자기상관(지연 1~6)과 달 고정효과 회귀의 DK 지연 6 t.

사용: python work/code/p1c_q1b_acf.py   (덤프 후처리만, 새 국면 추정 없음)
출력: work/results/p1c/p1c_q1b_acf.csv, p1c_q1b_dk6.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
R1, R1B, OUT = ROOT / "work/results/p1/runs", ROOT / "work/results/p1b/runs", ROOT / "work/results/p1c"
LAGS = range(1, 7)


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


def acf(x, k):
    g = x - x.mean()
    return (g[k:] @ g[:-k]) / (g @ g)


acf_rows, dk_rows = [], []
for nm, path in (("A_s0", R1 / "A_s0"), ("B_s0", R1 / "B_s0"), ("CA_s0", R1B / "CA_s0")):   # B_s0 추가 (1c 후속 지시)
    D = np.load(path / "oos_dump.npz", allow_pickle=True)
    Q, lam, v, mu = D["Q"], D["lam_e"], D["v"], D["mu"]
    tn = pd.to_datetime(D["t_next"])
    eS = np.einsum("tij,ti->tj", Q, mu); eM = np.einsum("tij,ti->tj", Q, v); eT = eM - eS
    L2 = {"S": np.log(eS ** 2), "M": np.log(eM ** 2), "T": np.log(eT ** 2)}
    xc = np.log(lam); xc = xc - xc.mean(1, keepdims=True)
    slope = {k: (xc * (L - L.mean(1, keepdims=True))).sum(1) / (xc ** 2).sum(1) for k, L in L2.items()}   # 달별 η̂
    PER = {"full": np.ones(len(tn), bool), "pre2026": np.asarray(tn <= "2025-12-31")}
    for p, mk in PER.items():
        for lab, a, b in (("M - S", "M", "S"), ("T - S", "T", "S")):
            d = (slope[a] - slope[b])[mk]
            acf_rows.append({"run": nm, "period": p, "diff": lab, **{f"rho{k}": acf(d, k) for k in LAGS},
                             "n": len(d), "approx_2se": 2 / np.sqrt(len(d))})
            y = (L2[a] - L2[b]); y = y - y.mean(1, keepdims=True)
            row = {"run": nm, "period": p, "diff": lab}
            for L in (0, 3, 6):
                bb, tt = dk_reg(xc[mk], y[mk], L)
                row["b_FE"] = bb; row[f"t_DK{L}"] = tt
            dk_rows.append(row)
A = pd.DataFrame(acf_rows); K = pd.DataFrame(dk_rows)
A.to_csv(OUT / "p1c_q1b_acf.csv", index=False); K.to_csv(OUT / "p1c_q1b_dk6.csv", index=False)
print("\n=== ACF ==="); print(A.round(3).to_string(index=False))
print("\n=== DK t ==="); print(K.round(3).to_string(index=False))
