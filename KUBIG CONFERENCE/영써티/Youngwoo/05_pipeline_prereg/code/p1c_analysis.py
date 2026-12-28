"""[P1c] 1b 후속 진단 (탐색적). 덤프 후처리와 외부 KOSPI 대조. 새 국면 추정 없음.

사용: python work/code/p1c_analysis.py   (Python313; KOSPI 원자료는 p1c_fetch_kospi.py가 먼저 받아 둔다)
입력: work/results/p1/runs/{A_s0,B_s0}, work/results/p1b/runs/{CA_s0,CB_s0}, 자료 3개(읽기만), work/data_ext/kospi_KS11_daily.csv
출력: work/results/p1c/*.csv
기간: full = 2019-07~2026-10 (88), pre2026 = 2019-07~2025-12 (78)
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_mvp import load  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R1, R1B = ROOT / "work/results/p1/runs", ROOT / "work/results/p1b/runs"
OUT = ROOT / "work/results/p1c"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)
GROUPS = {"PC1-5": range(0, 5), "PC6-10": range(5, 10), "PC11-20": range(10, 20), "PC21-44": range(20, 44)}


def hdr(s):
    print("\n" + "=" * 8 + " " + s + " " + "=" * 8, flush=True)


def load_run(path):
    D = np.load(path / "oos_dump.npz", allow_pickle=True)
    r = {k: D[k] for k in ("Q", "lam_e", "v", "mu", "y", "beta", "sd")}
    r["tn"] = pd.to_datetime(D["t_next"]); r["t"] = pd.to_datetime(D["t"])
    r["E"] = {"S": np.einsum("tij,ti->tj", r["Q"], r["mu"]), "M": np.einsum("tij,ti->tj", r["Q"], r["v"])}
    r["E"]["T"] = r["E"]["M"] - r["E"]["S"]
    r["Ypc"] = np.einsum("tij,ti->tj", r["Q"], r["y"])
    # (a) 고유벡터 부호 정규화: 각 열에서 절댓값이 가장 큰 성분이 양수가 되게
    Q = r["Q"]
    imax = np.abs(Q).argmax(1)                                              # (T, N): 열 j의 최대 성분 행
    sgn = np.sign(np.take_along_axis(Q, imax[:, None, :], 1)[:, 0, :])     # (T, N)
    r["sgn"] = sgn
    return r


runs = {"A_s0": load_run(R1 / "A_s0"), "B_s0": load_run(R1 / "B_s0"), "CA_s0": load_run(R1B / "CA_s0"), "CB_s0": load_run(R1B / "CB_s0")}
A0 = runs["A_s0"]
T_, N = A0["v"].shape
tn = A0["tn"]
PER = {"full": np.ones(T_, bool), "pre2026": np.asarray(tn <= "2025-12-31")}


def hac_mean(x, L=3):
    """평균과 NW(L) t (Bartlett)."""
    x = x[np.isfinite(x)]
    n = len(x); g = x - x.mean()
    S = (g @ g) / n
    for l in range(1, L + 1):
        S += 2 * (1 - l / (L + 1)) * (g[l:] @ g[:-l]) / n
    return x.mean(), x.mean() / np.sqrt(S / n)


def dk_reg(f, y, L):
    """풀링 OLS y = a + b f (f, y: (T, m)). Driscoll–Kraay Bartlett(L). (p1b_analysis.py와 같은 함수)"""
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


# ======================= 1c-1 =======================
hdr("1c-1 eta difference tests")


def month_slopes(r, L2):
    ll = np.log(r["lam_e"])
    xc = ll - ll.mean(1, keepdims=True)
    return (xc * (L2 - L2.mean(1, keepdims=True))).sum(1) / (xc ** 2).sum(1)


rows = []
for nm in ("A_s0", "B_s0", "CA_s0"):
    r = runs[nm]
    sl = {v: month_slopes(r, np.log(r["E"][v] ** 2)) for v in ("M", "S", "T")}
    for p, mk in PER.items():
        for lab, d in (("M - S", sl["M"] - sl["S"]), ("T - S", sl["T"] - sl["S"])):
            m, t = hac_mean(d[mk])
            rows.append({"run": nm, "period": p, "diff": lab, "mean": m, "t_NW3": t, "sd": d[mk].std(ddof=1),
                         "share_months_pos": (d[mk] > 0).mean(), "n": int(mk.sum())})
ETAD = pd.DataFrame(rows)
ETAD.to_csv(OUT / "p1c_1_eta_diff.csv", index=False)
print(ETAD.round(3).to_string(index=False))

# ======================= 1c-2 =======================
hdr("1c-2 MZ estimator variants")
for nm, r in runs.items():
    s = r["sgn"]
    print(f"{nm}: share of (month, axis) with sign flipped by normalisation = {(s < 0).mean():.3f}; "
          f"share of axis-month pairs whose normalised sign differs from previous month (raw Q) = "
          f"{(s[1:] != s[:-1]).mean():.3f}")


def fy(r, view, signnorm):
    s = r["sgn"] if signnorm else 1.0
    if view == "M":
        return r["E"]["M"] * s, r["Ypc"] * s
    return r["E"]["T"] * s, (r["Ypc"] - r["E"]["S"]) * s


VARIANTS = {"base": (False, False), "a_signnorm": (True, False), "b_rankFE": (False, True), "ab_both": (True, True)}
g = []
for nm, r in runs.items():
    for vn, (sn, fe) in VARIANTS.items():
        for view in ("M", "T"):
            f, y = fy(r, view, sn)
            for p, mk in PER.items():
                for gname, idx in GROUPS.items():
                    ff, yy = f[mk][:, list(idx)], y[mk][:, list(idx)]
                    if fe:
                        ff, yy = ff - ff.mean(0), yy - yy.mean(0)
                    b, t3 = dk_reg(ff, yy, 3)
                    g.append({"run": nm, "variant": vn, "view": view, "period": p, "group": gname, "MZ_b": b, "t_NW3": t3,
                              "corr": np.corrcoef(ff.ravel(), yy.ravel())[0, 1]})
G = pd.DataFrame(g)
G.to_csv(OUT / "p1c_2_mz_variants.csv", index=False)
wide = G.pivot_table(index=["variant", "view", "period", "group"], columns="run", values=["MZ_b", "t_NW3"])
wide = wide.reindex(index=pd.MultiIndex.from_product([list(VARIANTS), ["M", "T"], ["full", "pre2026"], list(GROUPS)]))
wide.to_csv(OUT / "p1c_2_mz_variants_wide.csv")
print(wide.round(3).to_string())
chk = []
for vn in VARIANTS:
    a = G[(G.run == "CA_s0") & (G.variant == vn)].set_index(["view", "period", "group"])
    b = G[(G.run == "CB_s0") & (G.variant == vn)].set_index(["view", "period", "group"])
    d = (a.MZ_b - b.MZ_b).abs()
    chk.append({"variant": vn, "max|b_CA - b_CB|": d.max(), "cells_diff>1e-9": int((d > 1e-9).sum()), "cells": len(d),
                "max|t_CA - t_CB|": (a.t_NW3 - b.t_NW3).abs().max()})
CHK = pd.DataFrame(chk)
CHK.to_csv(OUT / "p1c_2_ca_cb_check.csv", index=False)
print(CHK.to_string(index=False))
# 원리 점검: B의 E, Ypc 가 A 기준 좌표에서 열 부호만 다른지 (CA vs CB)
ca, cb = runs["CA_s0"], runs["CB_s0"]
ratio = np.sign(ca["Ypc"] * cb["Ypc"])
print("CA vs CB: max| |Ypc_A| - |Ypc_B| | =", float(np.abs(np.abs(ca["Ypc"]) - np.abs(cb["Ypc"])).max()),
      "; max| |E_M,A| - |E_M,B| | =", float(np.abs(np.abs(ca["E"]["M"]) - np.abs(cb["E"]["M"])).max()),
      "; share of (month, axis) with opposite sign (raw) =", float((ratio < 0).mean()),
      "; after sign-normalisation =", float((np.sign(ca["Ypc"] * ca["sgn"] * cb["Ypc"] * cb["sgn"]) < 0).mean()))

# ======================= Q2 재계산: PC 일별 회귀 (2019-07 이후만) =======================
hdr("Q2 rerun: PC daily regressions from 2019-07")
z = np.load(ROOT / "daily_panel.npz", allow_pickle=True)
dates = pd.to_datetime(z["dates"]); codes = list(z["codes"]); RET = z["ret"]; ME = z["mktcap"]
iSS, iSK = codes.index("005930"), codes.index("000660")
d = load("daily")
ls, Rm = d["ls"], d["mkt"]
rS = pd.Series(RET[:, iSS], index=dates).reindex(ls.index).values
rK = pd.Series(RET[:, iSK], index=dates).reindex(ls.index).values


def r2(y, Xs):
    X = np.column_stack([np.ones(len(y))] + Xs)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    e = y[ok] - X[ok] @ b
    return 1 - e.var() / y[ok].var()


DP = {"2019-07~2025-12": (ls.index >= "2019-07-01") & (ls.index <= "2025-12-31"), "2026-01~10": ls.index >= "2026-01-01"}
tq = A0["t"]
idx_t = np.searchsorted(tq.values, ls.index.values, side="left") - 1      # 직전(엄격히 이전) 리밸런싱 월말
pcr = []
for nm in ("A_s0", "B_s0", "CA_s0"):
    r = runs[nm]
    for p, mk in DP.items():
        assert (idx_t[mk] >= 0).all() and (tq.values[idx_t[mk]] < ls.index.values[mk]).all()
        it = idx_t[mk]
        zz = (ls.values[mk] - Rm.values[mk][:, None] * r["beta"][it]) / r["sd"][it]
        PCd = np.einsum("dij,di->dj", r["Q"][it][:, :, :5], zz)
        for i in range(5):
            y_ = PCd[:, i]
            pcr.append({"run": nm, "period": p, "series": f"PC{i + 1}", "R2_two": r2(y_, [rS[mk], rK[mk]]), "R2_mkt": r2(y_, [Rm.values[mk]]),
                        "R2_mkt_two": r2(y_, [Rm.values[mk], rS[mk], rK[mk]])})
PCR = pd.DataFrame(pcr)
PCR["dR2_two_given_mkt"] = PCR.R2_mkt_two - PCR.R2_mkt
PCR.to_csv(OUT / "p1c_q2_pc_regressions.csv", index=False)
print(PCR.round(3).to_string(index=False))

# ======================= 1c-3 KOSPI =======================
hdr("1c-3 KOSPI comparison")
kp = ROOT / "work/data_ext/kospi_KS11_daily.csv"
hs = pd.read_csv(ROOT / "work/data_ext/hashes.csv")
h_now = hashlib.sha256(kp.read_bytes()).hexdigest()
print("hash check:", h_now == hs.sha256.iloc[0], h_now)
K = pd.read_csv(kp, index_col=0, parse_dates=True)["Close"].sort_index()
k_d = K.pct_change()
MEl = np.vstack([np.full(ME.shape[1], np.nan), ME[:-1]])
ok = ~np.isnan(RET) & ~np.isnan(MEl)
with np.errstate(invalid="ignore"):
    pvw = pd.Series(np.where(ok, RET * MEl, 0).sum(1) / np.where(ok, MEl, 0).sum(1), index=dates)
daily = pd.DataFrame({"Rm": Rm, "panel_VW": pvw.reindex(Rm.index)})
miss_k = daily.index.difference(K.index); extra_k = K.loc["2016-07-01":"2026-10-31"].index.difference(daily.index)
print(f"trading days: panel {len(daily)}, KOSPI-only days {len(extra_k)}, panel-only days {len(miss_k)}")
print("panel-only days:", list(miss_k.date)[:10], "KOSPI-only days:", list(extra_k.date)[:10])
daily["KOSPI"] = k_d.reindex(daily.index)
mo = lambda s: (1 + s).groupby(s.index.to_period("M")).prod() - 1  # noqa: E731
Kme = K.groupby(K.index.to_period("M")).last()
MM = pd.DataFrame({"Rm": mo(daily.Rm), "panel_VW": mo(daily.panel_VW), "KOSPI": Kme.pct_change()}).loc["2016-07":"2026-10"]
MM["Rm-KOSPI"] = MM.Rm - MM.KOSPI
MM["panelVW-KOSPI"] = MM.panel_VW - MM.KOSPI
MM.to_csv(OUT / "p1c_3_monthly.csv")
cmp = []
for p, (a_, b_) in {"2016-07~2025-12": ("2016-07", "2025-12"), "2019-07~2025-12": ("2019-07", "2025-12"),
                    "2019-07~2026-10": ("2019-07", "2026-10"), "2026-01~10": ("2026-01", "2026-10")}.items():
    m = MM.loc[a_:b_]
    dd = daily.loc[a_:b_].dropna()
    cmp.append({"period": p, "months": len(m), "corr_m(Rm,KOSPI)": m.Rm.corr(m.KOSPI), "corr_m(panelVW,KOSPI)": m.panel_VW.corr(m.KOSPI),
                "corr_d(Rm,KOSPI)": dd.Rm.corr(dd.KOSPI), "corr_d(panelVW,KOSPI)": dd.panel_VW.corr(dd.KOSPI),
                "mean(Rm-KOSPI)": m["Rm-KOSPI"].mean(), "sd(Rm-KOSPI)": m["Rm-KOSPI"].std(), "mean|Rm-KOSPI|": m["Rm-KOSPI"].abs().mean(),
                "mean(panelVW-KOSPI)": m["panelVW-KOSPI"].mean(), "sd(panelVW-KOSPI)": m["panelVW-KOSPI"].std(),
                "mean Rm": m.Rm.mean(), "mean KOSPI": m.KOSPI.mean()})
CMP = pd.DataFrame(cmp)
CMP.to_csv(OUT / "p1c_3_compare.csv", index=False)
print(CMP.round(4).T.to_string())
print(MM.loc["2026-01":].round(4).to_string())
print("largest |Rm-KOSPI| months (2016-07~2025-12):")
print(MM.loc[:"2025-12"].reindex(MM.loc[:"2025-12"]["Rm-KOSPI"].abs().sort_values(ascending=False).index).head(5).round(4).to_string())
print("\ndone")
