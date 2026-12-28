"""[P1b] 진단 보강 (탐색적). 덤프 후처리 + 종목 자료 점검. 새 국면 추정 없음 (symfeat 실행은 p1b_run_all.sh).

사용: python work/code/p1b_analysis.py
입력: work/results/p1/runs/{A_s0..4,B_s0}, work/results/p1b/runs/{CA_s0..4,CB_s0}, 자료 3개(읽기만)
출력: work/results/p1b/*.csv, *.png
기간: full = 2019-07~2026-10 (88), pre2026 = 2019-07~2025-12 (78), y2026 = 기술통계만
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from run_mvp import load  # noqa: E402
from run_mvp_p0 import FLIP17  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R1, R1B = ROOT / "work/results/p1/runs", ROOT / "work/results/p1b/runs"
OUT = ROOT / "work/results/p1b"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "lines.linewidth": 2,
                     "legend.frameon": False})
SEEDS = range(5)


def hdr(s):
    print("\n" + "=" * 8 + " " + s + " " + "=" * 8, flush=True)


def load_run(path):
    D = np.load(path / "oos_dump.npz", allow_pickle=True)
    r = {k: D[k] for k in ("Q", "lam_e", "v", "mu", "y", "beta", "sd", "bull", "s_last", "mkt_next", "obj")}
    r["tn"] = pd.to_datetime(D["t_next"]); r["t"] = pd.to_datetime(D["t"]); r["factors"] = list(D["factors"])
    r["E"] = {"S": np.einsum("tij,ti->tj", r["Q"], r["mu"]), "M": np.einsum("tij,ti->tj", r["Q"], r["v"])}
    r["E"]["T"] = r["E"]["M"] - r["E"]["S"]
    r["Ypc"] = np.einsum("tij,ti->tj", r["Q"], r["y"])
    r["path"] = path
    return r


runs = {**{f"A_s{s}": load_run(R1 / f"A_s{s}") for s in SEEDS}, "B_s0": load_run(R1 / "B_s0"),
        **{f"CA_s{s}": load_run(R1B / f"CA_s{s}") for s in SEEDS}, "CB_s0": load_run(R1B / "CB_s0")}
A0 = runs["A_s0"]
T_, N = A0["v"].shape
tn = A0["tn"]
PER = {"full": np.ones(T_, bool), "pre2026": np.asarray(tn <= "2025-12-31"), "y2026": np.asarray(tn >= "2026-01-01")}


def build(r, view, proj, k=None):
    e, lam, Q = r["E"][view], r["lam_e"], r["Q"]
    mask = np.ones(N, bool) if proj == "full" else (np.arange(N) < k if proj == "D" else np.arange(N) >= k)
    ee = e * mask
    var = (ee ** 2 / lam).sum(1)
    w_raw = np.einsum("tij,tj->ti", Q, ee / lam)
    w = w_raw / np.sqrt(var)[:, None]
    return dict(w=w, w_raw=w_raw, var=var, r=(w * r["y"]).sum(1))


def st(x):
    x = x[np.isfinite(x)]
    m, s = x.mean(), x.std(ddof=1)
    return dict(mean=m, sd=s, SR=m / s * np.sqrt(12), t=m / s * np.sqrt(len(x)), n=len(x))


def dk_reg(f, y, L):
    """풀링 OLS y = a + b f (f, y: (T, m)). Driscoll–Kraay Bartlett(L); L=0 = 달별 군집."""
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


# ======================= 1b-1 =======================
hdr("1b-1 spectral slope eta")
eta_rows, eta_ts = [], {}
for nm, r in runs.items():
    ll = np.log(r["lam_e"])
    targets = {v: np.log(r["E"][v] ** 2) for v in ("M", "S", "T")}
    targets["y"] = np.log(r["Ypc"] ** 2)
    for v, L2 in targets.items():
        if v in ("S", "y") and nm not in ("A_s0", "B_s0", "CA_s0"):
            continue
        xc = ll - ll.mean(1, keepdims=True)
        slopes = (xc * (L2 - L2.mean(1, keepdims=True))).sum(1) / (xc ** 2).sum(1)
        if nm == "A_s0" or (nm == "CA_s0" and v == "M"):
            eta_ts[(nm, v)] = slopes
        for p in ("full", "pre2026"):
            mk = PER[p]
            b_pool, t_pool = dk_reg(ll[mk], L2[mk], 0)
            b_within, t_within = dk_reg(xc[mk], L2[mk] - L2[mk].mean(1, keepdims=True), 0)
            q = np.quantile(slopes[mk], [0.05, 0.25, 0.5, 0.75, 0.95])
            eta_rows.append({"run": nm, "target": v, "period": p, "eta_mean": slopes[mk].mean(), "eta_sd": slopes[mk].std(ddof=1),
                             "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4],
                             "pooled_b": b_pool, "pooled_t_cluster": t_pool, "within_b": b_within, "within_t_cluster": t_within})
ETA = pd.DataFrame(eta_rows)
ETA.to_csv(OUT / "p1b_1_eta.csv", index=False)
print(ETA.round(3).to_string(index=False))

# 위험 몫 기준선
rng = np.random.default_rng(12345)
NS = 2000
base = {}
lam = A0["lam_e"]
for eta in (0, 1, 2):
    sh = np.empty((T_, NS))
    for i in range(T_):
        e = rng.standard_normal((NS, N)) * np.sqrt(lam[i] ** eta)
        q = e ** 2 / lam[i]
        sh[i] = q[:, 5:].sum(1) / q.sum(1)
    base[eta] = sh
obs = {}
for nm in ("A_s0", "B_s0", "CA_s0"):
    r = runs[nm]
    for v in ("M", "S", "T"):
        q = r["E"][v] ** 2 / r["lam_e"]
        obs[(nm, v)] = q[:, 5:].sum(1) / q.sum(1)
rs_rows = []
for p in ("full", "pre2026"):
    mk = PER[p]
    for eta in (0, 1, 2):
        rs_rows.append({"series": f"baseline eta={eta}", "period": p, "mean": base[eta][mk].mean(),
                        "q05_mean": np.quantile(base[eta][mk], 0.05, axis=1).mean(), "q95_mean": np.quantile(base[eta][mk], 0.95, axis=1).mean()})
    for (nm, v), s in obs.items():
        pct1 = np.array([(base[1][i] <= s[i]).mean() for i in range(T_)])
        pct0 = np.array([(base[0][i] <= s[i]).mean() for i in range(T_)])
        pct2 = np.array([(base[2][i] <= s[i]).mean() for i in range(T_)])
        rs_rows.append({"series": f"{nm} {v}", "period": p, "mean": s[mk].mean(), "pct_in_eta1_mean": pct1[mk].mean(),
                        "share_months_above_eta1_q95": (pct1[mk] > 0.95).mean(), "pct_in_eta0_mean": pct0[mk].mean(),
                        "pct_in_eta2_mean": pct2[mk].mean()})
RSB = pd.DataFrame(rs_rows)
RSB.to_csv(OUT / "p1b_1_riskshare_baseline.csv", index=False)
print(RSB.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 3.8))
for eta, col in ((0, "#bbbbbb"), (1, "#888888"), (2, "#555555")):
    lo, hi = np.quantile(base[eta], 0.05, axis=1), np.quantile(base[eta], 0.95, axis=1)
    ax.fill_between(tn, lo, hi, color=col, alpha=0.25, lw=0)
    ax.plot(tn, base[eta].mean(1), color=col, lw=1.2, ls="--", label=f"baseline η={eta} (mean, 5–95%)")
for v, col, lab in (("M", C1, "regime v"), ("S", C2, "static μ̄"), ("T", C3, "timing v − μ̄")):
    ax.plot(tn, obs[("A_s0", v)], color=col, label=f"observed {lab} (A, seed 0)")
ax.set_ylim(0, 1.02); ax.set_ylabel("B5/(A5+B5)"); ax.legend(fontsize=7, ncol=2, loc="lower left")
ax.set_title("1b-1  R share of ex-ante variance (k=5): observed vs e ~ N(0, λ^η) baselines", loc="left")
fig.tight_layout(); fig.savefig(OUT / "p1b_1_riskshare_baseline.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.4))
for (nm, v), col, lab in ((("A_s0", "M"), C1, "regime v (A)"), (("A_s0", "S"), C2, "static μ̄"), (("A_s0", "T"), C3, "timing v − μ̄ (A)"),
                          (("A_s0", "y"), "#666666", "realized y"), (("CA_s0", "M"), C4, "regime v (symfeat A)")):
    ax.plot(A0["t"], eta_ts[(nm, v)], color=col, lw=1.5, label=lab)
for h in (0, 1, 2):
    ax.axhline(h, color="#999999", lw=0.8, ls=":")
ax.set_ylabel("monthly slope η̂_t"); ax.legend(fontsize=7, ncol=3)
ax.set_title("1b-1  slope of log(e²) on log λ across 44 axes, by month", loc="left")
fig.tight_layout(); fig.savefig(OUT / "p1b_1_eta_ts.png", dpi=150); plt.close(fig)

# ======================= 1b-2 =======================
hdr("1b-2 symfeat")
ca = pd.read_csv(R1B / "CA_s0/strategy_returns.csv", index_col=0)
cb = pd.read_csv(R1B / "CB_s0/strategy_returns.csv", index_col=0)
strat = [c for c in ca.columns if not c.startswith("to_")]
eqv = {"max|ret_A - ret_B| (all strategies)": float(np.abs(ca[strat].values - cb[strat].values).max()),
       "max|TO_A - TO_B|": float(np.abs(ca.drop(columns=strat).values - cb.drop(columns=strat).values).max())}
fac = runs["CA_s0"]["factors"]
sgn = np.array([-1.0 if f in FLIP17 else 1.0 for f in fac])
va, vb = runs["CA_s0"]["v"], runs["CB_s0"]["v"]
dv = np.abs(va - sgn * vb)
eqv["max|v_A - D v_B|"] = float(dv.max())
eqv["factor-months with |v_A - D v_B| > 1e-9"] = int((dv > 1e-9).sum())
eqv["max|obj_A - obj_B|"] = float(np.abs(runs["CA_s0"]["obj"] - runs["CB_s0"]["obj"]).max())
eqv["s_last equal (all factor-months)"] = bool((runs["CA_s0"]["s_last"] == runs["CB_s0"]["s_last"]).all())
flipmask = np.broadcast_to(sgn < 0, va.shape)
eqv["bull_A == (bull_B xor flipped) share"] = float((runs["CA_s0"]["bull"] == (runs["CB_s0"]["bull"] ^ flipmask)).mean())
for side in ("A", "B"):     # 비교용: 기존 특징 A_s0 vs B_s0
    pass
eqv["(ref) baseline features: max|ret_A0 - ret_B0|"] = float(np.abs(pd.read_csv(R1 / "A_s0/strategy_returns.csv", index_col=0)[strat].values
                                                                   - pd.read_csv(R1 / "B_s0/strategy_returns.csv", index_col=0)[strat].values).max())
ck = pd.read_csv(OUT / "check_A_s0_nosym/strategy_returns.csv", index_col=0)
eqv["no-symfeat rerun vs P1 A_s0 max diff"] = float(np.abs(ck.values - pd.read_csv(R1 / "A_s0/strategy_returns.csv", index_col=0).values).max())
for kk, vv in eqv.items():
    print(f"{kk}: {vv}")
pd.Series(eqv).to_csv(OUT / "p1b_2_equivariance.csv")
if eqv["factor-months with |v_A - D v_B| > 1e-9"] > 0:
    bad = np.argwhere(dv > 1e-9)
    det = pd.DataFrame([{"t": str(runs["CA_s0"]["t"][i].date()), "factor": fac[j], "flipped": fac[j] in FLIP17,
                         "v_A": va[i, j], "v_B": vb[i, j], "obj_A": runs["CA_s0"]["obj"][i, j], "obj_B": runs["CB_s0"]["obj"][i, j]}
                        for i, j in bad])
    det.to_csv(OUT / "p1b_2_equivariance_mismatch.csv", index=False)
    print(det.head(20).to_string(index=False))

# P1-1 subset
rows = []
for view in ("M", "T"):
    for pj, k, lab in (("full", None, "full"), ("D", 5, "D_k5"), ("R", 5, "R_k5"), ("D", 10, "D_k10")):
        res = {nm: build(r, view, pj, k)["r"] for nm, r in runs.items()}
        for p in ("full", "pre2026", "y2026"):
            mk = PER[p]
            s0 = st(res["CA_s0"][mk]); sd_ = [st(res[f"CA_s{s}"][mk])["SR"] for s in SEEDS]
            rows.append({"view": view, "proj": lab, "period": p, "C_SR": s0["SR"], "C_t": s0["t"], "C_sd": s0["sd"], "C_mean": s0["mean"],
                         "C_SR_seed_lo": min(sd_), "C_SR_seed_hi": max(sd_), "CB_SR": st(res["CB_s0"][mk])["SR"],
                         "A_SR": st(res["A_s0"][mk])["SR"], "B_SR": st(res["B_s0"][mk])["SR"], "A_mean": st(res["A_s0"][mk])["mean"]})
SF = pd.DataFrame(rows)
SF.to_csv(OUT / "p1b_2_symfeat_table.csv", index=False)
print(SF.round(3).to_string(index=False))

# P1-2 decomposition k=5
dec = []
for nm in ("CA_s0", "CB_s0", "A_s0"):
    r = runs[nm]
    for view in ("M", "T"):
        full, D, R = build(r, view, "full"), build(r, view, "D", 5), build(r, view, "R", 5)
        sc = np.sqrt(full["var"])
        rD, rR = (D["w_raw"] * r["y"]).sum(1) / sc, (R["w_raw"] * r["y"]).sum(1) / sc
        for p in ("full", "pre2026"):
            mk = PER[p]
            a, b = st(rD[mk]), st(rR[mk])
            dec.append({"run": nm, "view": view, "period": p, "D_mean": a["mean"], "D_sd": a["sd"], "D_SR": a["SR"],
                        "R_mean": b["mean"], "R_sd": b["sd"], "R_SR": b["SR"], "full_mean": full["r"][mk].mean(),
                        "D_share": a["mean"] / full["r"][mk].mean()})
DEC = pd.DataFrame(dec)
DEC.to_csv(OUT / "p1b_2_symfeat_decomp.csv", index=False)
print(DEC.round(3).to_string(index=False))

# P1-4 groups
GROUPS = {"PC1-5": range(0, 5), "PC6-10": range(5, 10), "PC11-20": range(10, 20), "PC21-44": range(20, 44)}


def fy(r, view):
    if view == "M":
        return r["E"]["M"], r["Ypc"]
    return r["E"]["T"], r["Ypc"] - r["E"]["S"]


g4 = []
for nm in ("CA_s0", "CA_s1", "CA_s2", "CA_s3", "CA_s4", "CB_s0", "A_s0"):
    r = runs[nm]
    for view in ("M", "T"):
        f, y = fy(r, view)
        for p in ("full", "pre2026"):
            mk = PER[p]
            for g, idx in GROUPS.items():
                idx = list(idx)
                ff, yy = f[mk][:, idx], y[mk][:, idx]
                b, t3 = dk_reg(ff, yy, 3)
                g4.append({"run": nm, "view": view, "period": p, "group": g, "var_ratio": ff.var() / yy.var(),
                           "corr": np.corrcoef(ff.ravel(), yy.ravel())[0, 1], "R2_0": 1 - ((yy - ff) ** 2).sum() / (yy ** 2).sum(),
                           "MZ_b": b, "t_NW3": t3})
G4 = pd.DataFrame(g4)
G4.to_csv(OUT / "p1b_2_symfeat_groups.csv", index=False)
m4 = G4[G4.run == "CA_s0"].set_index(["view", "period", "group"]).drop(columns="run")
rng4 = G4[G4.run.str.startswith("CA")].groupby(["view", "period", "group"]).agg(b_lo=("MZ_b", "min"), b_hi=("MZ_b", "max"))
oth = G4[G4.run.isin(["CB_s0", "A_s0"])].pivot_table(index=["view", "period", "group"], columns="run", values="MZ_b").add_prefix("b_")
print(pd.concat([m4, rng4, oth], axis=1).round(3).to_string())
pd.concat([m4, rng4, oth], axis=1).to_csv(OUT / "p1b_2_symfeat_groups_main.csv")

# kappa realtime vs in-sample
kap = []
for nm in ("A_s0", "B_s0", "CA_s0", "CA_s1", "CA_s2", "CA_s3", "CA_s4", "CB_s0"):
    r = runs[nm]
    I = np.load(r["path"] / "is_dump.npz", allow_pickle=True)
    days = pd.to_datetime(I["days"]); S_all = I["S_all"]; m01 = I["m01"]
    bull_state = np.nanargmax(m01, axis=1)
    pos = [days.searchsorted(t, side="right") - 1 for t in r["t"]]
    is_bull = (S_all[pos] == bull_state[None, :]).astype(int)
    rt = r["bull"].astype(int)
    ks = [cohen_kappa_score(is_bull[:, j], rt[:, j]) if len(np.unique(np.r_[is_bull[:, j], rt[:, j]])) == 2 else np.nan for j in range(N)]
    ba = [balanced_accuracy_score(is_bull[:, j], rt[:, j]) if len(np.unique(is_bull[:, j])) == 2 else np.nan for j in range(N)]
    kap.append({"run": nm, "agree": (is_bull == rt).mean(), "kappa_mean": np.nanmean(ks), "kappa_min": np.nanmin(ks),
                "bal_acc_mean": np.nanmean(ba), "realtime_bull_share": rt.mean(), "insample_bull_share": is_bull.mean(),
                "kappa_nan": int(np.isnan(ks).sum())})
KAP = pd.DataFrame(kap)
KAP.to_csv(OUT / "p1b_2_kappa.csv", index=False)
print(KAP.round(3).to_string(index=False))

# ======================= 1b-3 =======================
hdr("1b-3 2026 concentration")
z = np.load(ROOT / "daily_panel.npz", allow_pickle=True)
dates = pd.to_datetime(z["dates"]); codes = list(z["codes"]); RET = z["ret"]; ME = z["mktcap"]
iSS, iSSP, iSK = codes.index("005930"), codes.index("005935"), codes.index("000660")
MEl = np.vstack([np.full(ME.shape[1], np.nan), ME[:-1]])


def vw(excl=()):
    ok = ~np.isnan(RET) & ~np.isnan(MEl)
    if excl:
        ok[:, list(excl)] = False
    with np.errstate(invalid="ignore"):
        return pd.Series(np.where(ok, RET * MEl, 0).sum(1) / np.where(ok, MEl, 0).sum(1), index=dates)


tot = pd.Series(np.nansum(ME, 1), index=dates)
wt = pd.DataFrame({"SS+SKH": (np.nan_to_num(ME[:, iSS]) + np.nan_to_num(ME[:, iSK])) / tot.values,
                   "SS+SSpref+SKH": (np.nan_to_num(ME[:, iSS]) + np.nan_to_num(ME[:, iSK]) + np.nan_to_num(ME[:, iSSP])) / tot.values,
                   "SS": np.nan_to_num(ME[:, iSS]) / tot.values, "SKH": np.nan_to_num(ME[:, iSK]) / tot.values}, index=dates)
wm = wt.groupby(dates.to_period("M")).tail(1)
wm.index = wm.index.to_period("M")
wm = wm.loc["2016-07":]
wm.to_csv(OUT / "p1b_3_weights_monthly.csv")
wsum = pd.concat({"2016-07~2019-06": wm.loc[:"2019-06"].mean(), "2019-07~2025-12": wm.loc["2019-07":"2025-12"].mean(),
                  "2026-01~10 mean": wm.loc["2026-01":].mean(), "2026 max": wm.loc["2026-01":].max(), "2026 min": wm.loc["2026-01":].min()}, axis=1).T
print(wsum.round(3).to_string()); print(wm.loc["2025-10":].round(3).to_string())
wsum.to_csv(OUT / "p1b_3_weights_summary.csv")
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(wm.index.to_timestamp(), wm["SS+SKH"], color=C1, label="Samsung Elec. + SK hynix")
ax.plot(wm.index.to_timestamp(), wm["SS+SSpref+SKH"], color=C2, label="+ Samsung Elec. pref.")
ax.set_ylabel("share of total market cap\n(month-end, KOSPI+KOSDAQ panel)"); ax.legend(loc="upper left")
ax.set_title("1b-3  two-stock weight in the VW market", loc="left")
fig.tight_layout(); fig.savefig(OUT / "p1b_3_weights.png", dpi=150); plt.close(fig)

d = load("daily")
ls, Rm = d["ls"], d["mkt"]
rS = pd.Series(RET[:, iSS], index=dates).reindex(ls.index)
rK = pd.Series(RET[:, iSK], index=dates).reindex(ls.index)
print("missing SS/SKH daily returns in window:", int(rS.isna().sum()), int(rK.isna().sum()))


def r2(y, Xs):
    X = np.column_stack([np.ones(len(y))] + Xs)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    e = y[ok] - X[ok] @ b
    return 1 - e.var() / y[ok].var()


DP = {"2016-07~2025-12": (ls.index >= "2016-07-01") & (ls.index <= "2025-12-31"), "2026-01~10": ls.index >= "2026-01-01"}
reg = []
for p, mk in DP.items():
    for c in ls.columns:
        y_ = ls[c].values[mk]
        a, b_, m_ = rS.values[mk], rK.values[mk], Rm.values[mk]
        reg.append({"period": p, "series": c, "R2_two": r2(y_, [a, b_]), "R2_mkt": r2(y_, [m_]), "R2_mkt_two": r2(y_, [m_, a, b_])})
# PC 일별 z 수익 (그 시점 Q, β, σ: 직전 리밸런싱 월말). [P1c] 2026만 여기서; 2019-07~2025-12는 p1c_analysis.py
tq = A0["t"]
idx_t = np.clip(np.searchsorted(tq.values, ls.index.values, side="left") - 1, 0, T_ - 1)
zz = (ls.values - Rm.values[:, None] * A0["beta"][idx_t]) / A0["sd"][idx_t]
PCd = np.einsum("dij,di->dj", A0["Q"][idx_t][:, :, :5], zz)
for p, mk in {"2026-01~10": DP["2026-01~10"]}.items():   # [P1c] Q2: 2019-06 이전 날짜는 미래 Q를 쓰므로 뺌 (2019-07~ 결과는 p1c_analysis.py)
    for i in range(5):
        y_ = PCd[mk, i]
        reg.append({"period": p, "series": f"PC{i + 1}", "R2_two": r2(y_, [rS.values[mk], rK.values[mk]]),
                    "R2_mkt": r2(y_, [Rm.values[mk]]), "R2_mkt_two": r2(y_, [Rm.values[mk], rS.values[mk], rK.values[mk]])})
REG = pd.DataFrame(reg)
REG["dR2_two_given_mkt"] = REG.R2_mkt_two - REG.R2_mkt
REG.to_csv(OUT / "p1b_3_regressions.csv", index=False)
fac_reg = REG[~REG.series.str.startswith("PC")]
print(fac_reg.groupby("period")[["R2_two", "R2_mkt", "R2_mkt_two", "dR2_two_given_mkt"]].describe().T.round(3).to_string())
top = fac_reg[fac_reg.period == "2026-01~10"].sort_values("R2_two", ascending=False).head(8)
print(top.round(3).to_string(index=False))
pre_top = fac_reg[fac_reg.period == "2016-07~2025-12"].set_index("series").loc[top.series]
print(pre_top.round(3).to_string())
print(REG[REG.series.str.startswith("PC")].round(3).to_string(index=False))

vw_all, vw_ex2, vw_ex3 = vw(), vw((iSS, iSK)), vw((iSS, iSK, iSSP))
cmp = []
for p, (a_, b_) in {"2016-07~2025-12": ("2016-07-01", "2025-12-31"), "2026-01~10": ("2026-01-01", "2026-10-31")}.items():
    j = Rm.loc[a_:b_].index
    cmp.append({"period": p, "corr(Rm, panelVW)": Rm[j].corr(vw_all[j]), "corr(Rm, VW ex 2)": Rm[j].corr(vw_ex2[j]),
                "corr(Rm, VW ex 2+pref)": Rm[j].corr(vw_ex3[j]), "daily sd Rm": Rm[j].std(), "daily sd VW ex 2": vw_ex2[j].std()})
CMP = pd.DataFrame(cmp)
print(CMP.round(4).to_string(index=False))
mo = lambda s: (1 + s).groupby(s.index.to_period("M")).prod() - 1  # noqa: E731
MM = pd.DataFrame({"Rm": mo(Rm), "panel_VW": mo(vw_all.reindex(Rm.index)), "VW_ex2": mo(vw_ex2.reindex(Rm.index)),
                   "VW_ex2pref": mo(vw_ex3.reindex(Rm.index)), "SS": mo(rS.fillna(0)), "SKH": mo(rK.fillna(0))})
MM["Rm_minus_ex2"] = MM.Rm - MM.VW_ex2
MM.loc["2026-01":].to_csv(OUT / "p1b_3_monthly_2026.csv")
print(MM.loc["2026-01":].round(4).to_string())
CMP.to_csv(OUT / "p1b_3_market_compare.csv", index=False)
print("monthly corr(Rm, VW_ex2) 2016-07~2025-12: %.3f, 2026: %.3f" % (MM.loc[:"2025-12"].Rm.corr(MM.loc[:"2025-12"].VW_ex2),
                                                                    MM.loc["2026-01":].Rm.corr(MM.loc["2026-01":].VW_ex2)))

# ======================= 1b-4 =======================
hdr("1b-4 P1-4 supplements")
sup = []
for nm in ("A_s0", "B_s0"):
    r = runs[nm]
    sl = np.sqrt(r["lam_e"])
    for view in ("M", "T"):
        f, y = fy(r, view)
        for p in ("full", "pre2026"):
            mk = PER[p]
            for g, idx in GROUPS.items():
                idx = list(idx)
                fs, ys = f[mk][:, idx] / sl[mk][:, idx], y[mk][:, idx] / sl[mk][:, idx]
                b, t3 = dk_reg(fs, ys, 3)
                per_rank = [(f[mk][:, i].var() / y[mk][:, i].var(), np.corrcoef(f[mk][:, i], y[mk][:, i])[0, 1],
                             dk_reg(f[mk][:, [i]], y[mk][:, [i]], 3)[0]) for i in idx]
                sup.append({"run": nm, "view": view, "period": p, "group": g,
                            "std_var_ratio": fs.var() / ys.var(), "std_corr": np.corrcoef(fs.ravel(), ys.ravel())[0, 1],
                            "std_MZ_b": b, "std_t_NW3": t3,
                            "rankavg_var_ratio": np.mean([x[0] for x in per_rank]), "rankavg_corr": np.mean([x[1] for x in per_rank]),
                            "rankavg_MZ_b": np.mean([x[2] for x in per_rank])})
SUP = pd.DataFrame(sup)
SUP.to_csv(OUT / "p1b_4_p14_supplement.csv", index=False)
print(SUP.round(3).to_string(index=False))

hdr("1b-4 turnover and break-even cost")
tor = []
r = A0
F_next = r["y"] * r["sd"] * np.sqrt(21) + r["beta"] * r["mkt_next"][:, None]     # 월 롱숏 원수익 (y 정의를 거꾸로)
for view, pj, k, lab in (("S", "full", None, "S full"), ("M", "full", None, "M full"), ("M", "D", 5, "M D_k5"),
                         ("M", "R", 5, "M R_k5"), ("M", "D", 10, "M D_k10")):
    b = build(r, view, pj, k)
    u = b["w"] / (r["sd"] * np.sqrt(21)); h = -(r["beta"] * u).sum(1)
    money = (u * F_next).sum(1) + h * r["mkt_next"]
    assert np.allclose(money, b["r"])
    gross_f = np.abs(u).sum(1); gross = gross_f + np.abs(h)
    to_b = np.r_[np.nan, np.abs(np.diff(u, axis=0)).sum(1) + np.abs(np.diff(h))]
    to_f = np.r_[np.nan, np.abs(np.diff(u, axis=0)).sum(1)]
    for p in ("full", "pre2026"):
        mk = PER[p]
        tor.append({"strategy": lab, "period": p, "mean_money_ret": money[mk].mean(), "mean_gross_u": gross_f[mk].mean(),
                    "mean_gross_u_plus_hedge": gross[mk].mean(), "TO_b": np.nanmean(to_b[mk]),
                    "TO_over_gross_factor": np.nanmean(to_f[mk] / gross_f[mk]), "TO_over_gross_incl_hedge": np.nanmean(to_b[mk] / gross[mk]),
                    "breakeven_oneway_bp": money[mk].mean() / np.nanmean(to_b[mk]) * 1e4,
                    "SR": st(money[mk])["SR"]})
TOR = pd.DataFrame(tor)
TOR.to_csv(OUT / "p1b_4_turnover_cost.csv", index=False)
print(TOR.round(3).to_string(index=False))
print("\ndone")
