"""[P1] 1단계 탐색적 진단: 덤프(oos_dump.npz) 후처리만 한다. 새 국면 추정 없음.

사용: python work/code/p1_analysis.py   (p1_run_all.sh 실행 뒤, 루트 어디서든)
입력: work/results/p1/runs/{A,B}_s{0..4}/oos_dump.npz, work/results/p1/check_*/, work/results/p0_mvp_lam10_vs/
출력: work/results/p1/*.csv, *.png
표기: 예상치 S = 정적 μ̄, M = 국면 v, T = 타이밍 v − μ̄. 주 결과 = A_s0.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "work" / "results" / "p1"
RUNS = P1 / "runs"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
C1, C2, C3, GRID, TXT = "#257de0", "#f47230", "#00b894", "#e6e6e6", "#191919"
plt.rcParams.update({"axes.edgecolor": "#999999", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "lines.linewidth": 2,
                     "text.color": TXT, "axes.labelcolor": TXT, "legend.frameon": False})
KS = [1, 3, 5, 10]
SEEDS = range(5)
PERIODS = {"full": None, "pre2026": ("2019-07-01", "2025-12-31"), "y2026": ("2026-01-01", "2026-10-31")}


def hdr(s):
    print("\n" + "=" * 8 + " " + s + " " + "=" * 8)


# ---------------- 적재 ----------------
def load_run(name):
    D = np.load(RUNS / name / "oos_dump.npz", allow_pickle=True)
    r = {k: D[k] for k in ("Q", "lam_e", "v", "mu", "y", "beta", "sd", "obj", "obj2", "v2", "bull", "bull2", "W", "W_raw")}
    r["tn"] = pd.to_datetime(D["t_next"]); r["t"] = pd.to_datetime(D["t"]); r["names"] = list(D["names"])
    r["E"] = {"S": np.einsum("tij,ti->tj", r["Q"], r["mu"]), "M": np.einsum("tij,ti->tj", r["Q"], r["v"])}
    r["E"]["T"] = r["E"]["M"] - r["E"]["S"]
    r["Ypc"] = np.einsum("tij,ti->tj", r["Q"], r["y"])
    return r


runs = {f"{g}_s{s}": load_run(f"{g}_s{s}") for g in "AB" for s in SEEDS}
A0 = runs["A_s0"]
T_, N = A0["v"].shape
tn = A0["tn"]


def pmask(p):
    if PERIODS[p] is None:
        return np.ones(T_, bool)
    a, b = PERIODS[p]
    return np.asarray((tn >= a) & (tn <= b))


def build(r, view, proj, k=None):
    """비중(정규화), 정규화 전 비중, 사전 분산, 수익. proj: full / D / R"""
    e, lam, Q = r["E"][view], r["lam_e"], r["Q"]
    mask = np.ones(N, bool) if proj == "full" else (np.arange(N) < k if proj == "D" else np.arange(N) >= k)
    ee = e * mask
    var = (ee ** 2 / lam).sum(1)
    w_raw = np.einsum("tij,tj->ti", Q, ee / lam)
    w = w_raw / np.sqrt(var)[:, None]
    ret = (w * r["y"]).sum(1)
    return dict(w=w, w_raw=w_raw, var=var, r=ret)


def turnovers(r, w):
    to_a = np.r_[np.nan, np.abs(np.diff(w, axis=0)).sum(1)]
    u = w / (r["sd"] * np.sqrt(21))                    # 원 롱숏 금액 비중
    h = -(r["beta"] * u).sum(1)                        # β 헤지 다리(시장)
    to_b = np.r_[np.nan, np.abs(np.diff(u, axis=0)).sum(1) + np.abs(np.diff(h))]
    return to_a, to_b


def st(x):
    x = x[np.isfinite(x)]
    m, s = x.mean(), x.std(ddof=1)
    return dict(mean=m, sd=s, SR=m / s * np.sqrt(12), t=m / s * np.sqrt(len(x)), n=len(x), cum=x.sum())


# ---------------- 0. 결정 적용 확인 ----------------
hdr("0. decisions")
chk = {}
a = pd.read_csv(ROOT / "work/results/p0_mvp_lam10_vs/strategy_returns.csv", index_col=0, parse_dates=True)
b = pd.read_csv(P1 / "check_off/strategy_returns.csv", index_col=0, parse_dates=True)
chk["off_vs_p0_maxdiff(returns+TO)"] = float(np.abs(a.values - b.values).max())
c = pd.read_csv(P1 / "check_s88/strategy_returns.csv", index_col=0, parse_dates=True)
strat = [x for x in a.columns if not x.startswith("to_")]
chk["s88_months"] = len(c); chk["s88_first"] = str(c.index[0].date()); chk["s88_last"] = str(c.index[-1].date())
ov = c.loc[a.index]
chk["s88_vs_p0_overlap87_maxdiff_returns"] = float(np.abs(ov[strat].values - a[strat].values).max())
tos = [x for x in a.columns if x.startswith("to_")]
chk["s88_vs_p0_TO_maxdiff_excl_2019-08"] = float(np.abs(ov[tos].iloc[1:].values - a[tos].iloc[1:].values).max())
sA = pd.read_csv(RUNS / "A_s0/strategy_returns.csv", index_col=0, parse_dates=True)
chk["A_s0_months"] = len(sA)
# 덤프 재구성 = 실행 결과 (M0, M1, D_k5, R_k5)
for nm, (vw, pj, k) in {"M0_static": ("S", "full", None), "M1_full": ("M", "full", None), "D_k5": ("M", "D", 5), "R_k5": ("M", "R", 5)}.items():
    chk[f"recon_{nm}_maxdiff"] = float(np.abs(build(A0, vw, pj, k)["r"] - sA[nm].values).max())
# D3: V 전략 (국면과 무관) 지연 전후
cs = pd.read_csv(P1 / "check_s88/strategy_returns.csv", index_col=0, parse_dates=True)
chk["V_SR_bm_nolag(check_s88)"] = st(cs["V_valuation"].values)["SR"]
chk["V_SR_bm_lag1(A_s0)"] = st(sA["V_valuation"].values)["SR"]
# D4: 정적은 부호와 무관해야
chk["static_A_vs_B_maxdiff"] = float(np.abs(build(A0, "S", "full")["r"] - build(runs["B_s0"], "S", "full")["r"]).max())
for kk, vv in chk.items():
    print(f"{kk}: {vv}")
pd.Series(chk).to_csv(P1 / "p1_0_checks.csv")

# D2 진단
d2 = []
for nm, r in runs.items():
    obj, obj2 = r["obj"], r["obj2"]
    dec = obj2 - obj
    imp = dec > 1e-9 * np.abs(obj2)
    d2.append({"run": nm, "factor_months": obj.size, "share_obj_decreased": imp.mean(),
               "mean_decrease_if_decreased": dec[imp].mean() if imp.any() else 0.0,
               "mean_rel_decrease_if_decreased": (dec[imp] / obj2[imp]).mean() if imp.any() else 0.0,
               "mean_decrease_all": dec.mean(), "n_bull_flag_changed": int((r["bull"] != r["bull2"]).sum()),
               "n_v_changed": int((np.abs(r["v"] - r["v2"]) > 1e-12).sum()),
               "SR_M1_ncand10": st(build(r, "M", "full")["r"])["SR"]})
d2 = pd.DataFrame(d2).set_index("run")
secs = {}
for nm in list(runs) + ["check_off", "check_s88"]:
    p = (RUNS / nm if nm in runs else P1 / nm) / "summary.txt"
    line = open(p, encoding="utf-8").readline()
    secs[nm] = float(line.split("oos_seconds=")[1])
d2["oos_seconds"] = pd.Series(secs)
d2.to_csv(P1 / "p1_0_D2_diag.csv")
print(d2.round(4).to_string()); print("seconds (ncand=2):", secs["check_off"], secs["check_s88"])
# 후보 2개였을 때 M1 SR (같은 실행 안의 v2 로)
for nm in ("A_s0", "B_s0"):
    r = runs[nm]
    rr = dict(r); rr["E"] = dict(r["E"]); rr["E"]["M"] = np.einsum("tij,ti->tj", r["Q"], r["v2"])
    print(nm, "M1 SR with 2 candidates (same run):", round(st(build(rr, "M", "full")["r"])["SR"], 4))

# ---------------- P1-1 ----------------
hdr("P1-1 view x axis table")
PROJ = [("full", None)] + [(p, k) for k in KS for p in ("D", "R")]
rows = []
for view in ("S", "M", "T"):
    for pj, k in PROJ:
        lab = "full" if pj == "full" else f"{pj}_k{k}"
        res = {nm: build(r, view, pj, k) for nm, r in runs.items()}
        to_a, to_b = turnovers(A0, res["A_s0"]["w"])
        for p in PERIODS:
            mk = pmask(p)
            s0 = st(res["A_s0"]["r"][mk])
            seeds = [st(res[f"A_s{s}"]["r"][mk]) for s in SEEDS]
            sb = st(res["B_s0"]["r"][mk])
            rows.append({"view": view, "proj": lab, "period": p, **{f"A0_{x}": s0[x] for x in ("SR", "t", "sd", "mean", "cum", "n")},
                         "TO_a": np.nanmean(to_a[mk]), "TO_b": np.nanmean(to_b[mk]),
                         "SR_seed_min": min(x["SR"] for x in seeds), "SR_seed_max": max(x["SR"] for x in seeds),
                         "sd_seed_min": min(x["sd"] for x in seeds), "sd_seed_max": max(x["sd"] for x in seeds),
                         "B0_SR": sb["SR"], "B0_sd": sb["sd"], "B0_mean": sb["mean"]})
T1 = pd.DataFrame(rows)
T1.to_csv(P1 / "p1_1_view_axis.csv", index=False)
for p in PERIODS:
    print(p); print(T1[T1.period == p].drop(columns="period").round(3).to_string(index=False))

# ---------------- P1-2 ----------------
hdr("P1-2 risk & return decomposition")
rs_rows = []
share_ts = {}
for view in ("M", "S", "T"):
    e, lam = A0["E"][view], A0["lam_e"]
    q = e ** 2 / lam
    tot = q.sum(1)
    for k in range(1, 11):
        sh = q[:, k:].sum(1) / tot
        if k == 5:
            share_ts[view] = sh
        row = {"view": view, "k": k, "Rshare_mean": sh.mean(), "Rshare_min": sh.min(), "Rshare_max": sh.max()}
        for s in SEEDS:
            if view != "S":
                er = runs[f"A_s{s}"]["E"][view]; qq = er ** 2 / lam
                row[f"Rshare_mean_s{s}"] = (qq[:, k:].sum(1) / qq.sum(1)).mean()
        eb = runs["B_s0"]["E"][view]; qb = eb ** 2 / runs["B_s0"]["lam_e"]
        row["Rshare_mean_B0"] = (qb[:, k:].sum(1) / qb.sum(1)).mean()
        rs_rows.append(row)
RS = pd.DataFrame(rs_rows)
RS.to_csv(P1 / "p1_2_rshare.csv", index=False)
print(RS.round(3).to_string(index=False))

dec_rows, cum = [], {}
for view in ("M", "S", "T"):
    for k in (5, 10):
        for nm in ("A_s0", "B_s0"):
            r = runs[nm]
            full = build(r, view, "full")
            D, Rr = build(r, view, "D", k), build(r, view, "R", k)
            sc = np.sqrt(full["var"])
            rD = (D["w_raw"] * r["y"]).sum(1) / sc
            rR = (Rr["w_raw"] * r["y"]).sum(1) / sc
            assert np.allclose(rD + rR, full["r"])
            if nm == "A_s0":
                cum[(view, k)] = (rD, rR, full["r"])
            for p in ("full", "pre2026"):
                mk = pmask(p)
                sd_, sr_ = st(rD[mk]), st(rR[mk])
                dec_rows.append({"run": nm, "view": view, "k": k, "period": p,
                                 "D_mean": sd_["mean"], "D_sd": sd_["sd"], "D_SR": sd_["SR"],
                                 "R_mean": sr_["mean"], "R_sd": sr_["sd"], "R_SR": sr_["SR"],
                                 "full_mean": full["r"][mk].mean(), "D_share_of_mean": sd_["mean"] / full["r"][mk].mean(),
                                 "R_share_of_mean": sr_["mean"] / full["r"][mk].mean()})
DEC = pd.DataFrame(dec_rows)
DEC.to_csv(P1 / "p1_2_return_decomp.csv", index=False)
print(DEC.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 3.2))
for view, col, lab in (("M", C1, "regime v"), ("S", C2, "static μ̄"), ("T", C3, "timing v − μ̄")):
    ax.plot(tn, share_ts[view], color=col, label=lab)
ax.set_ylim(0, 1.02); ax.set_ylabel("R share of ex-ante variance (k=5)"); ax.legend(loc="lower left", ncol=3)
ax.set_title("P1-2  B5/(A5+B5) by month (A, seed 0)", loc="left")
fig.tight_layout(); fig.savefig(P1 / "p1_2_rshare_k5.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True)
for i, (view, vlab) in enumerate((("M", "regime v"), ("S", "static μ̄"), ("T", "timing v − μ̄"))):
    for j, k in enumerate((5, 10)):
        rD, rR, rf = cum[(view, k)]
        ax = axes[i, j]
        ax.plot(tn, np.cumsum(rf), color="#666666", label="full (= D + R)")
        ax.plot(tn, np.cumsum(rD), color=C1, label=f"D contribution (k={k})")
        ax.plot(tn, np.cumsum(rR), color=C2, label=f"R contribution (k={k})")
        ax.axvline(pd.Timestamp("2026-01-01"), color="#999999", lw=0.8, ls="--")
        ax.set_title(f"{vlab}, k={k}", loc="left"); ax.set_ylabel("cumulative return (z units)")
        if i == 0 and j == 0:
            ax.legend(loc="upper left")
fig.suptitle("P1-2  cumulative D / R contributions of the normalized full portfolio (A, seed 0); dashed = 2026-01", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(P1 / "p1_2_cum_decomp.png", dpi=150); plt.close(fig)

# ---------------- P1-3 ----------------
hdr("P1-3 k curves")
kc = []
for nm, r in runs.items():
    for k in range(1, N + 1):
        D = build(r, "M", "D", k)
        R = build(r, "M", "R", k) if k < N else None
        SD = build(r, "S", "D", k)
        for p in ("full", "pre2026"):
            mk = pmask(p)
            row = {"run": nm, "k": k, "period": p, "SR_D": st(D["r"][mk])["SR"], "sd_D": st(D["r"][mk])["sd"],
                   "SR_SD": st(SD["r"][mk])["SR"], "sd_SD": st(SD["r"][mk])["sd"],
                   "SR_R": st(R["r"][mk])["SR"] if R else np.nan, "sd_R": st(R["r"][mk])["sd"] if R else np.nan}
            kc.append(row)
KC = pd.DataFrame(kc)
KC.to_csv(P1 / "p1_3_kcurve.csv", index=False)
for p in ("full", "pre2026"):
    sub = KC[KC.period == p]
    A = sub[sub.run.str.startswith("A")]
    band = A.groupby("k").agg(D_lo=("SR_D", "min"), D_hi=("SR_D", "max"), R_lo=("SR_R", "min"), R_hi=("SR_R", "max"))
    a0 = sub[sub.run == "A_s0"].set_index("k"); b0 = sub[sub.run == "B_s0"].set_index("k")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.fill_between(band.index, band.D_lo, band.D_hi, color=C1, alpha=0.18, lw=0)
    ax.fill_between(band.index, band.R_lo, band.R_hi, color=C2, alpha=0.18, lw=0)
    ax.plot(a0.index, a0.SR_D, color=C1, label="D_k regime (A)"); ax.plot(b0.index, b0.SR_D, color=C1, ls="--", label="D_k regime (B)")
    ax.plot(a0.index, a0.SR_R, color=C2, label="R_k regime (A)"); ax.plot(b0.index, b0.SR_R, color=C2, ls="--", label="R_k regime (B)")
    ax.plot(a0.index, a0.SR_SD, color=C3, label="D_k static μ̄")
    ax.axhline(0, color="#999999", lw=0.8); ax.set_xlabel("k"); ax.set_ylabel("annualized SR")
    ax.set_title("SR (band = seeds 0–4, A)", loc="left"); ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    ax.plot(a0.index, a0.sd_D, color=C1, label="D_k regime (A)"); ax.plot(a0.index, a0.sd_R, color=C2, label="R_k regime (A)")
    ax.plot(a0.index, a0.sd_SD, color=C3, label="D_k static μ̄")
    ax.axhline(1, color="#999999", lw=0.8, ls="--"); ax.set_xlabel("k"); ax.set_ylabel("realized monthly sd / target")
    ax.set_title("Realized sd vs ex-ante target 1", loc="left"); ax.legend(fontsize=7)
    fig.suptitle(f"P1-3  k curves, period = {'2019-07~2026-10' if p == 'full' else '2019-07~2025-12'}", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(P1 / f"p1_3_kcurve_{p}.png", dpi=150); plt.close(fig)
    sel = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 35, 40, 43, 44]
    tab = pd.DataFrame({"SR_D_A0": a0.SR_D, "D_seed_lo": band.D_lo, "D_seed_hi": band.D_hi, "SR_D_B0": b0.SR_D,
                        "SR_R_A0": a0.SR_R, "R_seed_lo": band.R_lo, "R_seed_hi": band.R_hi, "SR_R_B0": b0.SR_R,
                        "SR_SD": a0.SR_SD, "sd_D": a0.sd_D, "sd_R": a0.sd_R, "sd_SD": a0.sd_SD}).loc[sel]
    print(p); print(tab.round(3).to_string())
    tab.to_csv(P1 / f"p1_3_kcurve_table_{p}.csv")


# ---------------- P1-4 ----------------
hdr("P1-4 PC-rank forecast diagnostics")


def dk_reg(f, y, L):
    """풀링 OLS y = a + b f. f, y: (T, m). Driscoll–Kraay: 달별 점수 합에 Bartlett(L). L=0 은 달별 군집."""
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
    return beta[1], beta[1] / np.sqrt(Vb[1, 1]), beta[0]


def diag_block(f, y, b0):
    fr, yr = f.ravel(), y.ravel()
    return dict(var_ratio=fr.var() / yr.var(), corr=np.corrcoef(fr, yr)[0, 1],
                R2_bench0=1 - ((yr - fr) ** 2).sum() / (yr ** 2).sum(),
                R2_bench_static=(1 - ((yr - fr) ** 2).sum() / ((yr - b0.ravel()) ** 2).sum()) if b0 is not None else np.nan)


GROUPS = {"PC1-5": range(0, 5), "PC6-10": range(5, 10), "PC11-20": range(10, 20), "PC21-44": range(20, 44)}


def fy(r, view):
    if view == "M":
        return r["E"]["M"], r["Ypc"], r["E"]["S"]
    return r["E"]["T"], r["Ypc"] - r["E"]["S"], None      # 타이밍: 목표 y − Q′μ̄, 정적 기준은 0 과 같음


g_rows, rk_rows = [], []
for view in ("M", "T"):
    for nm, r in runs.items():
        f, y, b0 = fy(r, view)
        for gname, idx in GROUPS.items():
            idx = list(idx)
            dg = diag_block(f[:, idx], y[:, idx], None if b0 is None else b0[:, idx])
            b, t3, a_ = dk_reg(f[:, idx], y[:, idx], 3)
            _, tc, _ = dk_reg(f[:, idx], y[:, idx], 0)
            g_rows.append({"view": view, "run": nm, "group": gname, **dg, "MZ_b": b, "MZ_a": a_, "t_NW3": t3, "t_cluster_month": tc})
        if nm in ("A_s0", "B_s0") or nm.startswith("A"):
            for i in range(N):
                dg = diag_block(f[:, [i]], y[:, [i]], None if b0 is None else b0[:, [i]])
                b, t3, _ = dk_reg(f[:, [i]], y[:, [i]], 3)
                rk_rows.append({"view": view, "run": nm, "rank": i + 1, "rank_x": i + 1, **dg, "MZ_b": b, "t_NW3": t3,
                                "mean_log_lambda": np.log(r["lam_e"][:, i]).mean()})
G4 = pd.DataFrame(g_rows); RK = pd.DataFrame(rk_rows)
G4.to_csv(P1 / "p1_4_groups.csv", index=False); RK.to_csv(P1 / "p1_4_ranks.csv", index=False)
main = G4[G4.run == "A_s0"].set_index(["view", "group"])
sr = G4[G4.run.str.startswith("A")].groupby(["view", "group"]).agg(b_seed_lo=("MZ_b", "min"), b_seed_hi=("MZ_b", "max"),
                                                                     corr_seed_lo=("corr", "min"), corr_seed_hi=("corr", "max"))
bb = G4[G4.run == "B_s0"].set_index(["view", "group"])[["MZ_b", "corr", "t_NW3"]].add_prefix("B0_")
print(pd.concat([main.drop(columns="run"), sr, bb], axis=1).round(3).to_string())
pd.concat([main.drop(columns="run"), sr, bb], axis=1).to_csv(P1 / "p1_4_groups_main.csv")

for xvar, xl, fn in (("rank_x", "PC rank (by eigenvalue at each month)", "p1_4_by_rank.png"),
                     ("mean_log_lambda", "mean log λ of that rank", "p1_4_by_loglambda.png")):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, met, yl in ((axes[0], "MZ_b", "Mincer–Zarnowitz slope b"), (axes[1], "corr", "corr(f, y)")):
        for view, col, lab in (("M", C1, "regime v"), ("T", C3, "timing v − μ̄")):
            sub = RK[(RK.view == view) & RK.run.str.startswith("A")]
            bd = sub.groupby("rank").agg(lo=(met, "min"), hi=(met, "max"), x=(xvar, "mean"))
            a0 = sub[sub.run == "A_s0"].set_index("rank")
            ax.fill_between(bd.x, bd.lo, bd.hi, color=col, alpha=0.18, lw=0)
            ax.plot(a0[xvar], a0[met], color=col, marker="o", ms=3, lw=1.5, label=f"{lab} (A, seed 0; band = seeds 0–4)")
        ax.axhline(0, color="#999999", lw=0.8)
        if met == "MZ_b":
            ax.axhline(1, color="#999999", lw=0.8, ls="--")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=7)
    fig.suptitle("P1-4  per-PC forecast diagnostics, 2019-07~2026-10", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(P1 / fn, dpi=150); plt.close(fig)
print(RK[(RK.run == "A_s0")].pivot(index="rank", columns="view", values=["MZ_b", "corr", "var_ratio"]).round(3).iloc[[0, 1, 2, 3, 4, 5, 7, 9, 14, 19, 29, 39, 43]].to_string())

# ---------------- P1-5 ----------------
hdr("P1-5 k boundary stability")
Q, lam = A0["Q"], A0["lam_e"]
ratio = lam[:, 4] / lam[:, 5]
ovl = np.r_[np.nan, [np.linalg.norm(Q[i, :, :5].T @ Q[i - 1, :, :5]) ** 2 / 5 for i in range(1, T_)]]
swap = np.r_[False, [abs(Q[i, :, 4] @ Q[i - 1, :, 5]) > abs(Q[i, :, 4] @ Q[i - 1, :, 4]) for i in range(1, T_)]]
cos55 = np.r_[np.nan, [abs(Q[i, :, 4] @ Q[i - 1, :, 4]) for i in range(1, T_)]]
B5 = pd.DataFrame({"t": A0["t"], "lam5_over_lam6": ratio, "overlap_top5_vs_prev": ovl, "swap_5_6": swap, "abs_cos_q5_prev_q5": cos55})
B5.to_csv(P1 / "p1_5_boundary.csv", index=False)
summ5 = {"lam5/lam6 mean": ratio.mean(), "min": ratio.min(), "min_at": str(A0["t"][ratio.argmin()].date()), "max": ratio.max(),
         "months ratio<1.05": int((ratio < 1.05).sum()), "months ratio<1.10": int((ratio < 1.10).sum()),
         "overlap mean": np.nanmean(ovl), "overlap min": np.nanmin(ovl), "overlap min_at": str(A0["t"][np.nanargmin(ovl)].date()),
         "months overlap<0.95": int((ovl < 0.95).sum()), "months overlap<0.99": int((ovl < 0.99).sum()),
         "swap months": int(swap.sum()), "swap dates": ", ".join(str(x.date()) for x in A0["t"][swap]),
         "B_s0 lam identical": bool(np.allclose(runs["B_s0"]["lam_e"], lam))}
for kk, vv in summ5.items():
    print(f"{kk}: {vv}")
pd.Series(summ5).to_csv(P1 / "p1_5_summary.csv")
fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axes[0].plot(A0["t"], ratio, color=C1); axes[0].axhline(1, color="#999999", lw=0.8, ls="--")
axes[0].set_ylabel("λ5 / λ6"); axes[0].set_title("P1-5  eigenvalue gap at the k=5 boundary", loc="left")
axes[1].plot(A0["t"], ovl, color=C2); axes[1].set_ylabel("top-5 subspace overlap\nvs previous month")
for x in A0["t"][swap]:
    axes[1].axvline(x, color="#999999", lw=0.8, ls=":")
axes[1].set_title("dotted = months where axes 5 and 6 swap order vs previous month", loc="left")
fig.tight_layout(); fig.savefig(P1 / "p1_5_boundary.png", dpi=150); plt.close(fig)
print("\ndone")
