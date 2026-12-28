"""[P0] D·E 절 집계: 재현 비교, 기간, 실현 변동성, 가법성, R², 일치율 보정, 시드 민감도.

사용: python work/code/p0_analysis.py   (run_mvp.py, run_mvp_p0.py, regimes.py 실행 뒤)
출력: work/results/p0_analysis/*.csv 와 화면 출력
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "work" / "results"
SJY = ROOT / "SJY" / "국면탐색_분석" / "results"
OUT = W / "p0_analysis"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
STRATS = ["M0_static", "M1_full", "V_valuation", "D_k1", "R_k1", "D_k3", "R_k3", "D_k5", "R_k5", "D_k10", "R_k10"]


def sr(r):
    r = r.dropna()
    return r.mean() / r.std() * np.sqrt(12)


def hdr(s):
    print("\n" + "=" * 8 + " " + s + " " + "=" * 8)


# ---------- D. 재현 비교 ----------
hdr("D. reproduction vs SJY")
rep = []
for tag in ("mvp_lam10", "mvp_lam10_vs"):
    a = pd.read_csv(SJY / tag / "strategy_returns.csv", index_col=0, parse_dates=True)
    b = pd.read_csv(W / tag / "strategy_returns.csv", index_col=0, parse_dates=True)
    p = W / ("p0_" + tag) / "strategy_returns.csv"
    c = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else None
    assert (a.index == b.index).all()
    for s in STRATS:
        rep.append({"run": tag, "strategy": s, "SR_SJY": sr(a[s]), "SR_work": sr(b[s]),
                    "max|r_SJY-r_work|": float(np.abs(a[s] - b[s]).max()),
                    "corr": a[s].corr(b[s]),
                    "TO_SJY": a[f"to_{s}"].iloc[1:].mean(), "TO_work": b[f"to_{s}"].iloc[1:].mean(),
                    "max|r_work-r_p0|": float(np.abs(b[s] - c[s]).max()) if c is not None else np.nan})
rep = pd.DataFrame(rep)
rep.to_csv(OUT / "D_repro_strategies.csv", index=False)
print(rep.round(4).to_string())
pcr = []
for tag in ("mvp_lam10", "mvp_lam10_vs"):
    a = pd.read_csv(SJY / tag / "pc_r2.csv", index_col=0)
    b = pd.read_csv(W / tag / "pc_r2.csv", index_col=0)
    for col in ("eig_share", "R2_IS", "R2_OOS"):
        pcr.append({"run": tag, "col": col, "max_abs_diff": float((a[col] - b[col]).abs().max()),
                    "mean_SJY_PC1-5": a[col].iloc[:5].mean(), "mean_work_PC1-5": b[col].iloc[:5].mean(),
                    "mean_SJY_PC6-44": a[col].iloc[5:].mean(), "mean_work_PC6-44": b[col].iloc[5:].mean()})
pcr = pd.DataFrame(pcr)
pcr.to_csv(OUT / "D_repro_pc_r2.csv", index=False)
print(pcr.round(4).to_string())
for tag in ("mvp_lam10", "mvp_lam10_vs"):   # 표본 내 SR 비교
    for nm, path, enc in (("SJY", SJY / tag / "summary.txt", "utf-8"), ("work", W / tag / "summary.txt", None)):
        try:
            txt = open(path, encoding=enc or "cp949").read()
        except UnicodeDecodeError:
            txt = open(path, encoding="utf-8").read()
        line = [ln for ln in txt.splitlines() if ln.startswith("M1_full")][0]
        print(tag, nm, "M1 line:", line)

# ---------- E-1. 기간 ----------
hdr("E-1. periods")
d = np.load(W / "p0_mvp_lam10_vs" / "oos_dump.npz", allow_pickle=True)
t_reb, t_next = pd.to_datetime(d["t"]), pd.to_datetime(d["t_next"])
print("rebalances:", len(t_reb), t_reb[0].date(), "->", t_reb[-1].date(), "| scored months:", t_next[0].strftime("%Y-%m"), "->", t_next[-1].strftime("%Y-%m"))
rt = pd.read_csv(W / "regimes_lam10_vs" / "regimes_realtime.csv", index_col=0, parse_dates=True) if (W / "regimes_lam10_vs").exists() else None
if rt is not None:
    print("regimes.py realtime months:", len(rt), rt.index[0].date(), "->", rt.index[-1].date())
    print("in regimes.py but not run_mvp rebal:", sorted(set(rt.index.date) - set(t_reb.date)))
print("first training window length (months) at first rebalance:", (t_reb[0].year - 2016) * 12 + t_reb[0].month - 7 + 1)

# ---------- E-4. 실현 변동성 ----------
hdr("E-4. realized vol (target: ex-ante monthly sd = 1 in z units)")
vol = []
for tag in ("mvp_lam10", "mvp_lam10_vs"):
    b = pd.read_csv(W / tag / "strategy_returns.csv", index_col=0, parse_dates=True)
    for s in STRATS:
        r = b[s]
        vol.append({"run": tag, "strategy": s, "monthly_sd": r.std(), "ann_vol": r.std() * np.sqrt(12),
                    "ratio_to_target": r.std() / 1.0, "ann_mean": r.mean() * 12,
                    "monthly_sd_ex2026": r[r.index < "2026-01-01"].std(), "monthly_sd_2026": r[r.index >= "2026-01-01"].std()})
    isr = W / ("p0_" + tag) / "is_strategy_returns.csv"
    if isr.exists():
        ib = pd.read_csv(isr, index_col=0, parse_dates=True)
        for s in ib.columns:
            vol.append({"run": tag + "_IS", "strategy": s, "monthly_sd": ib[s].std(), "ann_vol": ib[s].std() * np.sqrt(12),
                        "ratio_to_target": ib[s].std(), "ann_mean": ib[s].mean() * 12})
vol = pd.DataFrame(vol)
vol.to_csv(OUT / "E4_realized_vol.csv", index=False)
print(vol.round(3).to_string())

# ---------- E-5. 가법성 ----------
hdr("E-5. additivity  w_full = w_D + w_R (before normalization), w_D' Sigma w_R")
add = []
for tag in ("p0_mvp_lam10_vs", "p0_mvp_lam10"):
    p = W / tag / "oos_dump.npz"
    if not p.exists():
        continue
    dd = np.load(p, allow_pickle=True)
    names = list(dd["names"])
    Wr, Q, L = dd["W_raw"], dd["Q"], dd["lam_e"]
    tt = pd.to_datetime(dd["t"])
    for i in range(len(tt)):
        Sig = Q[i] @ np.diag(L[i]) @ Q[i].T
        wf = Wr[i, names.index("M1_full")]
        for k in (1, 3, 5, 10):
            wD, wR = Wr[i, names.index(f"D_k{k}")], Wr[i, names.index(f"R_k{k}")]
            cross = wD @ Sig @ wR
            add.append({"run": tag, "t": tt[i].date(), "k": k,
                        "max|w_full-(w_D+w_R)|": float(np.abs(wf - wD - wR).max()), "max|w_full|": float(np.abs(wf).max()),
                        "wD'Sig wR": cross, "corr_D_R": cross / np.sqrt((wD @ Sig @ wD) * (wR @ Sig @ wR)),
                        "var_D_share": (wD @ Sig @ wD) / (wf @ Sig @ wf), "var_R_share": (wR @ Sig @ wR) / (wf @ Sig @ wf)})
add = pd.DataFrame(add)
add.to_csv(OUT / "E5_additivity_all.csv", index=False)
pick = add[add.t.astype(str).isin(["2019-07-31", "2022-12-31", "2026-09-30"])]
print(pick.to_string())
print("over all t:", add.groupby(["run", "k"])[["max|w_full-(w_D+w_R)|", "wD'Sig wR", "corr_D_R"]].agg(lambda x: np.abs(x).max()).to_string())

# ---------- E-6. R² ----------
hdr("E-6. per-PC R^2")


def r2(y, f, b):
    return 1 - ((y - f) ** 2).sum() / ((y - b) ** 2).sum()


r2tab = {}
for tag in ("p0_mvp_lam10_vs", "p0_mvp_lam10"):
    p = W / tag / "is_dump.npz"
    if not p.exists():
        continue
    I = np.load(p, allow_pickle=True)
    G = pd.read_csv(W / tag / "r2rows.csv", index_col=0, parse_dates=True)
    pc_code = pd.read_csv(W / tag / "pc_r2.csv", index_col=0)
    N = I["Qf"].shape[0]
    S_all, means, Qf, pos, Ym, is_mask = I["S_all"], I["means"], I["Qf"], I["pos"], I["Ym"], I["is_mask"]
    days, months = pd.to_datetime(I["days"]), pd.to_datetime(I["months"])
    fIS = np.stack([means[np.arange(N), S_all[q]] for q in pos])[:-1] @ Qf
    yIS = Ym[1:len(pos)]
    # (a) 코드 그대로 재계산
    a_ = [r2(yIS[is_mask, j], fIS[is_mask, j], yIS[:, j].mean()) for j in range(N)]
    # (b) 같은 예측, 기준 = 같은 평가 기간 평균
    b_ = [r2(yIS[is_mask, j], fIS[is_mask, j], yIS[is_mask, j].mean()) for j in range(N)]
    # (c) 교과서식: 그 달 사후 국면 평균으로 그 달을 맞춤(동시점 적합값). 적합값_m = Σ_{d∈m} μ_{s_d} / √21  (μ = 일 평균)
    mu_d = means / np.sqrt(21)                                                   # N x 2, 일 평균 z
    daily_fit = mu_d[np.arange(N)[None, :], S_all]                               # T x N
    mfit = pd.DataFrame(daily_fit, index=days).groupby(days.to_period("M")).sum().values / np.sqrt(21)
    Fc = mfit @ Qf                                                               # 124 x N
    ev = months >= pd.Timestamp("2019-08-01")                                    # 같은 평가 기간 2019-08~2026-10
    c_ = [r2(Ym[ev, j], Fc[ev, j], Ym[ev, j].mean()) for j in range(N)]
    c_full = [r2(Ym[:, j], Fc[:, j], Ym[:, j].mean()) for j in range(N)]
    # (d) OOS 코드 그대로 재계산 (기준 = 정적 예측 Q'mu)
    d_ = [r2(G[f"y{j}"], G[f"f{j}"], G[f"b{j}"]) for j in range(N)]
    e_ = [r2(G[f"y{j}"], G[f"f{j}"], 0.0) for j in range(N)]
    # 진단: 예측 분산 / 실현 분산, 상관
    diag_is = [(np.var(fIS[is_mask, j]) / np.var(yIS[is_mask, j]), np.corrcoef(fIS[is_mask, j], yIS[is_mask, j])[0, 1],
                np.mean(fIS[is_mask, j]) - np.mean(yIS[is_mask, j])) for j in range(N)]
    tab = pd.DataFrame({"R2_IS_code": pc_code.R2_IS.values, "R2_IS_recalc": a_, "R2_IS_bench_evalmean": b_,
                        "R2_IS_textbook_contemp": c_, "R2_IS_textbook_contemp_fullsample": c_full,
                        "R2_OOS_code": pc_code.R2_OOS.values, "R2_OOS_recalc": d_, "R2_OOS_bench0": e_,
                        "IS_var_f_over_var_y": [x[0] for x in diag_is], "IS_corr_f_y": [x[1] for x in diag_is],
                        "IS_bias_f_minus_y": [x[2] for x in diag_is]},
                       index=[f"PC{j + 1}" for j in range(N)])
    tab.to_csv(OUT / f"E6_r2_{tag}.csv")
    r2tab[tag] = tab
    print(tag, "max|code-recalc| IS", np.abs(tab.R2_IS_code - tab.R2_IS_recalc).max(), "OOS", np.abs(tab.R2_OOS_code - tab.R2_OOS_recalc).max())
    grp = pd.concat({"PC1-5": tab.iloc[:5].mean(), "PC6-44": tab.iloc[5:].mean(), "PC1-44": tab.mean()}, axis=1).T
    print(grp.round(3).to_string())
    grp.to_csv(OUT / f"E6_r2_groups_{tag}.csv")

# ---------- E-7. 일치율 보정 ----------
hdr("E-7. realtime vs in-sample agreement, Cohen kappa, balanced accuracy")
for src_name, base in (("work", W / "regimes_lam10_vs"), ("SJY", SJY / "regimes_lam10_vs"), ("work_base", W / "regimes_lam10"), ("SJY_base", SJY / "regimes_lam10")):
    if not (base / "regimes_realtime.csv").exists():
        continue
    RT = pd.read_csv(base / "regimes_realtime.csv", index_col=0, parse_dates=True)
    S = pd.read_csv(base / "regimes_insample.csv", index_col=0, parse_dates=True)
    st = pd.read_csv(base / "regime_stats.csv", index_col=0)
    last_day = [S.index[S.index <= t].max() for t in RT.index]
    Sl = S.loc[last_day]
    rows = []
    for c in RT.columns:
        a, b = Sl[c].values.astype(int), RT[c].values.astype(int)      # 사후(기준), 실시간
        agree = (a == b).mean()
        two = len(np.unique(a)) == 2
        kap = cohen_kappa_score(a, b) if len(np.unique(np.r_[a, b])) == 2 else np.nan
        bacc = balanced_accuracy_score(a, b) if two else np.nan
        pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
        rows.append({"factor": c, "agree": agree, "agree_stats_csv": st.loc[c, "realtime_agree"], "kappa": kap, "balanced_acc": bacc,
                     "chance_agree_pe": pe, "insample_bull_share_at_monthends": a.mean(), "realtime_bull_share": b.mean()})
    K = pd.DataFrame(rows).set_index("factor")
    K.to_csv(OUT / f"E7_kappa_{src_name}.csv")
    print(src_name, "months", len(RT), "| mean agree %.3f  kappa %.3f  bal.acc %.3f  chance %.3f | kappa NaN %d  bal NaN %d | max|agree-stats| %.4f"
          % (K.agree.mean(), K.kappa.mean(), K.balanced_acc.mean(), K.chance_agree_pe.mean(), K.kappa.isna().sum(),
             K.balanced_acc.isna().sum(), (K.agree - K.agree_stats_csv).abs().max()))
    if src_name == "work":
        print(K.sort_values("kappa").round(3).to_string())

# ---------- E-3. 시드 ----------
hdr("E-3. seed sensitivity (volscale)")
seed_rows = []
for s in range(5):
    p = W / f"p0_mvp_lam10_vs_seed{s}" / "summary_table.csv"
    if p.exists():
        t = pd.read_csv(p, index_col=0)
        for strat in t.index:
            seed_rows.append({"seed": s, "strategy": strat, "SR": t.loc[strat, "ann_SR"], "IS_SR": t.loc[strat, "IS_ann_SR"],
                              "TO": t.loc[strat, "turnover_mo"]})
if seed_rows:
    SD = pd.DataFrame(seed_rows)
    SD.to_csv(OUT / "E3_seeds_long.csv", index=False)
    agg = SD.groupby("strategy").agg(SR_min=("SR", "min"), SR_max=("SR", "max"), IS_SR_min=("IS_SR", "min"), IS_SR_max=("IS_SR", "max"),
                                     n=("seed", "count")).reindex(STRATS)
    agg.to_csv(OUT / "E3_seeds_minmax.csv")
    print(agg.round(4).to_string())
    for s in range(5):     # 시드별 v 가 기준(시드 없음)과 같은지
        p = W / f"p0_mvp_lam10_vs_seed{s}" / "oos_dump.npz"
        if p.exists():
            v0 = np.load(W / "p0_mvp_lam10_vs" / "oos_dump.npz")["v"]
            v1 = np.load(p)["v"]
            print(f"seed {s}: cells (month x factor) with v different from default: {(np.abs(v0 - v1) > 1e-12).sum()} / {v0.size}")
print("\ndone")
