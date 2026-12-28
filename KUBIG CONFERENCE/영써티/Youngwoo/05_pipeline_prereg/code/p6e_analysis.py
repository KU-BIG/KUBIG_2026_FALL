r"""[P6e] 판정 뒤 정리: 동점 근접 점검(A3), 6.3 기술통계 표, Sc3, 그림. 판정 자체는 code/p6_judge.py (6단계에 만든 판) 가 낸다.

입력: results/p6/{korea, dist, sens, judge}. 출력: results/p6e/analysis/*.csv, reports/p6_fig/*.png
- 결합 d²(leave-one-out)는 p6_judge.mahal_pct 와 같은 식으로 회차별로 다시 계산하고, 백분위가 p6_judge 결과와 같은지 대조한다.
- 동점 근접: p6_merge.tie_proximity (허용 오차 회차, |회차 − 한국| < 1e-6; 결합 d² 는 허용 오차 회차가 든 칸이면 칸 전체).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import p6_judge as J  # noqa: E402
from p6_merge import tie_proximity  # noqa: E402
from verify_grade import row_tier  # noqa: E402

OUT = WORK / "results/p6e/analysis"
FIG = WORK / "reports/p6_fig"
PER = J.PER
JOINT = J.JOINT
QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def loo_d2(X, k):
    """p6_judge.mahal_pct 와 같은 식. 유한한 행 마스크, 한국 d², 회차별 leave-one-out d² 를 돌려준다."""
    ok = np.isfinite(X).all(1)
    Y = X[ok]
    n = len(Y)
    m, S = Y.mean(0), np.cov(Y, rowvar=False)
    dk = float((k - m) @ np.linalg.solve(S, k - m))
    di = np.empty(n)
    for i in range(n):
        Yo = np.delete(Y, i, 0)
        mo, So = Yo.mean(0), np.cov(Yo, rowvar=False)
        di[i] = float((Y[i] - mo) @ np.linalg.solve(So, Y[i] - mo))
    return ok, dk, di


def tie_cells(B, S, K):
    """판정·민감도에서 한국 값과 회차 값을 비교하는 모든 곳의 동점 근접 점검."""
    jp = pd.read_csv(WORK / "results/p6/judge/joint_percentiles.csv")
    se = pd.read_csv(WORK / "results/p6/judge/sensitivity.csv")
    jobs = []
    for (g, s), d in B.groupby(["gen", "cell"]):
        role = ("판정(Q-B)" if s == 0 and g in ("NV", "BBdm") else "판정(Q-C)" if 1 <= s <= 8 and g in ("NV", "BBdm")
                else "보조(BB·N Sc1)" if s == 0 else "기술통계(Sc3)")
        jobs.append((role, "dist", g, int(s), "main", d, jp[(jp.gen == g) & (jp.cell == s)]))
    for c in sorted(S.cell.unique()):
        for g in ("NV", "BBdm"):
            d = S[(S.cell == c) & (S.gen == g)]
            if not len(d):
                continue
            if c == 0:
                run, lab = "main", "민감도(정적 SR 1.0)"
            else:
                lam, hl = J.SENS_LH[c]
                run = "main" if (lam, hl) == (10.0, 63) else f"lam{lam:g}_hl{hl}"
                lab = f"민감도(λ {lam:g}, 반감기 {hl})"
            jobs.append((lab, "sens", g, int(c), run, d, se[(se.gen == g) & (se.cell == c) & (se.korea_run == run)]))
    for run in ("nc10", "A_base5", "B_base5_flip18", "w_base", "w_ex2", "w_capshare", "firstfiled"):
        for g in ("NV", "BBdm"):
            d = B[(B.cell == 0) & (B.gen == g)]
            jobs.append((f"참고(한국 사양 {run})", "dist", g, 0, run, d, se[(se.gen == g) & (se.korea_run == run)]))
    rows, hits_all, mism = [], [], []
    for role, kind, g, c, run, d, ref in jobs:
        for p in PER:
            cols = [f"{p}.joint.{k}" for k in JOINT]
            ok, dk, di = loo_d2(d[cols].values, J.kvec(K, run, p))
            sims = d[ok].copy()
            sims["d2_loo"] = di
            pct = float((di < dk).mean())
            rr = ref[ref.period == p]
            if len(rr) and abs(float(rr.joint_pct.iloc[0]) - pct) > 0:
                mism.append((role, g, c, run, p, pct, float(rr.joint_pct.iloc[0])))
            korea = {f"{p}.joint.{k}": float(K.loc[f"{p}.joint.{k}", run]) for k in JOINT}
            korea["d2_loo"] = dk
            t = tie_proximity(sims, korea)
            tiers = sims.apply(lambda r: row_tier(r.to_dict()), axis=1)
            tol = tiers == "tol"
            gaps = {}
            for col, kv in korea.items():
                v = np.abs(sims[col].to_numpy(float) - kv)
                gaps[col] = (float(v[tol.to_numpy()].min()) if tol.any() else np.nan, float(v.min()))
            rows.append(dict(role=role, kind=kind, gen=g, cell=c, korea_run=run, period=p, n=len(sims), n_tol=int(tol.sum()),
                             n_ref=int((tiers == "ref").sum()), joint_pct=pct, korea_d2=dk, ties=t["n"],
                             min_gap_single_tol=min(v[0] for k, v in gaps.items() if k != "d2_loo") if tol.any() else np.nan,
                             min_gap_d2_tol=gaps["d2_loo"][0], min_gap_d2_all=gaps["d2_loo"][1], message=t["message"]))
            for h in t["hits"]:
                hits_all.append(dict(role=role, korea_run=run, period=p, **h))
    return pd.DataFrame(rows), pd.DataFrame(hits_all), mism


def qtab(B, K, stats, cells=((0, "NV"), (0, "BBdm"), (0, "BB"), (0, "N")), run="main"):
    rows = []
    for st in stats:
        for c, g in cells:
            d = B[(B.cell == c) & (B.gen == g)]
            if st not in d:
                continue
            x = d[st].dropna().to_numpy(float)
            kv = float(K.loc[st, run]) if st in K.index else np.nan
            r = dict(stat=st, gen=g, cell=c, korea=kv, n=len(x), pct=float((x < kv).mean()) if len(x) else np.nan)
            for q in QS:
                r[f"q{int(q * 100):02d}"] = float(np.quantile(x, q)) if len(x) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def figures(B, K, QA):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.spines.top": False, "axes.spines.right": False})
    COL = {"NV": "#257de0", "BBdm": "#f47230"}
    LAB = {"NV": "NV", "BBdm": "BB-dm"}
    NAME = {"bT_diff": "b^T_D - b^T_R", "bT_R": "b^T_R (PC6~44)", "dR5": "ΔR 몫", "SR_T_D5": "T D_k5 SR (연)"}
    FIG.mkdir(parents=True, exist_ok=True)
    # (a) Sc1 결합 통계 네 개의 기준 분포와 한국 값, full
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.4), sharex="col")
    for i, g in enumerate(("NV", "BBdm")):
        d = B[(B.cell == 0) & (B.gen == g)]
        for j, k in enumerate(JOINT):
            a = ax[i, j]
            x = d[f"full.joint.{k}"].dropna().to_numpy(float)
            kv = float(K.loc[f"full.joint.{k}", "main"])
            lo, hi = min(x.min(), kv), max(x.max(), kv)
            pad = (hi - lo) * 0.05
            bins = np.linspace(lo - pad, hi + pad, 26)
            a.hist(x, bins=bins, color=COL[g], edgecolor="white", linewidth=0.8)
            a.axvline(kv, color="#191919", linewidth=2)
            pct = float((x < kv).mean())
            right = kv < (lo + hi) / 2                                  # 한국 선 반대쪽 위 구석에 글자
            a.set_ylim(0, a.get_ylim()[1] * 1.25)
            a.text(0.98 if right else 0.02, 0.97, f"한국 {kv:.3f}\n백분위 {pct:.2f}", transform=a.transAxes, va="top",
                   ha="right" if right else "left", fontsize=8, color="#191919",
                   bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
            if i == 0:
                a.set_title(NAME[k], fontsize=10, color="#191919")
            if j == 0:
                a.set_ylabel(f"{LAB[g]} Sc1 회차 수")
            a.grid(axis="y", color="#e5e5e5", linewidth=0.6)
            a.set_axisbelow(True)
    fig.suptitle("그림 (a) Sc1(국면 없음) 기준 분포 100회와 한국 값 — 결합 통계 네 개, 기간 full(88개월). "
                 "막대 = 회차 분포(NV 파랑, BB-dm 주황), 검은 선 = 한국 값", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fa = FIG / "fig_a_sc1_joint_hist.png"
    fig.savefig(fa, dpi=150)
    plt.close(fig)
    # (b) Sc2 8칸 실시간–참 κ 평균과 5~95%
    fig, a = plt.subplots(figsize=(9, 4.2))
    lab = [J.SCN_LAB[s].replace("Sc2", "") for s in range(1, 9)]
    for off, g in ((-0.12, "NV"), (0.12, "BBdm")):
        q = QA[QA.gen == g].sort_values("cell")
        xs = q.cell.to_numpy() + off
        a.vlines(xs, q["kappa.rt_true.q05"], q["kappa.rt_true.q95"], color=COL[g], linewidth=2)
        a.plot(xs, q["kappa.rt_true.mean"], "o", color=COL[g], markersize=8, markeredgecolor="white", markeredgewidth=2,
               label=f"{LAB[g]}: 평균(점), 5~95%(선)")
    a.axhline(0.5, color="#666666", linewidth=1, linestyle=(0, (4, 3)))
    a.text(4.5, 0.505, "0.5 (Q-A 서술 기준)", va="bottom", ha="center", fontsize=8, color="#666666")
    a.axhline(0, color="#bdbdbd", linewidth=0.8)
    a.set_xticks(range(1, 9))
    a.set_xticklabels(lab)
    a.set_xlabel("Sc2(타이밍 연 최대 SR, 평균 지속 거래일)")
    a.set_ylabel("실시간–참 κ")
    a.set_ylim(-0.1, 0.62)
    a.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    a.set_axisbelow(True)
    a.legend(frameon=False, loc="upper left", fontsize=8.5)
    a.set_title("그림 (b) Q-A 식별력: Sc2 8칸의 실시간–참 κ (칸마다 100회)", loc="left", fontsize=10, color="#191919")
    fig.tight_layout()
    fb = FIG / "fig_b_sc2_kappa.png"
    fig.savefig(fb, dpi=150)
    plt.close(fig)
    return fa, fb


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    OUT.mkdir(parents=True, exist_ok=True)
    K = J.korea_values()
    B, S = J.load_kind("dist"), J.load_kind("sens")
    QA = pd.read_csv(WORK / "results/p6/judge/QA_kappa.csv")

    T, H, mism = tie_cells(B, S, K)
    T.to_csv(OUT / "tie_proximity.csv", index=False)
    H.to_csv(OUT / "tie_hits.csv", index=False)
    print("=== 동점 근접 점검 ===")
    print(T.drop(columns=["message"]).round(4).to_string(index=False))
    print("백분위 대조(p6_judge 와 다른 곳):", mism)
    print("동점 근접 합계:", int(T.ties.sum()), "| 허용 오차 회차가 든 비교:", int((T.n_tol > 0).sum()), "/", len(T))

    # 기술통계
    tabs = {}
    tabs["joint_q"] = qtab(B, K, [f"{p}.joint.{k}" for p in PER for k in JOINT])
    mstats = [f"{p}.{s}" for p in PER for s in ("H1.diff", "H1.b_R", "H1.b_D", "SR.M.D_k5",
                                                  "decM.D.w", "decM.D.b_axismean", "decM.D.b_rankfe",
                                                  "decM.R.w", "decM.R.b_axismean", "decM.R.b_rankfe",
                                                  "decT.D.w", "decT.D.b_axismean", "decT.D.b_rankfe",
                                                  "decT.R.w", "decT.R.b_axismean", "decT.R.b_rankfe")]
    tabs["M_dec"] = qtab(B, K, mstats, cells=((0, "NV"), (0, "BBdm")))
    estats = [f"{p}.eta.{s}" for p in PER for s in ("S", "M", "T", "y", "T-S", "M-S", "M-y")]
    tabs["eta"] = qtab(B, K, estats, cells=((0, "NV"), (0, "BBdm")))
    rstats = [f"{p}.{s}" for p in PER for s in ("Rshare5.S", "Rshare5.M", "Rshare5.T", "SR.S.full", "SR.S.D_k5", "SR.S.R_k5",
                                                  "SR.M.full", "SR.M.R_k5", "SR.T.full", "SR.T.D_k5", "SR.T.R_k5")]
    tabs["risk_sr"] = qtab(B, K, rstats, cells=((0, "NV"), (0, "BBdm")))
    tabs["kappa_sc1"] = qtab(B, K, ["kappa.rt_is", "agree.rt_is", "bull_share.rt", "bull_share.is"], cells=((0, "NV"), (0, "BBdm")))
    rk = [f"{p}.H1.{b}{sx}" for p in PER for sx in ("_rankfe_prevalign", "_rankfe_eigh", "_rankfe_sjy") for b in ("diff", "b_R")]
    tabs["rankfe"] = qtab(B, K, rk, cells=((0, "NV"), (0, "BBdm")))
    sj = [f"{p}.sjy.{s}" for p in PER for s in ("bR.b", "bR.lo95", "bR.hi95", "panel.gamma", "panel.t_gamma", "panel.eta", "panel.t_eta",
                                                 "share.PC1-5", "share.PC6-15", "share.PC16-30", "share.PC31-44")]
    tabs["sjy"] = qtab(B, K, sj, cells=((0, "NV"), (0, "BBdm")))
    dk = [f"{p}.{s}" for p in PER for s in ("H1T.diff.t0", "H1T.diff.t3", "H1T.diff.t6", "H1.diff.t6", "eta.T-S.t6", "eta.M-S.t6")]
    tabs["dk"] = qtab(B, K, dk, cells=((0, "NV"), (0, "BBdm")))
    sc3 = [f"{p}.joint.{k}" for p in PER for k in JOINT] + ["kappa.rt_true", "kappa.is_true", "kappa.rt_is"]
    tabs["sc3"] = qtab(B, K, sc3, cells=((9, "NV"), (9, "BBdm")))
    for k, v in tabs.items():
        v.to_csv(OUT / f"desc_{k}.csv", index=False)
        print(f"=== {k} ===")
        print(v.round(4).to_string(index=False))
    # 한국만 있는 값: 성과표, 2026 집중도, 순위 구간
    perf = []
    for p in ("full", "pre2026", "y2026"):
        for x in ("S", "M", "T"):
            for proj in ("full", "D_k5", "R_k5", "D_k10", "R_k10"):
                r = dict(period=p, signal=x, proj=proj)
                for m in ("SR", "sd", "TO", "breakeven_bp"):
                    key = f"{p}.perf.{m}.{x}.{proj}"
                    r[m] = float(K.loc[key, "main"]) if key in K.index else np.nan
                perf.append(r)
    P = pd.DataFrame(perf)
    P.to_csv(OUT / "korea_perf.csv", index=False)
    kc = []
    for p in ("full", "pre2026", "y2026"):
        for x in ("S", "M", "T"):
            kc.append(dict(period=p, signal=x, **{f"k{k}": float(K.loc[f"{p}.perf.SR.{x}.D_k{k}", "main"]) for k in (1, 3, 5, 10, 20, 30)},
                           **{f"Rk{k}": float(K.loc[f"{p}.perf.SR.{x}.R_k{k}", "main"]) for k in (1, 3, 5, 10, 20, 30)}))
    KC = pd.DataFrame(kc)
    KC.to_csv(OUT / "korea_kcurve.csv", index=False)
    y26 = pd.DataFrame([dict(stat=s, full=float(K.loc[f"full.{s}", "main"]), pre2026=float(K.loc[f"pre2026.{s}", "main"]),
                             y2026=float(K.loc[f"y2026.{s}", "main"])) for s in
                        [f"joint.{k}" for k in JOINT] + ["Rshare5.S", "Rshare5.M", "Rshare5.T", "SR.S.full", "SR.M.full", "SR.T.full"]
                        + ["months"]])
    y26.to_csv(OUT / "korea_y2026.csv", index=False)
    print("=== 한국 성과표 ==="); print(P.round(3).to_string(index=False))
    print("=== k 곡선 ==="); print(KC.round(3).to_string(index=False))
    print("=== 2026 ==="); print(y26.round(4).to_string(index=False))

    fa, fb = figures(B, K, QA)
    print("그림:", fa, fb)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
