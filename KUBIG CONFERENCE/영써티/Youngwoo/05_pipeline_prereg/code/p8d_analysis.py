r"""[P8d] 미국 판정 뒤 정리: 동점 근접 점검 세부(A3), 6.3 기술통계 표, 한국–미국 비교표, 그림. 판정 자체는 p8_us_run.py judge 가 낸다.

입력: results/p8/{us, dist, judge, calib}, 한국 results/p6/{korea, dist, judge, calib}. 출력: results/p8d/analysis/*.csv, reports/p8_fig/*.png
- 결합 d²(leave-one-out)는 p6e_analysis.loo_d2(= p6_judge.mahal_pct 와 같은 식)로 회차별로 다시 계산하고, 백분위가 judge 결과와 같은지 대조한다.
- 동점 근접: p6_merge.tie_proximity (허용 오차 회차, |회차 − 미국 값| < 1e-6; 결합 d² 는 허용 오차 회차가 든 칸이면 칸 전체).
- 표는 markdown 으로도 출력한다(보고서에 옮겨 적을 때 숫자를 손으로 옮기지 않기 위해).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import p6_judge as J6  # noqa: E402
from p6e_analysis import loo_d2, qtab  # noqa: E402
from p6_merge import tie_proximity  # noqa: E402
from verify_grade import row_tier  # noqa: E402

P8 = WORK / "results/p8"
P6 = WORK / "results/p6"
OUT = WORK / "results/p8d/analysis"
FIG = WORK / "reports/p8_fig"
JOINT = J6.JOINT
SCN_LAB = ["Sc1"] + [f"Sc2({t},{d})" for d in (105, 252) for t in ("0.5", "1", "2", "4")]
NAME = {"bT_diff": "b^T_D − b^T_R", "bT_R": "b^T_R", "dR5": "ΔR 몫", "SR_T_D5": "T D_k5 SR"}
GL = {"NV": "NV", "BBdm": "BB-dm", "BB": "BB", "N": "N"}


def us_values():
    L = pd.read_csv(P8 / "us/us_stats_long.csv", float_precision="round_trip")
    L = L[L.stat != "source"]
    return L.pivot(index="stat", columns="run", values="value").apply(pd.to_numeric, errors="coerce")


def load_dist():
    return pd.concat([pd.read_csv(f, float_precision="round_trip") for f in sorted((P8 / "dist").glob("stats_*.csv"))], ignore_index=True)


def f3(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace("-", "−")


def tie_cells(B, K):
    jp = pd.read_csv(P8 / "judge/joint_percentiles.csv")
    rows, mism = [], []
    cols = [f"us.joint.{k}" for k in JOINT]
    kv = J6.kvec(K, "main", "us")
    for (g, s), d in B.groupby(["gen", "cell"]):
        ok, dk, di = loo_d2(d[cols].values, kv)
        sims = d[ok].copy()
        sims["d2_loo"] = di
        pct = float((di < dk).mean())
        ref = jp[(jp.gen == g) & (jp.cell == s)]
        if len(ref) and float(ref.joint_pct.iloc[0]) != pct:
            mism.append((g, int(s), pct, float(ref.joint_pct.iloc[0])))
        target = {c: float(v) for c, v in zip(cols, kv)}
        target["d2_loo"] = dk
        t = tie_proximity(sims, target)
        tiers = sims.apply(lambda r: row_tier(r.to_dict()), axis=1)
        tol = (tiers == "tol").to_numpy()
        gaps = {c: (float(np.abs(sims[c].to_numpy(float) - v)[tol].min()) if tol.any() else np.nan,
                    float(np.abs(sims[c].to_numpy(float) - v).min())) for c, v in target.items()}
        role = ("판정(Q-B)" if s == 0 and g in ("NV", "BBdm") else "판정(Q-C)" if g in ("NV", "BBdm") else "보조(BB·N Sc1)")
        rows.append(dict(role=role, gen=g, cell=int(s), n=len(sims), n_tol=int(tol.sum()), n_ref=int((tiers == "ref").sum()),
                         machines=";".join(f"{m}:{c}" for m, c in sims.machine.value_counts().items()),
                         joint_pct=pct, us_d2=dk, ties=t["n"],
                         min_gap_single_tol=min(v[0] for c, v in gaps.items() if c != "d2_loo") if tol.any() else np.nan,
                         min_gap_d2_tol=gaps["d2_loo"][0], min_gap_d2_all=gaps["d2_loo"][1]))
    return pd.DataFrame(rows), mism


def figures(B, K, QA, B6, K6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.spines.top": False, "axes.spines.right": False})
    COL = {"NV": "#257de0", "BBdm": "#f47230"}
    FNAME = {"bT_diff": "b^T_D - b^T_R", "bT_R": "b^T_R (PC6~N)", "dR5": "ΔR 몫", "SR_T_D5": "T D_k5 SR (연)"}
    FIG.mkdir(parents=True, exist_ok=True)

    def panel(a, x, kv, color, who):
        lo, hi = min(x.min(), kv), max(x.max(), kv)
        pad = (hi - lo) * 0.05
        a.hist(x, bins=np.linspace(lo - pad, hi + pad, 26), color=color, edgecolor="white", linewidth=0.8)
        a.axvline(kv, color="#191919", linewidth=2)
        pct = float((x < kv).mean())
        right = kv < (lo + hi) / 2                                    # 값 선 반대쪽 위 구석에 글자
        a.set_ylim(0, a.get_ylim()[1] * 1.25)
        a.text(0.98 if right else 0.02, 0.97, f"{who} {kv:.3f}\n백분위 {pct:.2f}", transform=a.transAxes, va="top",
               ha="right" if right else "left", fontsize=8, color="#191919", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        a.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        a.set_axisbelow(True)

    # (a) 미국 Sc1 결합 통계 네 개의 기준 분포와 미국 값
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.4))
    for i, g in enumerate(("NV", "BBdm")):
        d = B[(B.cell == 0) & (B.gen == g)]
        for j, k in enumerate(JOINT):
            panel(ax[i, j], d[f"us.joint.{k}"].dropna().to_numpy(float), float(K.loc[f"us.joint.{k}", "main"]), COL[g], "미국")
            if i == 0:
                ax[i, j].set_title(FNAME[k], fontsize=10, color="#191919")
            if j == 0:
                ax[i, j].set_ylabel(f"{GL[g]} Sc1 회차 수")
    fig.suptitle(f"그림 (a) 미국 Sc1(국면 없음) 기준 분포 {len(B[(B.cell == 0) & (B.gen == 'NV')])}회와 미국 값 — 결합 통계 네 개, "
                 f"평가 {int(K.loc['us.months', 'main'])}개월. 막대 = 회차 분포(NV 파랑, BB-dm 주황), 검은 선 = 미국 값",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fa = FIG / "fig_a_us_sc1_joint_hist.png"
    fig.savefig(fa, dpi=150)
    plt.close(fig)

    # (b) 미국 Sc2 8칸 실시간–참 κ
    fig, a = plt.subplots(figsize=(9, 4.2))
    lab = [SCN_LAB[s].replace("Sc2", "") for s in range(1, 9)]
    for off, g in ((-0.12, "NV"), (0.12, "BBdm")):
        q = QA[QA.gen == g].sort_values("cell")
        xs = q.cell.to_numpy() + off
        a.vlines(xs, q["kappa.rt_true.q05"], q["kappa.rt_true.q95"], color=COL[g], linewidth=2)
        a.plot(xs, q["kappa.rt_true.mean"], "o", color=COL[g], markersize=8, markeredgecolor="white", markeredgewidth=2,
               label=f"{GL[g]}: 평균(점), 5~95%(선)")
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
    a.set_title(f"그림 (b) 미국 Q-A 식별력: Sc2 8칸의 실시간–참 κ (칸마다 {int(QA.n.iloc[0])}회)", loc="left", fontsize=10, color="#191919")
    fig.tight_layout()
    fb = FIG / "fig_b_us_sc2_kappa.png"
    fig.savefig(fb, dpi=150)
    plt.close(fig)

    # (c) 한국(full)과 미국의 NV Sc1 결합 통계 네 개: 각자의 기준 분포에서의 위치
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.4))
    d6 = B6[(B6.cell == 0) & (B6.gen == "NV")]
    d8 = B[(B.cell == 0) & (B.gen == "NV")]
    for j, k in enumerate(JOINT):
        panel(ax[0, j], d6[f"full.joint.{k}"].dropna().to_numpy(float), float(K6.loc[f"full.joint.{k}", "main"]), "#8fb9ee", "한국")
        panel(ax[1, j], d8[f"us.joint.{k}"].dropna().to_numpy(float), float(K.loc[f"us.joint.{k}", "main"]), COL["NV"], "미국")
        ax[0, j].set_title(FNAME[k], fontsize=10, color="#191919")
    ax[0, 0].set_ylabel(f"한국 NV Sc1 회차 수 ({len(d6)}회)")
    ax[1, 0].set_ylabel(f"미국 NV Sc1 회차 수 ({len(d8)}회)")
    fig.suptitle("그림 (c) 한국(위, full 88개월)과 미국(아래)의 NV Sc1 결합 통계 네 개 — 각자의 기준 분포(자기 자료로 만든 NV)에서의 위치. "
                 "가로축은 칸마다 다르다", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fc = FIG / "fig_c_korea_us_nv_sc1.png"
    fig.savefig(fc, dpi=150)
    plt.close(fig)
    return fa, fb, fc


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    OUT.mkdir(parents=True, exist_ok=True)
    K = us_values()
    B = load_dist()
    QA = pd.read_csv(P8 / "judge/QA_kappa.csv")
    JP = pd.read_csv(P8 / "judge/joint_percentiles.csv")
    sel = json.load(open(P8 / "calib/selection.json", encoding="utf-8"))
    K6, B6 = J6.korea_values(), J6.load_kind("dist")
    JP6 = pd.read_csv(P6 / "judge/joint_percentiles.csv")
    QA6 = pd.read_csv(P6 / "judge/QA_kappa.csv")

    # ---- 동점 근접 세부
    T, mism = tie_cells(B, K)
    T.to_csv(OUT / "tie_proximity.csv", index=False)
    print("=== 동점 근접 점검 (칸별) ===")
    print(T.round(6).to_string(index=False))
    print("백분위 대조(judge 와 다른 곳):", mism)
    print("동점 근접 합계:", int(T.ties.sum()), "| 허용 오차 회차가 든 칸:", int((T.n_tol > 0).sum()), "/", len(T))
    tt = T[T.n_tol > 0]
    print(f"가장 작은 간격: 허용 오차 회차 단일 통계 {tt.min_gap_single_tol.min():.3g}, 허용 오차 칸 d² {tt.min_gap_d2_tol.min():.3g}, "
          f"전체 d² {T.min_gap_d2_all.min():.3g}")

    # ---- 기술통계 (6.3, p6e 와 같은 구성, 기간 us 하나)
    tabs = {}
    tabs["joint_q"] = qtab(B, K, [f"us.joint.{k}" for k in JOINT])
    mst = [f"us.{s}" for s in ("H1.diff", "H1.b_R", "H1.b_D", "SR.M.D_k5", "decM.D.w", "decM.D.b_axismean", "decM.D.b_rankfe",
                               "decM.R.w", "decM.R.b_axismean", "decM.R.b_rankfe")]
    tabs["M_dec"] = qtab(B, K, mst, cells=((0, "NV"), (0, "BBdm")))
    tabs["eta"] = qtab(B, K, [f"us.eta.{s}" for s in ("S", "M", "T", "y", "T-S", "M-S", "M-y")], cells=((0, "NV"), (0, "BBdm")))
    tabs["risk_sr"] = qtab(B, K, [f"us.{s}" for s in ("Rshare5.S", "Rshare5.M", "Rshare5.T", "SR.S.full", "SR.M.full", "SR.T.full")],
                           cells=((0, "NV"), (0, "BBdm")))
    tabs["kappa_sc1"] = qtab(B, K, ["kappa.rt_is", "agree.rt_is", "bull_share.rt", "bull_share.is"], cells=((0, "NV"), (0, "BBdm")))
    tabs["rankfe"] = qtab(B, K, [f"us.H1.{b}{sx}" for sx in ("_rankfe_prevalign", "_rankfe_eigh", "_rankfe_sjy") for b in ("diff", "b_R")],
                          cells=((0, "NV"), (0, "BBdm")))
    tabs["sjy"] = qtab(B, K, [f"us.sjy.{s}" for s in ("bR.b", "bR.lo95", "bR.hi95", "panel.gamma", "panel.t_gamma", "panel.eta",
                                                       "panel.t_eta", "share.PC1-5", "share.PC6-15", "share.PC16-30", "share.PC31-50")],
                       cells=((0, "NV"), (0, "BBdm")))
    tabs["dk"] = qtab(B, K, [f"us.{s}" for s in ("H1T.diff.t0", "H1T.diff.t3", "H1T.diff.t6", "H1.diff.t6", "eta.T-S.t6", "eta.M-S.t6")],
                      cells=((0, "NV"), (0, "BBdm")))
    for k, v in tabs.items():
        v.to_csv(OUT / f"desc_{k}.csv", index=False)
        print(f"=== {k} ===")
        print(v.round(4).to_string(index=False))

    # 미국 성과표·k 곡선 (점추정치에만 있는 값)
    perf = []
    for x in ("S", "M", "T"):
        for proj in ("full", "D_k5", "R_k5", "D_k10", "R_k10"):
            r = dict(signal=x, proj=proj)
            for m in ("SR", "sd", "TO", "breakeven_bp"):
                key = f"us.perf.{m}.{x}.{proj}"
                r[m] = float(K.loc[key, "main"]) if key in K.index else np.nan
            perf.append(r)
    P = pd.DataFrame(perf)
    P.to_csv(OUT / "us_perf.csv", index=False)
    KC = pd.DataFrame([dict(signal=x, **{f"D_k{k}": float(K.loc[f"us.perf.SR.{x}.D_k{k}", "main"]) for k in (1, 3, 5, 10, 20, 30)},
                            **{f"R_k{k}": float(K.loc[f"us.perf.SR.{x}.R_k{k}", "main"]) for k in (1, 3, 5, 10, 20, 30)}) for x in ("S", "M", "T")])
    KC.to_csv(OUT / "us_kcurve.csv", index=False)
    print("=== 미국 성과표 ==="); print(P.round(3).to_string(index=False))
    print("=== k 곡선 ==="); print(KC.round(3).to_string(index=False))
    print("=== 보정 선택점 ===")
    for g in ("NV", "BBdm", "BB", "N"):
        s = sel[g]
        print(f"  {g}: SR {s['sr']:g}, η0 {s['eta0']:g}, 거리 {s['distance']:.3f}, 2위와 차 {s['gap_to_second']:.3f}, 가장자리 {s['edge']}")

    # ---- markdown 표
    print("\n=== MD: Q-A ===")
    rows = []
    for s in range(1, 9):
        r = [SCN_LAB[s]]
        for g in ("NV", "BBdm"):
            q = QA[(QA.gen == g) & (QA.cell == s)].iloc[0]
            for k in ("kappa.rt_true", "kappa.is_true"):
                r.append(f"{f3(q[k + '.mean'])} [{f3(q[k + '.q05'])}, {f3(q[k + '.q95'])}]")
        rows.append(r)
    print(md(pd.DataFrame(rows, columns=["칸", "NV 실시간–참 κ 평균 [5%, 95%]", "NV 사후–참 κ 평균 [5%, 95%]",
                                         "BB-dm 실시간–참 κ 평균 [5%, 95%]", "BB-dm 사후–참 κ 평균 [5%, 95%]"])))
    print("\n=== MD: 단일 백분위 (모든 칸) ===")
    rows = []
    for s in range(0, 9):
        for g in (("NV", "BBdm", "BB", "N") if s == 0 else ("NV", "BBdm")):
            q = JP[(JP.gen == g) & (JP.cell == s)]
            if not len(q):
                continue
            q = q.iloc[0]
            rows.append([SCN_LAB[s], GL[g] + ("(보조)" if g in ("BB", "N") else ""), f3(q.joint_pct, 2)] + [f3(q[f"pct.{k}"], 2) for k in JOINT])
    print(md(pd.DataFrame(rows, columns=["칸", "생성기", "결합 백분위"] + [NAME[k] for k in JOINT])))
    print("\n=== MD: 결합 통계 네 개 (미국 값 / 5%, 50%, 95% (백분위)) ===")
    jq = tabs["joint_q"]
    rows = []
    for k in JOINT:
        st = f"us.joint.{k}"
        r = [NAME[k], f3(float(K.loc[st, "main"]))]
        for g in ("NV", "BBdm"):
            q = jq[(jq.stat == st) & (jq.gen == g)].iloc[0]
            r.append(f"{f3(q.q05)}, {f3(q.q50)}, {f3(q.q95)} ({f3(q.pct, 2)})")
        for g in ("BB", "N"):
            q = jq[(jq.stat == st) & (jq.gen == g)].iloc[0]
            r.append(f"{f3(q.q50)} ({f3(q.pct, 2)})")
        rows.append(r)
    print(md(pd.DataFrame(rows, columns=["통계", "미국", "NV 5%, 50%, 95% (백분위)", "BB-dm 5%, 50%, 95% (백분위)", "BB 50% (백분위)", "N 50% (백분위)"])))

    def us_nv_bb(tab, labels):
        rows = []
        for st, lab in labels:
            q = tab[tab.stat == st]
            if not len(q):
                continue
            r = [lab, f3(float(q.korea.iloc[0]))]
            for g in ("NV", "BBdm"):
                x = q[q.gen == g].iloc[0]
                r.append(f"{f3(x.q50)} ({f3(x.pct, 2)})")
            rows.append(r)
        return md(pd.DataFrame(rows, columns=["통계", "미국", "NV 중앙값 (백분위)", "BB-dm 중앙값 (백분위)"]))
    print("\n=== MD: M 기준 통계와 분해 ===")
    print(us_nv_bb(tabs["M_dec"], [("us.H1.diff", "b^M_D − b^M_R"), ("us.H1.b_R", "b^M_R"), ("us.SR.M.D_k5", "M D_k5 SR"),
                                   ("us.decM.D.w", "D 축 평균 비중 w"), ("us.decM.D.b_axismean", "D b_축평균"), ("us.decM.D.b_rankfe", "D b_순위별"),
                                   ("us.decM.R.w", "R 축 평균 비중 w"), ("us.decM.R.b_axismean", "R b_축평균"), ("us.decM.R.b_rankfe", "R b_순위별")]))
    print("\n=== MD: 순위별 절편 세 규약 ===")
    print(us_nv_bb(tabs["rankfe"], [(f"us.H1.{b}_rankfe_{c}", f"{cl} {bl}") for c, cl in (("prevalign", "전달 정렬"), ("eigh", "eigh 그대로"), ("sjy", "SJY 규칙"))
                                    for b, bl in (("diff", "b^M_D − b^M_R"), ("b_R", "b^M_R"))]))
    print("\n=== MD: η ===")
    print(us_nv_bb(tabs["eta"], [(f"us.eta.{s}", f"η_{s}" if "-" not in s else s) for s in ("S", "M", "T", "y", "T-S", "M-S", "M-y")]))
    print("\n=== MD: 위험 분해와 SR ===")
    print(us_nv_bb(tabs["risk_sr"], [("us.Rshare5.S", "R 위험 몫 S (PC6~50)"), ("us.Rshare5.M", "R 위험 몫 M"), ("us.Rshare5.T", "R 위험 몫 T"),
                                     ("us.SR.S.full", "S 전체 SR"), ("us.SR.M.full", "M 전체 SR"), ("us.SR.T.full", "T 전체 SR")]))
    print("\n=== MD: κ Sc1 ===")
    kq = tabs["kappa_sc1"]
    rows = []
    for st, lab in (("kappa.rt_is", "실시간–사후 κ"), ("agree.rt_is", "실시간–사후 일치율"), ("bull_share.rt", "강세 비중(실시간)"), ("bull_share.is", "강세 비중(사후)")):
        q = kq[kq.stat == st]
        r = [lab, f3(float(q.korea.iloc[0]))]
        for g in ("NV", "BBdm"):
            x = q[q.gen == g].iloc[0]
            r.append(f"{f3(x.q05)}, {f3(x.q50)}, {f3(x.q95)} ({f3(x.pct, 2)})")
        rows.append(r)
    print(md(pd.DataFrame(rows, columns=["통계", "미국", "NV 5%, 50%, 95% (백분위)", "BB-dm 5%, 50%, 95% (백분위)"])))
    print("\n=== MD: 성과표 ===")
    rows = []
    for x in ("S", "M", "T"):
        r = [x]
        for proj in ("full", "D_k5", "R_k5"):
            q = P[(P.signal == x) & (P.proj == proj)].iloc[0]
            r.append(f"{f3(q.SR)} / {f3(q.TO, 2)} / {f3(q.breakeven_bp, 1)}")
        rows.append(r)
    print(md(pd.DataFrame(rows, columns=["신호", "전체 SR / TO / 손익분기", "D_k5 SR / TO / 손익분기", "R_k5 SR / TO / 손익분기"])))
    print("\n=== MD: SJY ===")
    sq = tabs["sjy"]
    print({st: float(K.loc[st, "main"]) for st in sq.stat.unique()})
    print(sq[sq.stat.isin(["us.sjy.panel.gamma", "us.sjy.panel.eta"])][["stat", "gen", "pct"]].to_string(index=False))
    print("DK t:", {st: round(float(K.loc[st, "main"]), 3) for st in tabs["dk"].stat.unique()})

    # ---- 한국–미국 비교표
    def jp(df, g, per):
        return float(df[(df.gen == g) & (df.cell == 0) & (df.period == per)].joint_pct.iloc[0])

    def spct(df, g, per, k):
        return float(df[(df.gen == g) & (df.cell == 0) & (df.period == per)][f"pct.{k}"].iloc[0])
    qa6 = QA6.loc[QA6["kappa.rt_true.mean"].idxmax()]
    qa8 = QA.loc[QA["kappa.rt_true.mean"].idxmax()]
    qc8 = pd.read_csv(P8 / "judge/QC_table.csv")
    qc6 = pd.read_csv(P6 / "judge/QC_table.csv")
    rows = [
        ["표본: 팩터 수, 평가 개월", f"44, full {int(K6.loc['full.months', 'main'])} / pre {int(K6.loc['pre2026.months', 'main'])}",
         f"50, {int(K.loc['us.months', 'main'])}"],
        ["기준 분포 회차(칸당)", "100", "69"],
        ["Q-A 최대 실시간–참 κ 평균", f"{f3(qa6['kappa.rt_true.mean'])} ({GL[qa6.gen]} {SCN_LAB[int(qa6.cell)]})",
         f"{f3(qa8['kappa.rt_true.mean'])} ({GL[qa8.gen]} {SCN_LAB[int(qa8.cell)]})"],
        ["Q-B 결합 백분위 NV", f"full {f3(jp(JP6, 'NV', 'full'), 2)} / pre {f3(jp(JP6, 'NV', 'pre2026'), 2)}", f3(jp(JP, 'NV', 'us'), 2)],
        ["Q-B 결합 백분위 BB-dm", f"full {f3(jp(JP6, 'BBdm', 'full'), 2)} / pre {f3(jp(JP6, 'BBdm', 'pre2026'), 2)}", f3(jp(JP, 'BBdm', 'us'), 2)],
        ["Q-B 판정", "기각하지 못함", "기각"],
        ["Q-C 배제 칸", f"{int(qc6.excluded.sum())}칸" + (" (없음)" if not qc6.excluded.any() else ""),
         f"{int(qc8.excluded.sum())}칸" + (" (8칸 모두)" if qc8.excluded.all() else "")],
    ]
    for k in JOINT:
        rows.append([f"{NAME[k]} 값 (NV Sc1 단일 백분위)",
                     f"{f3(float(K6.loc[f'full.joint.{k}', 'main']))} ({f3(spct(JP6, 'NV', 'full', k), 2)})",
                     f"{f3(float(K.loc[f'us.joint.{k}', 'main']))} ({f3(spct(JP, 'NV', 'us', k), 2)})"])
    for x in ("S", "M", "T"):
        rows.append([f"R 위험 몫 {x} (PC6~N)", f3(float(K6.loc[f"full.Rshare5.{x}", "main"])), f3(float(K.loc[f"us.Rshare5.{x}", "main"]))])
    rows.append(["T D_k5 SR (연)", f3(float(K6.loc["full.joint.SR_T_D5", "main"])), f3(float(K.loc["us.joint.SR_T_D5", "main"]))])
    rows.append(["보정 선택점 (NV, BB-dm)", "SR 3, η₀ 1 / SR 3, η₀ 1 (가장자리)", f"SR {sel['NV']['sr']:g}, η₀ {sel['NV']['eta0']:g} / SR {sel['BBdm']['sr']:g}, η₀ {sel['BBdm']['eta0']:g} (가장자리)"])
    C = pd.DataFrame(rows, columns=["항목", "한국 (재확인, full 기준)", "미국 (확증)"])
    C.to_csv(OUT / "korea_us_compare.csv", index=False)
    print("\n=== MD: 한국–미국 비교 ===")
    print(md(C))

    fa, fb, fc = figures(B, K, QA, B6, K6)
    print("그림:", fa, fb, fc)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
