r"""[P7 B3] BB-dm 치우침 진단 요약 — 탐색적 (한국 판정을 본 뒤에 하는 분석). 판정과 미국 확증 규칙에 쓰지 않는다(A4).

입력
  results/p7/b1/{b1_summary.csv, b1_theory.csv}   (p7b_bbdm_diag.py b1)
  results/p7/b2/stats_<설정>.csv                    (p7b_bbdm_diag.py b2: BB-dm L=21, L=252, 위약 각 20회)
  results/p6/dist/stats_{NV,BB,BBdm}_c0_sc1.csv     (기준 분포 Sc1, 각 100회, BB-dm 은 L=63)
  results/p6/sens/stats_BBdm_c0_sc1.csv              (민감도: 정적 SR 1.0, BB-dm Sc1 100회)
  results/p6/korea/korea_stats_long.csv              (한국 값, 사양 main)
출력
  results/p7/b3/{b1_table.csv, b2_joint.csv, b2_joint_wide.csv}
  reports/p7_fig/bbdm_bias.png      (h별 상관: 생성기·L·위약, 이론 근사)
  reports/p7_fig/bbdm_b2_joint.png  (결합 통계 네 개의 중앙값과 5~95%, 한국 값)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import p6_judge as J  # noqa: E402

B1 = WORK / "results/p7/b1"
B2 = WORK / "results/p7/b2"
OUT = WORK / "results/p7/b3"
FIG = WORK / "reports/p7_fig"
HS = (8, 21, 63)
JOINT = J.JOINT
PER = J.PER
NAME = {"bT_diff": "b^T_D - b^T_R", "bT_R": "b^T_R (PC6~44)", "dR5": "ΔR 몫", "SR_T_D5": "T D_k5 SR (연)"}

# (설정, 표시 이름, 파일, 출처)
SETTINGS = [
    ("NV", "NV (SR3, η0 1)", WORK / "results/p6/dist/stats_NV_c0_sc1.csv", "p6 기준 분포"),
    ("BB", "BB (SR2, η0 1)", WORK / "results/p6/dist/stats_BB_c0_sc1.csv", "p6 기준 분포"),
    ("BBdm_L21", "BB-dm L=21", B2 / "stats_BBdm_L21.csv", "p7 B2"),
    ("BBdm_L63", "BB-dm L=63 (기준)", WORK / "results/p6/dist/stats_BBdm_c0_sc1.csv", "p6 기준 분포"),
    ("BBdm_L252", "BB-dm L=252", B2 / "stats_BBdm_L252.csv", "p7 B2"),
    ("placebo", "위약: N → BB-dm", B2 / "stats_placebo_N_to_BBdm.csv", "p7 B2"),
    ("BBdm_SR1", "BB-dm L=63, SR 1.0", WORK / "results/p6/sens/stats_BBdm_c0_sc1.csv", "p6 민감도"),
]


def load(f):
    return pd.read_csv(f, float_precision="round_trip")


def b2_tables(K):
    rows = []
    for key, lab, f, src in SETTINGS:
        d = load(f)
        for p in PER:
            k = J.kvec(K, "main", p)
            X = d[[f"{p}.joint.{j}" for j in JOINT]].to_numpy(float)
            dk, pct, n, q95 = J.mahal_pct(X, k)
            r20 = {}
            if n > 20:                                           # 20회 판과 견주기 위해 rep 0~19 만으로도
                dd = d[d.rep < 20]
                dk20, pct20, n20, _ = J.mahal_pct(dd[[f"{p}.joint.{j}" for j in JOINT]].to_numpy(float), k)
                r20 = dict(joint_pct_rep0_19=pct20, n_rep0_19=n20)
            for jj, j in enumerate(JOINT):
                x = d[f"{p}.joint.{j}"].dropna().to_numpy(float)
                rows.append(dict(setting=key, label=lab, source=src, period=p, stat=j, n=len(x),
                                 median=np.median(x), q05=np.quantile(x, 0.05), q95=np.quantile(x, 0.95),
                                 mean=x.mean(), korea=k[jj], pct_korea=float((x < k[jj]).mean()),
                                 joint_pct=pct, korea_d2=dk, **r20))
    T = pd.DataFrame(rows)
    T.insert(0, "note", "탐색적")
    W = T.pivot_table(index=["setting", "label", "period"], columns="stat", values="median", sort=False)
    W.columns = [f"median.{c}" for c in W.columns]
    jp = T.drop_duplicates(["setting", "period"]).set_index(["setting", "label", "period"])[
        ["n", "joint_pct"] + (["joint_pct_rep0_19"] if "joint_pct_rep0_19" in T else [])]
    W = jp.join(W).reset_index()
    W.insert(0, "note", "탐색적")
    return T, W


def b1_table():
    S = load(B1 / "b1_summary.csv")
    th = load(B1 / "b1_theory.csv")
    rows = []
    for _, r in S.iterrows():
        rows.append(dict(note="탐색적", kind="모의·실제", setting=r.setting, label=r.label, n_paths=r.n_paths,
                         **{f"h{h}": r[f"h{h}.mean"] for h in HS}, **{f"h{h}.se": r[f"h{h}.se"] for h in HS},
                         **{f"h{h}.months": r[f"h{h}.months"] for h in HS}))
    for _, r in th.iterrows():
        rows.append(dict(note="탐색적", kind="이론(블록 구조 기대값)", setting=f"theory_L{int(r.L)}",
                         label=f"이론 근사 L={int(r.L)}", **{f"h{h}": r[f"blocks_h{h}"] for h in HS},
                         pair=r.pair))
    return pd.DataFrame(rows), S, th


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False})
    return plt


def fig_corr(S, th):
    plt = setup_plt()
    S = S.set_index("setting")
    th = th.set_index("L")
    xs = np.arange(len(HS))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    def line(a, key, color, lw=2, ls="-", lab=None, marker="o", z=3, dy=0.0):
        r = S.loc[key]
        y = np.array([r[f"h{h}.mean"] for h in HS])
        e = 1.96 * np.array([r[f"h{h}.se"] for h in HS])
        a.fill_between(xs, y - e, y + e, color=color, alpha=0.12, linewidth=0, zorder=z - 1)
        a.plot(xs, y, ls, color=color, linewidth=lw, marker=marker, markersize=8, markeredgecolor="white",
               markeredgewidth=2, zorder=z)
        if lab:
            a.text(xs[-1] + 0.08, y[-1] + dy, lab, color="#191919", va="center", fontsize=8.5)

    def theory(a, L, color, lab=None, dy=0.0):
        y = np.array([th.loc[L, f"blocks_h{h}"] for h in HS])
        a.plot(xs, y, "--", color=color, linewidth=1.5, zorder=2)
        if lab:
            a.text(xs[-1] + 0.08, y[-1] + dy, lab, color="#666666", va="center", fontsize=8)

    # (a) 같은 L=63 에서 원천과 평균 제거 여부 — 끝점이 몰려 있어 범례로 이름을 단다
    from matplotlib.lines import Line2D
    a = ax[0]
    for key in ("BB", "N", "control_N_to_BB"):
        line(a, key, "#b3b3b3", lw=1.2, marker="o", z=2)
    line(a, "NV", "#257de0")
    line(a, "BBdm_L63", "#f47230")
    line(a, "placebo_N_to_BBdm", "#00b894")
    line(a, "korea", "#191919")
    theory(a, 63, "#666666")
    mk = dict(marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    h = [Line2D([], [], color="#191919", lw=2, **mk), Line2D([], [], color="#257de0", lw=2, **mk),
         Line2D([], [], color="#b3b3b3", lw=1.2, **mk), Line2D([], [], color="#f47230", lw=2, **mk),
         Line2D([], [], color="#00b894", lw=2, **mk), Line2D([], [], color="#666666", lw=1.5, ls="--")]
    a.legend(h, ["한국 실제 자료(재표집 원천)", "NV", "BB · N · 대조(N → BB 재표집), 평균 제거 없음",
                 "BB-dm L=63 (기준, 한국 원천)", "위약: N 경로 → BB-dm 재표집", "이론 근사 L=63 (블록 구조 기대값)"],
             loc="lower left", fontsize=8, frameon=False)
    a.set_title("(a) 블록 평균 제거의 효과 — L=63", fontsize=10, color="#191919", loc="left")
    a.set_ylabel("지난 h일 누적과 다음 21일 누적의 상관\n(팩터 44개·경로 20개 평균, 띠 = ±1.96 표준오차)")

    # (b) BB-dm 블록 길이
    a = ax[1]
    ramp = {21: "#84b9f3", 63: "#338ced", 126: "#1b64be", 252: "#0e3d7e"}
    keys = {21: "BBdm_L21", 63: "BBdm_L63", 126: "BBdm_L126", 252: "BBdm_L252"}
    dys = {21: 0.0, 63: 0.0, 126: 0.0, 252: 0.0}
    for L in (21, 63, 126, 252):
        theory(a, L, ramp[L])
        line(a, keys[L], ramp[L], lab=f"L={L}" + (" (기준)" if L == 63 else ""), dy=dys[L])
    a.legend([Line2D([], [], color="#338ced", lw=2, **mk), Line2D([], [], color="#338ced", lw=1.5, ls="--")],
             ["BB-dm 모의(한국 원천)", "같은 색 L의 이론 근사"], loc="upper right", fontsize=8, frameon=False)
    a.set_title("(b) BB-dm 평균 블록 길이 L", fontsize=10, color="#191919", loc="left")

    for a in ax:
        a.axhline(0, color="#666666", linewidth=0.8, zorder=1)
        a.set_xticks(xs, [f"h = {h}" for h in HS])
        a.set_xlim(-0.2, len(HS) - 1 + 0.85)
        a.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        a.set_axisbelow(True)
    fig.suptitle("탐색적 진단: BB-dm 재표집이 만드는 반전(음의 시차 상관). 월말마다 지난 h일과 다음 21거래일의 누적 수익률 상관, "
                 "Sc1(국면 없음) 경로", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIG.mkdir(parents=True, exist_ok=True)
    f = FIG / "bbdm_bias.png"
    fig.savefig(f, dpi=160)
    plt.close(fig)
    return f


def fig_joint(T):
    plt = setup_plt()
    COL = {"NV": "#257de0", "BB": "#8c8c8c", "BBdm_L21": "#f47230", "BBdm_L63": "#f47230", "BBdm_L252": "#f47230",
           "placebo": "#00b894", "BBdm_SR1": "#f47230"}
    order = [s[0] for s in SETTINGS]
    labs = {s[0]: s[1] for s in SETTINGS}
    d = T[T.period == "full"]
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.9), sharey=True)
    ys = np.arange(len(order))[::-1]
    for j, k in enumerate(JOINT):
        a = ax[j]
        dk = d[d.stat == k].set_index("setting")
        for y, s in zip(ys, order):
            r = dk.loc[s]
            a.hlines(y, r.q05, r.q95, color=COL[s], linewidth=2.5)
            a.plot(r["median"], y, "o", color=COL[s], markersize=8, markeredgecolor="white", markeredgewidth=2)
        kv = float(dk.korea.iloc[0])
        a.axvline(kv, color="#191919", linewidth=2)
        a.text(kv, ys[0] + 0.7, f" 한국 {kv:.2f}", fontsize=8, color="#191919", va="bottom")
        a.set_title(NAME[k], fontsize=10, color="#191919", pad=16)
        a.grid(axis="x", color="#e5e5e5", linewidth=0.6)
        a.set_axisbelow(True)
        a.set_ylim(-0.6, len(order) - 0.1)
    n = d.drop_duplicates("setting").set_index("setting").n
    jp = d.drop_duplicates("setting").set_index("setting").joint_pct
    ax[0].set_yticks(ys, [f"{labs[s]}  (n {n[s]}, 결합 {jp[s]:.2f})" for s in order])
    fig.suptitle("탐색적 진단: 결합 통계 네 개의 Sc1 분포(점 = 중앙값, 선 = 5~95%)와 한국 값(검은 선), 기간 full. "
                 "괄호의 결합 = 한국 d² 결합 백분위", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    f = FIG / "bbdm_b2_joint.png"
    fig.savefig(f, dpi=160)
    plt.close(fig)
    return f


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    K = J.korea_values()
    t1, S, th = b1_table()
    t1.to_csv(OUT / "b1_table.csv", index=False)
    T, W = b2_tables(K)
    T.to_csv(OUT / "b2_joint.csv", index=False)
    W.to_csv(OUT / "b2_joint_wide.csv", index=False)
    print("=== B1 (탐색적) ===")
    print(t1[["setting", "h8", "h21", "h63", "h8.se", "h21.se", "h63.se"]].round(3).to_string(index=False))
    print("=== B2 (탐색적) 중앙값 [5%, 95%] ===")
    for (p, s), g in T.groupby(["period", "setting"], sort=False):
        cells = "  ".join(f"{j}: {r['median']:+.3f} [{r['q05']:+.3f}, {r['q95']:+.3f}] pk{r['pct_korea']:.2f}"
                          for j, r in zip(g.stat, g.to_dict("records")))
        r0 = g.iloc[0]
        extra = f" | rep0-19 {r0.joint_pct_rep0_19:.2f}" if "joint_pct_rep0_19" in g and pd.notna(r0.get("joint_pct_rep0_19")) else ""
        print(f"{p:8s} {s:10s} n{r0.n:3d} 결합 {r0.joint_pct:.2f}{extra} | {cells}")
    print("한국:", {p: dict(zip(JOINT, np.round(J.kvec(K, 'main', p), 4))) for p in PER})
    print(fig_corr(S, th))
    print(fig_joint(T))


if __name__ == "__main__":
    main()
