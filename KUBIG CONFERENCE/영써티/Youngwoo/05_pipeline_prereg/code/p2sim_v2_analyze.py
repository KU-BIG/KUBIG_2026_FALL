"""[P2sim v2] 정리: Part 1 (η 위약 크기), Part 2 (보정 격자와 선택), Part 3 (시나리오 요약, MZ 위약), Part 4 (한국 분위, 그림).

사용: python work/code/p2sim_v2_analyze.py --stage 12      # Part 1, 2 (선택 결과를 part2/selection.json 에 씀)
      python work/code/p2sim_v2_analyze.py --stage 34      # Part 3, 4
출력: work/results/p2sim_v2/*.csv, *.png, part2/selection.json
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.diagnostics import period_masks  # noqa: E402
from pipeline.estimators import acf, mz_interaction  # noqa: E402
from pipeline.portfolio import pc_coords  # noqa: E402
from pipeline.simulate import V2_DIR  # noqa: E402

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 500)
Z1, Z2 = 1.6448536269514722, 1.959963984540054
PERS = ("full", "pre2026")
SCNS = ["sc1", "sc2w", "sc2s", "sc3"]
SCN_LAB = {"sc1": "Sc1 none", "sc2w": "Sc2 weak", "sc2s": "Sc2 strong", "sc3": "Sc3 per-factor"}
KOREA_TARGET = {"full": {"eta.S": 0.734, "eta.y": 0.877, "Rshare5.S": 0.949}, "pre2026": {"eta.S": 0.697, "eta.y": 0.859, "Rshare5.S": 0.960}}
plt.rcParams.update({"axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 8.5, "lines.linewidth": 1.5,
                     "legend.frameon": False})


def part1():
    S = pd.read_csv(V2_DIR / "part1/stats.csv")
    rows = []
    for g in ("N", "BB"):
        d = S[S.gen == g]
        for p in PERS:
            est = d[f"{p}.etaP"]
            for L in (0, 3, 6, 12, 24):
                t = d[f"{p}.etaP.t{L}"]
                rows.append({"gen": g, "period": p, "lag": L, "n": len(t), "est_mean": est.mean(), "est_sd": est.std(ddof=1),
                             "est_q05": est.quantile(.05), "est_q95": est.quantile(.95), "t_sd": t.std(ddof=1),
                             "reject_lower": float((t < -Z1).mean()), "reject_upper": float((t > Z1).mean()),
                             "reject_two_sided": float((t.abs() > Z2).mean())})
    P1 = pd.DataFrame(rows); P1.to_csv(V2_DIR / "part1_placebo_size.csv", index=False)
    sl = np.load(V2_DIR / "part1/slopediff.npz")
    ac = []
    for g in ("N", "BB"):
        keys = [k for k in sl.files if k.startswith(g + "_")]
        A = np.array([[acf(sl[k], L) for L in range(1, 25)] for k in keys])
        ac.append({"gen": g, "n": len(keys), **{f"rho{L}": A[:, L - 1].mean() for L in range(1, 25)}})
    AC = pd.DataFrame(ac); AC.to_csv(V2_DIR / "part1_slopediff_acf.csv", index=False)
    print("=== Part 1 ==="); print(P1.round(3).to_string(index=False)); print(AC.round(2).to_string(index=False))
    return P1, AC


def part2():
    S = pd.read_csv(V2_DIR / "part2/stats.csv")
    rows = []
    for (g, sr, e0), d in S.groupby(["gen", "sr_static", "eta0"]):
        r = {"gen": g, "sr": sr, "eta0": e0, "n": len(d)}
        dist = 0.0
        for p in PERS:
            for k, K in KOREA_TARGET[p].items():
                m, s = d[f"{p}.{k}"].mean(), d[f"{p}.{k}"].std(ddof=1)
                r[f"{p}.{k}.mean"], r[f"{p}.{k}.sd"], r[f"{p}.{k}.z"] = m, s, (m - K) / s
                if p == "full":
                    dist += ((m - K) / s) ** 2
        r["distance_full"] = dist
        rows.append(r)
    G = pd.DataFrame(rows).sort_values(["gen", "distance_full", "sr"])
    G.to_csv(V2_DIR / "part2_grid.csv", index=False)
    sel = {}
    for g, d in G.groupby("gen"):
        best = d.sort_values(["distance_full", "sr"]).iloc[0]
        sel[g] = {"sr": float(best.sr), "eta0": int(best.eta0), "distance_full": float(best.distance_full)}
    (V2_DIR / "part2").mkdir(exist_ok=True)
    json.dump(sel, open(V2_DIR / "part2/selection.json", "w"), indent=1)
    print("=== Part 2 ==="); print(G.round(3).to_string(index=False)); print("selection:", sel)
    return G, sel


def load_p3():
    fr = []
    for g in ("N", "BB"):
        for s in SCNS:
            f = V2_DIR / "part3" / f"stats_{g}_{s}.csv"
            if f.exists():
                fr.append(pd.read_csv(f))
    return pd.concat(fr, ignore_index=True)


STATS4 = ["eta.T-S", "eta.M-S", "eta.M-y", "H1.diff", "H1.b_R", "Rshare5.M"]
STAT_LAB = {"eta.T-S": "η_T − η_S", "eta.M-S": "η_M − η_S", "eta.M-y": "η_M − η_y", "H1.diff": "b_D − b_R", "H1.b_R": "b_R (PC6–44)",
            "Rshare5.M": "R risk share (M, k=5)"}


def part3(P):
    keys = [c for c in P.columns if c.startswith(PERS) and not c.split(".")[-1].startswith("t")] + \
           [c for c in P.columns if c.startswith(("kappa.", "agree.", "bull_share."))]
    rows = []
    for (g, s), d in P.groupby(["gen", "scn"]):
        for k in keys:
            x = d[k].dropna()
            if len(x):
                rows.append({"gen": g, "scn": s, "stat": k, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1),
                             "q05": x.quantile(.05), "q50": x.quantile(.5), "q95": x.quantile(.95)})
    SUM = pd.DataFrame(rows); SUM.to_csv(V2_DIR / "part3_summary.csv", index=False)
    # DK t (보조 지표): 0 대비 단측 기각률
    rej = []
    for (g, s), d in P.groupby(["gen", "scn"]):
        for p in PERS:
            for L in (0, 3, 6):
                for lab, col, side in (("H1′ b_D − b_R > 0", f"{p}.H1.diff.t{L}", 1), ("H2′ η_T − η_S < 0", f"{p}.eta.T-S.t{L}", -1),
                                       ("H3′ η_M − η_y < 0", f"{p}.eta.M-y.t{L}", -1)):
                    t = d[col].dropna()
                    rej.append({"gen": g, "scn": s, "period": p, "lag": L, "test": lab, "reject_rate_vs0": float((side * t > Z1).mean())})
    REJ = pd.DataFrame(rej); REJ.to_csv(V2_DIR / "part3_dk_reject_vs0.csv", index=False)
    # MZ 위약 (Sc1)
    mz = []
    for g in ("N", "BB"):
        reps = sorted(P[(P.gen == g) & (P.scn == "sc1")].rep.astype(int))
        Zs = [np.load(V2_DIR / "part3/runs" / f"{g}_sc1_r{r:03d}.npz") for r in reps]
        tt = {(p, L): [] for p in PERS for L in (0, 3, 6)}; est = {p: [] for p in PERS}
        for i in range(len(Zs)):
            a, b = Zs[i], Zs[(i + 1) % len(Zs)]
            f, y = pc_coords(a["Q"], a["v"]), pc_coords(a["Q"], b["y"])
            for p, mk in period_masks(a["t_next"]).items():
                for L in (0, 3, 6):
                    h = mz_interaction(f[mk], y[mk], range(5), range(5, 44), L)
                    tt[(p, L)].append(h["t_diff"])
                est[p].append(h["diff"])
        for (p, L), t in tt.items():
            t = np.array(t)
            mz.append({"gen": g, "period": p, "lag": L, "n_pairs": len(t), "est_mean": np.mean(est[p]), "est_sd": np.std(est[p], ddof=1),
                       "t_sd": t.std(ddof=1), "reject_upper": float((t > Z1).mean()), "reject_lower": float((t < -Z1).mean()),
                       "reject_two_sided": float((np.abs(t) > Z2).mean())})
    MZ = pd.DataFrame(mz); MZ.to_csv(V2_DIR / "part3_mz_placebo.csv", index=False)
    tim = P.groupby(["gen", "scn"]).agg(n=("rep", "size"), sec=("total_seconds", "mean"), fallbacks=("n_fallback", "sum"),
                                        seed_min=("seed", "min"), seed_max=("seed", "max"), sr=("sr_static", "first"), eta0=("eta0", "first"),
                                        sr_timing_true=("sr_timing_true", "mean")).reset_index()
    tim.to_csv(V2_DIR / "part3_timing.csv", index=False)
    print("=== Part 3 timing ==="); print(tim.round(2).to_string(index=False))
    print("=== MZ placebo ==="); print(MZ.round(3).to_string(index=False))
    show = SUM[SUM.stat.isin([f"{p}.{k}" for p in PERS for k in STATS4 + ["eta.S", "eta.M", "eta.T", "eta.y", "H1.b_D"]] + ["kappa.rt_is", "kappa.rt_true", "kappa.is_true"])]
    print(show.round(3).to_string(index=False))
    return SUM, REJ, MZ, tim


def part4(P):
    K = pd.read_csv(V2_DIR / "korea_points.csv")
    rows = []
    for g in ("N", "BB"):
        for s in SCNS:
            d = P[(P.gen == g) & (P.scn == s)]
            for p in PERS:
                for k in STATS4:
                    x = d[f"{p}.{k}"].dropna().values
                    if not len(x):                                       # 아직 돌지 않은 칸
                        continue
                    r = {"gen": g, "scn": s, "period": p, "stat": k, "n": len(x), "sim_q05": np.quantile(x, .05), "sim_q50": np.quantile(x, .5),
                         "sim_q95": np.quantile(x, .95)}
                    for spec in ("CA", "A", "B"):
                        kv = float(K[(K.spec == spec) & (K.period == p)][k].iloc[0])
                        r[f"korea_{spec}"] = kv
                        r[f"pct_{spec}"] = float((x < kv).mean())                 # 경험적 누적분포 F(한국값)
                    rows.append(r)
    Q4 = pd.DataFrame(rows); Q4.to_csv(V2_DIR / "part4_korea_percentiles.csv", index=False)
    print("=== Part 4 (CA percentile) ===")
    print(Q4.pivot_table(index=["period", "stat"], columns=["gen", "scn"], values="pct_CA").round(2).to_string())
    for p in PERS:
        fig, axs = plt.subplots(len(STATS4), 2, figsize=(10, 2.1 * len(STATS4)), sharey="row")
        for i, k in enumerate(STATS4):
            for j, g in enumerate(("N", "BB")):
                ax = axs[i, j]
                data = [P[(P.gen == g) & (P.scn == s)][f"{p}.{k}"].dropna().values for s in SCNS]
                data = [x if len(x) else np.array([np.nan]) for x in data]
                ax.boxplot(data, widths=0.5, whis=(5, 95), showfliers=False, medianprops=dict(color="#333333"),
                           boxprops=dict(color="#888888"), whiskerprops=dict(color="#888888"), capprops=dict(color="#888888"))
                ax.set_xticks(range(1, len(SCNS) + 1)); ax.set_xticklabels([SCN_LAB[s] for s in SCNS] if i == len(STATS4) - 1 else [""] * len(SCNS))
                for spec, col, mk, sz in (("CA", "#257de0", "o", 36), ("A", "#f47230", "s", 20), ("B", "#00b894", "^", 20)):
                    kv = float(K[(K.spec == spec) & (K.period == p)][k].iloc[0])
                    ax.axhline(kv, color=col, lw=1.0 if spec == "CA" else 0.7, ls="-" if spec == "CA" else "--", alpha=0.9)
                    ax.scatter(np.arange(1, len(SCNS) + 1), [kv] * len(SCNS), color=col, marker=mk, s=sz, zorder=3,
                               label=f"Korea {spec}" + (" (main)" if spec == "CA" else ""), edgecolor="white", linewidth=0.6)
                if j == 0:
                    ax.set_ylabel(STAT_LAB[k])
                if i == 0:
                    ax.set_title(f"data generator {g}", loc="left")
        h, l = axs[0, 1].get_legend_handles_labels()
        fig.legend(h[:3], l[:3], loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.suptitle(f"Simulated distributions (box 25–75%, whiskers 5–95%) vs Korean point estimates — {'full 88 months' if p == 'full' else 'pre 2019-07~2025-12'}",
                     x=0.01, ha="left", fontsize=9.5)
        fig.tight_layout(rect=(0, 0.025, 1, 1)); fig.savefig(V2_DIR / f"fig_part4_{p}.png", dpi=150); plt.close(fig)
    return Q4


def fig_part1(AC):
    sl = np.load(V2_DIR / "part1/slopediff.npz")
    fig, ax = plt.subplots(figsize=(7, 3))
    for g, col in (("N", "#257de0"), ("BB", "#f47230")):
        r = AC[AC.gen == g].iloc[0]
        ax.plot(range(1, 25), [r[f"rho{L}"] for L in range(1, 25)], color=col, marker="o", ms=3, label=f"{g} (mean of 200 sims)")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("lag (months)"); ax.set_ylabel("autocorrelation")
    ax.set_title("Placebo: monthly η slope difference (S_odd − S_even), autocorrelation", loc="left", fontsize=9)
    ax.legend(); fig.tight_layout(); fig.savefig(V2_DIR / "fig_part1_acf.png", dpi=150); plt.close(fig)


def main(stage):
    if "1" in stage:
        _, AC = part1(); fig_part1(AC)
    if "2" in stage:
        part2()
    if "3" in stage or "4" in stage:
        P = load_p3()
        if "3" in stage:
            part3(P)
        if "4" in stage:
            part4(P)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="1234")
    main(ap.parse_args().stage)
