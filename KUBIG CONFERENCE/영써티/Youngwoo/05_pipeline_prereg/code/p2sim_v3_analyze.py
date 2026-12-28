"""[P2sim v3] 정리: Part A (보정 격자·선택), Part B (시나리오 요약, MZ 위약), Part C (식별력 곡선), Part E (한국 값의 위치).

사용: python work/code/p2sim_v3_analyze.py --stage A      # partA/selection.json, partA_grid.csv, v2 재현 확인
      python work/code/p2sim_v3_analyze.py --stage BCE    # Part B, C, E 표·그림 (Part D 의 korea_points_v3.csv 필요)
출력: work/results/p2sim_v3/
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
from pipeline.estimators import mz_interaction  # noqa: E402
from pipeline.portfolio import pc_coords  # noqa: E402
from pipeline.simulate import V2_DIR, V3_DIR  # noqa: E402

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500)
Z1, Z2 = 1.6448536269514722, 1.959963984540054
PERS = ("full", "pre2026")
GENS = ("NV", "BB", "N")
SCNS = ["sc1", "sc2w", "sc2s", "sc3"]
SCN_LAB = {"sc1": "Sc1 none", "sc2w": "Sc2 weak", "sc2s": "Sc2 strong", "sc3": "Sc3 per-factor"}
GEN_LAB = {"NV": "NV (main)", "BB": "Sc1-BB: Korean noise resample", "N": "N (auxiliary)"}
C_SR, C_DUR = (0.5, 1.0, 2.0, 4.0), (105, 252)
KOREA_TARGET = {"full": {"eta.S": 0.734, "eta.y": 0.877, "Rshare5.S": 0.949}, "pre2026": {"eta.S": 0.697, "eta.y": 0.859, "Rshare5.S": 0.960}}
STATS_E = ["eta.T-S", "eta.M-S", "eta.M-y", "H1.diff", "H1.b_R", "Rshare5.M"]
JOINT = ["eta.T-S", "eta.M-y", "H1.diff", "H1.b_R", "Rshare5.M"]                 # 결합 거리 묶음 (지시서 Part E-2)
C_STATS = ["kappa.rt_true", "kappa.is_true", "eta.T-S", "eta.M-y", "H1.diff", "H1.b_R", "Rshare5.M", "SR.M.D_k5"]
LAB = {"eta.T-S": "η_T − η_S", "eta.M-S": "η_M − η_S", "eta.M-y": "η_M − η_y", "H1.diff": "b_D − b_R", "H1.b_R": "b_R (PC6–44)",
       "Rshare5.M": "R risk share (M, k=5)", "kappa.rt_true": "κ real-time vs true", "kappa.is_true": "κ in-sample vs true",
       "SR.M.D_k5": "SR of M, D_k5 (ann.)"}
plt.rcParams.update({"axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 8.5, "lines.linewidth": 1.5,
                     "legend.frameon": False})


def c_name(sr, dur):
    return f"c_t{sr:g}_d{dur}"


# ---------------------------------------------------------------- Part A
def partA():
    S = pd.read_csv(V3_DIR / "partA/stats.csv")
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
    G.to_csv(V3_DIR / "partA_grid.csv", index=False)
    sel = {}
    for g, d in G.groupby("gen"):
        best = d.sort_values(["distance_full", "sr"]).iloc[0]
        edge = [x for x, v, lo, hi in (("SR", best.sr, 0.25, 3.0), ("eta0", best.eta0, 0.0, 2.0)) if v in (lo, hi)]
        sel[g] = {"sr": float(best.sr), "eta0": float(best.eta0), "distance_full": float(best.distance_full), "edge": edge}
    json.dump(sel, open(V3_DIR / "partA/selection.json", "w"), indent=1)
    # v2 Part 2 와 겹치는 칸(N, BB × SR ≤ 1.5 × η₀ ∈ {1, 2}) 재현 확인
    V = pd.read_csv(V2_DIR / "part2/stats.csv")
    keys = ["gen", "sr_static", "eta0", "seed"]
    V["eta0"] = V.eta0.astype(float)
    M = V.merge(S, on=keys, suffixes=("_v2", "_v3"))
    cols = [c for c in ("full.eta.S", "full.eta.y", "full.Rshare5.S", "pre2026.eta.S", "pre2026.eta.y", "pre2026.Rshare5.S")]
    mx = max(float(np.abs(M[c + "_v2"] - M[c + "_v3"]).max()) for c in cols)
    print(f"v2 reproduction: {len(M)} overlapping reps, max |diff| over 6 stats = {mx:.3e}")
    print("=== Part A ==="); print(G.round(3).to_string(index=False)); print("selection:", sel)
    return G, sel


# ---------------------------------------------------------------- 자료 불러오기
def selections():
    s2 = json.load(open(V2_DIR / "part2/selection.json"))
    s3 = json.load(open(V3_DIR / "partA/selection.json"))
    src = {}
    for g in GENS:
        same = g in s2 and abs(s2[g]["sr"] - s3[g]["sr"]) < 1e-12 and abs(s2[g]["eta0"] - s3[g]["eta0"]) < 1e-12
        src[g] = "v2" if same else "v3"
    return s3, src


def load_B():
    _, src = selections()
    fr = []
    for g in GENS:
        for s in SCNS:
            f = (V2_DIR / "part3" if src[g] == "v2" else V3_DIR / "partB") / f"stats_{g}_{s}.csv"
            if f.exists():
                d = pd.read_csv(f); d["source"] = src[g]; fr.append(d)
    return pd.concat(fr, ignore_index=True), src


def load_C(B):
    fr = []
    for sr in C_SR:
        for dur in C_DUR:
            nm = c_name(sr, dur)
            if dur == 105 and sr in (0.5, 1.0):                         # Part B 재사용 (rep 0..24, 같은 시드)
                d = B[(B.gen == "NV") & (B.scn == ("sc2w" if sr == 0.5 else "sc2s")) & (B.rep < 25)].copy()
                d["reused"] = True
            else:
                f = V3_DIR / "partC" / f"stats_NV_{nm}.csv"
                if not f.exists():
                    continue
                d = pd.read_csv(f); d["reused"] = False
            d["cell"], d["c_sr"], d["c_dur"] = nm, sr, dur
            fr.append(d)
    return pd.concat(fr, ignore_index=True)


# ---------------------------------------------------------------- Part B
def partB(B, src):
    keys = [c for c in B.columns if c.startswith(PERS) and not c.split(".")[-1].startswith("t")] + \
           [c for c in B.columns if c.startswith(("kappa.", "agree.", "bull_share."))]
    rows = []
    for (g, s), d in B.groupby(["gen", "scn"]):
        for k in keys:
            x = d[k].dropna()
            if len(x):
                rows.append({"gen": g, "scn": s, "stat": k, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1),
                             "q05": x.quantile(.05), "q50": x.quantile(.5), "q95": x.quantile(.95)})
    SUM = pd.DataFrame(rows); SUM.to_csv(V3_DIR / "partB_summary.csv", index=False)
    mz = []
    for g in GENS:
        root = (V2_DIR / "part3/runs") if src[g] == "v2" else (V3_DIR / "partB/runs")
        reps = sorted(B[(B.gen == g) & (B.scn == "sc1")].rep.astype(int))
        if not reps:
            continue
        Zs = [np.load(root / f"{g}_sc1_r{r:03d}.npz") for r in reps]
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
    MZ = pd.DataFrame(mz); MZ.to_csv(V3_DIR / "partB_mz_placebo.csv", index=False)
    tim = B.groupby(["gen", "scn"]).agg(n=("rep", "size"), sec=("total_seconds", "mean"), fallbacks=("n_fallback", "sum"),
                                       sr=("sr_static", "first"), eta0=("eta0", "first"), source=("source", "first"),
                                       sr_timing_true=("sr_timing_true", "mean")).reset_index()
    tim.to_csv(V3_DIR / "partB_timing.csv", index=False)
    print("=== Part B timing ==="); print(tim.round(2).to_string(index=False))
    print("=== MZ placebo ==="); print(MZ.round(3).to_string(index=False))
    return SUM, MZ


# ---------------------------------------------------------------- Part C
def partC(Cdf, K):
    rows = []
    for (nm, sr, dur), d in Cdf.groupby(["cell", "c_sr", "c_dur"]):
        for p in PERS:
            for k in C_STATS:
                col = k if k.startswith("kappa") else f"{p}.{k}"
                if k.startswith("kappa") and p != "full":
                    continue
                x = d[col].dropna()
                rows.append({"cell": nm, "sr_timing": sr, "dur": dur, "period": p if not k.startswith("kappa") else "88m", "stat": k,
                             "n": len(x), "mean": x.mean(), "q05": x.quantile(.05), "q95": x.quantile(.95),
                             "reused_from_B": bool(d.reused.iloc[0])})
    CS = pd.DataFrame(rows); CS.to_csv(V3_DIR / "partC_curves.csv", index=False)
    kca = {p: K[(K.spec == "CA") & (K.ncand == 2) & (K.period == p)].iloc[0] for p in PERS}
    for p in PERS:
        fig, axs = plt.subplots(2, 4, figsize=(12, 5.4))
        for ax, k in zip(axs.ravel(), C_STATS):
            pp = "88m" if k.startswith("kappa") else p
            for dur, col in ((105, "#257de0"), (252, "#f47230")):
                d = CS[(CS.stat == k) & (CS.dur == dur) & (CS.period == pp)].sort_values("sr_timing")
                ax.fill_between(d.sr_timing, d.q05, d.q95, color=col, alpha=0.13, lw=0)
                ax.plot(d.sr_timing, d["mean"], color=col, marker="o", ms=4, label=f"mean duration {dur}d (band 5–95%)")
            if k in kca[p].index and pd.notna(kca[p].get(k, np.nan)):
                ax.axhline(kca[p][k], color="#333333", lw=1.0, ls="--", label="Korea CA (ncand 2)")
            ax.set_xscale("log"); ax.set_xticks(C_SR); ax.set_xticklabels([f"{x:g}" for x in C_SR]); ax.minorticks_off()
            ax.set_title(LAB[k], loc="left", fontsize=9)
            ax.set_xlabel("timing SR (ann., top-5 common regime)")
        h, l = axs[0, 2].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5)
        fig.suptitle(f"Identification curve, NV generator, ncand 2, 25 sims per cell — {'full 88 months' if p == 'full' else 'pre 2019-07~2025-12'}"
                     " (κ panels: whole 88 months)", x=0.01, ha="left", fontsize=9.5)
        fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(V3_DIR / f"fig_partC_{p}.png", dpi=150); plt.close(fig)
    show = CS[CS.period.isin(["full", "88m"])].pivot_table(index="stat", columns=["dur", "sr_timing"], values="mean")
    print("=== Part C (full / 88m means) ==="); print(show.round(3).to_string())
    return CS


# ---------------------------------------------------------------- Part E
def mahal_pct(X, k):
    """X: (n, 5) 시뮬 통계, k: 한국 벡터. 한국 거리²은 전체 평균·공분산, 시뮬 i 는 나머지로 (leave-one-out)."""
    X = X[np.isfinite(X).all(1)]
    n = len(X)
    m, S = X.mean(0), np.cov(X, rowvar=False)
    dk = float((k - m) @ np.linalg.solve(S, k - m))
    di = []
    for i in range(n):
        Xo = np.delete(X, i, 0)
        mo, So = Xo.mean(0), np.cov(Xo, rowvar=False)
        di.append(float((X[i] - mo) @ np.linalg.solve(So, X[i] - mo)))
    di = np.array(di)
    return dk, float((di < dk).mean()), n, float(np.quantile(di, .95))


def partE(B, Cdf, K):
    cells = [(g, s, B[(B.gen == g) & (B.scn == s)], "B") for g in GENS for s in SCNS] + \
            [("NV", nm, d, "C") for nm, d in Cdf.groupby("cell")]
    rows, jrows = [], []
    for g, s, d, part in cells:
        if not len(d):
            continue
        for p in PERS:
            for k in STATS_E:
                x = d[f"{p}.{k}"].dropna().values
                r = {"part": part, "gen": g, "cell": s, "period": p, "stat": k, "n": len(x)}
                for spec in ("CA", "A", "B"):
                    kv = float(K[(K.spec == spec) & (K.ncand == 2) & (K.period == p)][k].iloc[0])
                    r[f"korea_{spec}"], r[f"pct_{spec}"] = kv, float((x < kv).mean())
                rows.append(r)
            X = d[[f"{p}.{k}" for k in JOINT]].values
            jr = {"part": part, "gen": g, "cell": s, "period": p}
            for spec in ("CA", "A", "B"):
                kv = K[(K.spec == spec) & (K.ncand == 2) & (K.period == p)][JOINT].values[0].astype(float)
                dk, pct, n, q95 = mahal_pct(X, kv)
                jr.update({f"d2_{spec}": dk, f"pct_{spec}": pct})
            jr.update({"n": n, "sim_d2_q95": q95, "compatible_CA": jr["pct_CA"] <= 0.95})
            jrows.append(jr)
    P = pd.DataFrame(rows); P.to_csv(V3_DIR / "partE_percentiles.csv", index=False)
    J = pd.DataFrame(jrows); J.to_csv(V3_DIR / "partE_joint.csv", index=False)
    print("=== Part E-1 (CA pct, Part B cells) ===")
    print(P[P.part == "B"].pivot_table(index=["period", "stat"], columns=["gen", "cell"], values="pct_CA").round(2).to_string())
    print(P[P.part == "C"].pivot_table(index=["period", "stat"], columns=["cell"], values="pct_CA").round(2).to_string())
    print("=== Part E-2 joint ==="); print(J.round(3).to_string(index=False))
    return P, J


def fig_B(B, K):
    for p in PERS:
        fig, axs = plt.subplots(len(STATS_E), 3, figsize=(13, 2.1 * len(STATS_E)), sharey="row")
        for i, k in enumerate(STATS_E):
            for j, g in enumerate(GENS):
                ax = axs[i, j]
                data = [B[(B.gen == g) & (B.scn == s)][f"{p}.{k}"].dropna().values for s in SCNS]
                data = [x if len(x) else np.array([np.nan]) for x in data]
                ax.boxplot(data, widths=0.5, whis=(5, 95), showfliers=False, medianprops=dict(color="#333333"),
                           boxprops=dict(color="#888888"), whiskerprops=dict(color="#888888"), capprops=dict(color="#888888"))
                ax.set_xticks(range(1, 5)); ax.set_xticklabels([SCN_LAB[s] for s in SCNS] if i == len(STATS_E) - 1 else [""] * 4)
                for spec, col, mk, sz in (("CA", "#257de0", "o", 36), ("A", "#f47230", "s", 20), ("B", "#00b894", "^", 20)):
                    kv = float(K[(K.spec == spec) & (K.ncand == 2) & (K.period == p)][k].iloc[0])
                    ax.axhline(kv, color=col, lw=1.0 if spec == "CA" else 0.7, ls="-" if spec == "CA" else "--", alpha=0.9)
                    ax.scatter(np.arange(1, 5), [kv] * 4, color=col, marker=mk, s=sz, zorder=3, edgecolor="white", linewidth=0.6,
                               label=f"Korea {spec}, ncand 2" + (" (main)" if spec == "CA" else ""))
                if j == 0:
                    ax.set_ylabel(LAB[k])
                if i == 0:
                    ax.set_title(GEN_LAB[g], loc="left")
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h[:3], l[:3], loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.suptitle(f"Simulated distributions (box 25–75%, whiskers 5–95%) vs Korean point estimates — {'full 88 months' if p == 'full' else 'pre 2019-07~2025-12'}",
                     x=0.01, ha="left", fontsize=9.5)
        fig.tight_layout(rect=(0, 0.025, 1, 1)); fig.savefig(V3_DIR / f"fig_partB_{p}.png", dpi=150); plt.close(fig)


def main(stage):
    if "A" in stage:
        partA()
    if any(c in stage for c in "BCE"):
        K = pd.read_csv(V3_DIR / "korea_points_v3.csv")
        B, src = load_B()
        print("Part B sources:", src)
        Cdf = load_C(B)
        if "B" in stage:
            partB(B, src); fig_B(B, K)
        if "C" in stage:
            partC(Cdf, K)
        if "E" in stage:
            partE(B, Cdf, K)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A")
    main(ap.parse_args().stage)
