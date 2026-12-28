"""[P2prep B] 시뮬레이션 결과 정리.

사용: python work/code/p2sim_analyze.py [--stage ncand|all]
입력: work/results/p2sim/stats_{tag}_sc{s}.csv, runs/main/sc1_r*.npz (MZ 위약)
출력: work/results/p2sim/*.csv, *.png
- ncand 비교: Sc1 반복 0~9, ncand 10 (tag ncmp10) vs ncand 2 (tag main 의 같은 반복; 같은 자료 시드)
- 시나리오별 분포, 단측 5% 기각률, 위약 크기, 한국 관측값 비교(이미 본 값만)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.estimators import mz_interaction  # noqa: E402
from pipeline.diagnostics import period_masks  # noqa: E402
from pipeline.portfolio import pc_coords  # noqa: E402
from pipeline.simulate import SIM_DIR  # noqa: E402

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
Z05 = 1.6448536269514722
COL = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
plt.rcParams.update({"axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "lines.linewidth": 2,
                     "legend.frameon": False})

# 한국 관측값: 이미 본 값만 (1b 표 1-1, 1c 표 Q1, 1b 표 1-3, 1c-2 (b))
KOREA = {"full.eta.M": 0.61, "full.eta.T": 0.57, "full.eta.S": 0.74, "full.eta.y": 0.88,
         "full.eta.T-S": (-0.173, -0.161), "full.eta.M-S": (-0.142, -0.117), "full.Rshare5.M": (0.95, 0.96),
         "full.Rshare5.S": (0.95, 0.96), "full.Rshare5.T": (0.95, 0.96)}
KOREA_MZ = {  # 1c-2 (b) 순위별 절편, 예상치 M, 전체 (지연 3 t 는 생략)
    "A_s0": {"PC1-5": 0.234, "PC6-10": 0.178, "PC11-20": -0.074, "PC21-44": 0.024},
    "B_s0": {"PC1-5": 0.185, "PC6-10": 0.079, "PC11-20": -0.008, "PC21-44": -0.010},
    "CA_s0": {"PC1-5": 0.190, "PC6-10": 0.075, "PC11-20": 0.010, "PC21-44": 0.039}}


def load(tag, scn):
    f = SIM_DIR / f"stats_{tag}_sc{scn}.csv"
    return pd.read_csv(f) if f.exists() else None


def ncand_compare():
    a, b = load("ncmp10", 1), load("main", 1)
    b = b[b.rep.isin(a.rep)].set_index("rep").sort_index(); a = a.set_index("rep").sort_index()
    keys = []
    for p in ("full", "pre2026"):
        keys += [f"{p}.eta.T-S", f"{p}.eta.M-S", f"{p}.eta.M-y", f"{p}.H1.diff", f"{p}.H1.b_D", f"{p}.H1.b_R",
                 f"{p}.eta.M", f"{p}.eta.T", f"{p}.Rshare5.M", f"{p}.SR.M.full", f"{p}.SR.T.full"]
    keys += ["kappa.rt_is"]
    rows = []
    for k in keys:
        d = a[k] - b[k]
        sd = a[k].std(ddof=1)
        rows.append({"stat": k, "mean_nc10": a[k].mean(), "mean_nc2": b[k].mean(), "sd_nc10": sd, "sd_nc2": b[k].std(ddof=1),
                     "mean_paired_diff": d.mean(), "mean_abs_paired_diff": d.abs().mean(), "max_abs_paired_diff": d.abs().max(),
                     "abs_mean_diff/sd": abs(d.mean()) / sd, "mean_abs_diff/sd": d.abs().mean() / sd,
                     "key": any(k.endswith(s) for s in (".eta.T-S", ".eta.M-S", ".eta.M-y", ".H1.diff"))})
    R = pd.DataFrame(rows)
    T = pd.DataFrame({"ncand": [10, 2], "n_reps": [len(a), len(b)], "oos_seconds_mean": [a.oos_seconds.mean(), b.oos_seconds.mean()],
                      "total_seconds_mean": [a.total_seconds.mean(), b.total_seconds.mean()]})
    R.to_csv(SIM_DIR / "ncand_compare.csv", index=False); T.to_csv(SIM_DIR / "ncand_timing.csv", index=False)
    print(R.round(4).to_string(index=False)); print(T.round(1).to_string(index=False))
    kk = R[R.key]
    print("criterion (key stats): max mean|paired diff|/sd = %.3f, max |mean paired diff|/sd = %.3f"
          % (kk["mean_abs_diff/sd"].max(), kk["abs_mean_diff/sd"].max()))
    return R, T


def summarize(S):
    keys = [c for c in S[1].columns if c.startswith(("full.", "pre2026.", "kappa.", "agree.", "bull_share."))
            and not c.split(".")[-1].startswith("t")]
    rows = []
    for scn, df in S.items():
        for k in keys:
            if k not in df:
                continue
            x = df[k].dropna()
            if not len(x):
                continue
            q = np.quantile(x, [0.05, 0.5, 0.95])
            rows.append({"scenario": f"Sc{scn}", "stat": k, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1), "q05": q[0], "q50": q[1], "q95": q[2]})
    return pd.DataFrame(rows)


def rejections(S):
    rows = []
    for scn, df in S.items():
        for p in ("full", "pre2026"):
            for L in (0, 3, 6):
                for lab, col, side in (("H1′ b_D − b_R > 0", f"{p}.H1.diff.t{L}", 1), ("H2′ η_T − η_S < 0", f"{p}.eta.T-S.t{L}", -1),
                                       ("H3′ η_M − η_y < 0", f"{p}.eta.M-y.t{L}", -1), ("(보조) η_M − η_S < 0", f"{p}.eta.M-S.t{L}", -1)):
                    t = df[col].dropna()
                    rows.append({"scenario": f"Sc{scn}", "period": p, "lag": L, "test": lab, "n": len(t),
                                 "reject_rate": float((side * t > Z05).mean())})
    return pd.DataFrame(rows)


def placebo_eta(s1):
    rows = []
    for p in ("full", "pre2026"):
        for L in (0, 3, 6):
            t = s1[f"{p}.etaP.odd-even.t{L}"].dropna()
            rows.append({"placebo": "η: S_odd − S_even", "period": p, "lag": L, "n": len(t), "mean_est": s1[f"{p}.etaP.odd-even"].mean(),
                         "sd_est": s1[f"{p}.etaP.odd-even"].std(ddof=1), "reject_lower_5%": float((t < -Z05).mean()),
                         "reject_upper_5%": float((t > Z05).mean()), "reject_two_sided_5%": float((t.abs() > 1.959964).mean()),
                         "sd_t": t.std(ddof=1)})
    return rows


def placebo_mz(reps):
    """시뮬레이션 r 의 예상치 f = Q_r′v_r 와 r+1 의 실현 y = Q_r′y_{r+1} 을 짝지음 (마지막은 첫 번째와; 원형)."""
    files = [SIM_DIR / "runs/main" / f"sc1_r{r:03d}.npz" for r in reps]
    Z = [np.load(f) for f in files]
    stats = []
    for i in range(len(Z)):
        a, b = Z[i], Z[(i + 1) % len(Z)]
        f = pc_coords(a["Q"], a["v"]); y = pc_coords(a["Q"], b["y"])
        row = {}
        for p, mk in period_masks(a["t_next"]).items():
            for L in (0, 3, 6):
                h = mz_interaction(f[mk], y[mk], range(5), range(5, 44), L)
                row[f"{p}.diff"] = h["diff"]; row[f"{p}.t{L}"] = h["t_diff"]
        stats.append(row)
    P = pd.DataFrame(stats)
    rows = []
    for p in ("full", "pre2026"):
        for L in (0, 3, 6):
            t = P[f"{p}.t{L}"]
            rows.append({"placebo": "MZ: b_D − b_R (r 예상치 × r+1 실현)", "period": p, "lag": L, "n": len(t), "mean_est": P[f"{p}.diff"].mean(),
                         "sd_est": P[f"{p}.diff"].std(ddof=1), "reject_lower_5%": float((t < -Z05).mean()),
                         "reject_upper_5%": float((t > Z05).mean()), "reject_two_sided_5%": float((t.abs() > 1.959964).mean()),
                         "sd_t": t.std(ddof=1)})
    return rows, P


def korea_compare(S):
    rows = []
    for k, v in KOREA.items():
        lo, hi = (v, v) if np.isscalar(v) else v
        r = {"stat": k, "korea_lo": lo, "korea_hi": hi}
        for scn, df in S.items():
            x = df[k].dropna()
            r[f"Sc{scn}_mean"] = x.mean(); r[f"Sc{scn}_q05"] = np.quantile(x, .05); r[f"Sc{scn}_q95"] = np.quantile(x, .95)
            r[f"Sc{scn}_pct_of_korea_lo"] = float((x < lo).mean()); r[f"Sc{scn}_pct_of_korea_hi"] = float((x < hi).mean())
        rows.append(r)
    for run, gb in KOREA_MZ.items():
        for g, v in gb.items():
            k = f"full.mzM.{g}"
            r = {"stat": f"{k} (Korea {run})", "korea_lo": v, "korea_hi": v}
            for scn, df in S.items():
                x = df[k].dropna()
                r[f"Sc{scn}_mean"] = x.mean(); r[f"Sc{scn}_q05"] = np.quantile(x, .05); r[f"Sc{scn}_q95"] = np.quantile(x, .95)
                r[f"Sc{scn}_pct_of_korea_lo"] = r[f"Sc{scn}_pct_of_korea_hi"] = float((x < v).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def figures(S):
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, (k, lab) in zip(axs, (("full.eta.S", "η_S"), ("full.eta.M", "η_M"), ("full.eta.T", "η_T"), ("full.eta.y", "η_y"))):
        allx = np.concatenate([df[k].dropna().values for df in S.values()] + [[KOREA[k]]])
        bins = np.linspace(allx.min() - 0.05, allx.max() + 0.05, 30)
        for scn, df in S.items():
            ax.hist(df[k].dropna(), bins=bins, histtype="step", color=COL[scn], lw=1.6, label=f"Sc{scn}")
        ax.axvline(KOREA[k], color="#333333", lw=1.4, ls="--", label="Korea (A_s0, seen)")
        ax.set_title(lab, loc="left"); ax.set_xlabel("slope (month FE), full 88 months")
    axs[0].set_ylabel("simulations"); axs[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Simulated η by scenario vs Korean observed value", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(SIM_DIR / "fig_eta_by_scenario.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, x in zip(axs, ("S", "M", "T")):
        k = f"full.Rshare5.{x}"
        allx = np.concatenate([df[k].dropna().values for df in S.values()] + [[0.95, 0.96]])
        bins = np.linspace(allx.min() - 0.01, min(1, allx.max() + 0.01), 30)
        for scn, df in S.items():
            ax.hist(df[k].dropna(), bins=bins, histtype="step", color=COL[scn], lw=1.6, label=f"Sc{scn}")
        ax.axvspan(0.95, 0.96, color="#333333", alpha=0.15, lw=0, label="Korea 0.95–0.96 (seen)")
        ax.set_title(f"forecast {x}", loc="left"); ax.set_xlabel("mean R share of ex-ante risk (k = 5)")
    axs[0].set_ylabel("simulations"); axs[-1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Simulated R risk share by scenario vs Korean observed range", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(SIM_DIR / "fig_riskshare_by_scenario.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, (k, lab) in zip(axs, (("full.eta.T-S", "η_T − η_S"), ("full.eta.M-S", "η_M − η_S"), ("full.eta.M-y", "η_M − η_y"), ("full.H1.diff", "b_D − b_R"))):
        allx = np.concatenate([df[k].dropna().values for df in S.values()])
        bins = np.linspace(allx.min(), allx.max(), 30)
        for scn, df in S.items():
            ax.hist(df[k].dropna(), bins=bins, histtype="step", color=COL[scn], lw=1.6, label=f"Sc{scn}")
        if k in KOREA:
            ax.axvspan(*KOREA[k], color="#333333", alpha=0.2, lw=0, label="Korea A/B/CA (seen)")
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(lab, loc="left"); ax.set_xlabel("estimate, full 88 months")
    axs[0].set_ylabel("simulations"); axs[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Simulated test statistics by scenario (Korean H1′ and H3′ not computed)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(SIM_DIR / "fig_tests_by_scenario.png", dpi=150); plt.close(fig)


def main(stage):
    if stage in ("ncand", "all"):
        print("=== ncand compare ==="); ncand_compare()
    if stage == "ncand":
        return
    S = {s: load("main", s) for s in (1, 2, 3)}
    S = {k: v for k, v in S.items() if v is not None}
    print({k: len(v) for k, v in S.items()})
    SUM = summarize(S); SUM.to_csv(SIM_DIR / "scenario_summary.csv", index=False)
    REJ = rejections(S); REJ.to_csv(SIM_DIR / "rejection_rates.csv", index=False)
    print("=== summary ==="); print(SUM.round(3).to_string(index=False))
    print("=== rejection ==="); print(REJ.pivot_table(index=["test", "period", "lag"], columns="scenario", values="reject_rate").round(3).to_string())
    pe = placebo_eta(S[1]); pm, PM = placebo_mz(sorted(S[1].rep.astype(int)))
    PL = pd.DataFrame(pe + pm); PL.to_csv(SIM_DIR / "placebo_size.csv", index=False); PM.to_csv(SIM_DIR / "placebo_mz_pairs.csv", index=False)
    print("=== placebo ==="); print(PL.round(3).to_string(index=False))
    KC = korea_compare(S); KC.to_csv(SIM_DIR / "korea_compare.csv", index=False)
    print("=== korea compare ==="); print(KC.round(3).to_string(index=False))
    tim = pd.DataFrame([{"scenario": f"Sc{s}", "n": len(df), "oos_seconds_mean": df.oos_seconds.mean(), "total_seconds_mean": df.total_seconds.mean(),
                         "total_minutes_sum": df.total_seconds.sum() / 60, "fallbacks": int(df.n_fallback.sum()),
                         "seeds": f"{int(df.seed.min())}–{int(df.seed.max())}"} for s, df in S.items()])
    tim.to_csv(SIM_DIR / "timing.csv", index=False); print(tim.round(1).to_string(index=False))
    figures(S)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    main(ap.parse_args().stage)
