"""Draw the report figures from the published score tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image


GROUPS = [("above_both", "Strong-response candidates"),
          ("within_both", "Weak-response candidates")]


def save_gray(fig, path):
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    with Image.open(path) as image:
        gray = image.convert("L")
    gray.save(path, optimize=True)


def distances(results, scores, output):
    baselines = pd.read_csv(results / "dmso_baseline.csv")
    pooled = baselines.loc[baselines.scope == "pooled"].merge(
        scores[["condition", "condition_group"]], on="condition", validate="one_to_one"
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.7), sharey="row")
    fig.subplots_adjust(left=.17, right=.975, top=.91, bottom=.17, hspace=.65, wspace=.19)
    for row, (group, label) in enumerate(GROUPS):
        cohort = pooled.loc[pooled.condition_group == group].sort_values("kid")
        for col, metric in enumerate(["fid", "kid"]):
            ax = axes[row, col]
            y = np.arange(len(cohort))
            ax.hlines(y, cohort[metric], cohort["dmso_" + metric], color=".55", linewidth=1.3)
            ax.scatter(cohort["dmso_" + metric], y, marker="s", s=41, facecolors="white",
                       edgecolors="black", linewidths=1.1, zorder=3)
            ax.scatter(cohort[metric], y, marker="o", s=22, color="black", zorder=4)
            ax.set_yticks(y, cohort.condition)
            ax.set_ylim(len(y)-.5, -.5)
            ax.set_title((label + "  /  " if col == 0 else "") + metric.upper(),
                         loc="left", fontsize=10, fontweight="bold", pad=9)
            ax.set_xlabel(metric.upper() + " to real treatment")
            ax.margins(x=.07)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="x", color=".88", linewidth=.6)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", linestyle="", color="black", markersize=5, label="CellFlux"),
               Line2D([], [], marker="s", linestyle="", color="black", markerfacecolor="white",
                      markersize=6, label="Input DMSO")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    save_gray(fig, output / "distances.png")


def sample_size(results, scores, output):
    subsamples = pd.read_csv(results / "subsample_variability.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    fig.subplots_adjust(left=.09, right=.98, bottom=.29, top=.90, wspace=.34)
    for ax, metric in zip(axes, ["fid", "kid"]):
        panel = subsamples.loc[subsamples.metric == metric].pivot(
            index="condition", columns="n_per_role", values="median"
        )
        panel[40] = scores.set_index("condition")[metric]
        panel = panel.sort_index(axis="columns")
        ax.plot(panel.columns, panel.T, color=".72", linewidth=1)
        ax.plot(panel.columns, panel.median(), color="black", marker="o", markersize=4, linewidth=2.3)
        ax.set_xticks(panel.columns)
        ax.set_xlabel("Images per role, per compound")
        ax.set_ylabel(metric.upper() + " to real treatment")
        ax.grid(axis="y", color=".9", linewidth=.6)
    handles = [Line2D([], [], color="black", marker="o", markersize=4, label="Median across compounds"),
               Line2D([], [], color=".65", label="Individual compounds")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    save_gray(fig, output / "sample_size.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.edgecolor": ".35", "figure.facecolor": "white"})
    scores = pd.read_csv(args.results / "condition_scores.csv")
    distances(args.results, scores, args.output)
    sample_size(args.results, scores, args.output)
