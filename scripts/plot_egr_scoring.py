#!/usr/bin/env python3
"""Plot the retrieval scoring strategies compared in the paper's Fig. 2."""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_egr_scoring import CONDITIONS, METRICS, paired_tests

NAMES = ("Base", "Encoding\nonly", "Shuffled\nEGR", "Full EGR\n(Ours)")
COLORS = ("#4477AA", "#D38B2A", "#AA6688", "#188B78")
PANELS = (("auc_roc", "AUC-ROC", 1), ("mrr", "MRR", 1), ("top_10", "Top-10 (%)", 100), ("top_50", "Top-50 (%)", 100))
INK = "#273C46"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # fallback fonts are fine


def stars(p: float) -> str:
    return "***" if p < .001 else "**" if p < .01 else "*"


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=project / "results/egr_scoring_strategies")
    parser.add_argument("--output", type=Path, default=project / "results/figures/fig2_egr_scoring.png")
    args = parser.parse_args()
    table: dict = {}
    with (args.results_dir / "participant_metrics.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            table.setdefault(row["participant"], {}).setdefault(row["condition"], {})[row["metric"]] = float(row["value"])
    if len(table) < 2:
        raise SystemExit("At least two held-out participants are needed for this figure.")
    tests = paired_tests(table)

    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 5.9,
                         "axes.labelsize": 6.1, "ytick.labelsize": 5.6, "axes.linewidth": .5,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(251 / 72, 118 / 72))
    fig.subplots_adjust(left=.13, right=.995, bottom=.125, top=.985, wspace=.45, hspace=.14)
    for index, (ax, (metric, label, scale)) in enumerate(zip(axes.ravel(), PANELS)):
        values = np.array([[row[c][metric] * scale for c in CONDITIONS] for row in table.values()])
        means, sd = values.mean(0), values.std(0, ddof=1)
        low = values.min() - np.ptp(values) * .25
        span, top = values.max() - low, max(values.max(), (means + sd).max())
        ax.bar(range(4), means - low, bottom=low, width=.62, color=[c + "40" for c in COLORS],
               edgecolor=COLORS, linewidth=[.6, .6, .6, .9], zorder=2)
        ax.errorbar(range(4), means, yerr=sd, fmt="none", ecolor=INK, elinewidth=.55, capsize=1.6, capthick=.55, zorder=3)
        ax.plot(range(4), values.T, color="#8C959C", lw=.3, alpha=.6, zorder=2.5)
        for j, color in enumerate(COLORS):
            ax.scatter(np.full(len(values), j), values[:, j], s=3.5, color=color, edgecolor="white", linewidth=.15, zorder=4)
        for level, start in enumerate((2, 1, 0)):
            p = tests[metric][f"full_egr minus {CONDITIONS[start]}"]["p_holm"]
            if p >= .05:
                continue
            y = top + span * (.06 + .22 * level)
            ax.plot([start, start, 3, 3], [y - span * .03, y, y, y - span * .03], color=INK, lw=.45)
            ax.text((start + 3) / 2, y, stars(p), ha="center", va="bottom", fontsize=5.6)
        ax.set(xlim=(-.55, 3.55), ylim=(low, top + span * .76))
        ax.set_xticks(range(4), NAMES, fontsize=4.7)
        ax.get_xticklabels()[3].set_fontweight("bold")
        ax.set_ylabel(label, labelpad=2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, width=.45, pad=1.5)
        if index < 2:
            ax.tick_params(axis="x", labelbottom=False, length=0)
        ax.grid(axis="y", lw=.3, color="#E7E7E7")
        ax.set_axisbelow(True)
        for tick in ax.get_yticklabels():
            tick.set_fontfamily(["Times New Roman", "Liberation Serif", "DejaVu Serif"])
        ax.text(-.36, 1.015, "ABCD"[index], transform=ax.transAxes, fontsize=7, weight="bold", va="top")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=600, facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"), facecolor="white")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
