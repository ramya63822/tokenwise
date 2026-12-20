"""Draw the threshold trade-off chart for the README from the sweep's CSV.

    python -m bench.plot_sweep --threshold 0.92
"""
from __future__ import annotations

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"True": ("Guard on", "#257de0", "o"), "False": ("Guard off", "#f47230", "s")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="bench/results/threshold_sweep.csv")
    ap.add_argument("--out", default="bench/results/threshold_sweep.png")
    ap.add_argument("--threshold", type=float, default=0.92, help="chosen threshold to mark")
    ap.add_argument("--note", default="gemini-embedding-2, synthetic workload of 1,560 requests")
    args = ap.parse_args()
    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.6), dpi=160, sharex=True)
    panels = [("semantic_hit_rate", "Semantic hit rate (share of all requests)"),
              ("false_hit_rate", "Wrong answers (share of semantic hits)")]
    for ax, (col, title) in zip(axes, panels):
        for guard in ("False", "True"):
            label, color, marker = SERIES[guard]
            pts = [(float(r["threshold"]), float(r[col])) for r in rows if r["guard"] == guard]
            ax.plot(*zip(*pts), color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.2, label=label, zorder=3,
                    clip_on=False)
            at = dict(pts).get(args.threshold)
            if at is not None and (col == "false_hit_rate" or guard == "True"):
                ax.annotate(f"{at:.1%}", (args.threshold, at), xytext=(-9, -15) if col == "semantic_hit_rate" else (7, 8 if guard == "False" else 5),
                            textcoords="offset points", fontsize=9.5, color=INK,
                            ha="right" if col == "semantic_hit_rate" else "left")
        ax.axvline(args.threshold, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(length=0)
    axes[0].annotate(f"Threshold {args.threshold:.2f}", (args.threshold, 1), xycoords=("data", "axes fraction"),
                     xytext=(6, -10), textcoords="offset points", fontsize=9.5, color=MUTED)
    axes[1].set_xlabel("Similarity threshold")
    axes[1].set_xticks(sorted({float(r["threshold"]) for r in rows}))
    axes[1].xaxis.set_major_formatter("{x:.2f}")
    fig.suptitle("A higher threshold costs hits; the guard removes wrong answers", x=0.02, y=0.985, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.02, 0.928, args.note, color=MUTED, fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.985, 0.955), ncols=2,
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(args.out, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
