"""Branch exp/sets: summarise and plot scripts/ds_mini.sh runs.

usage: python3 scripts/plot_ds_mini.py outputs/ds_6x3
Reads OUT/<arch>_seed<s>/exact_scores.csv (every checkpoint scored against the exact solution,
network alone), prints per run and mean ± s.e. over seeds of the last checkpoint, and writes
OUT/ds_mini.pdf: regret, optimal share and R² against training time and against games.
"""
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np


def main(out):
    runs = defaultdict(dict)  # arch -> seed -> rows
    for fn in sorted(glob.glob(f"{out}/*_seed*/exact_scores.csv")):
        m = re.match(r"(.+)_seed(\d+)$", os.path.basename(os.path.dirname(fn)))
        rows = [r for r in csv.DictReader(open(fn)) if r["name"] != "latest" and r["hours"]]
        latest = [r for r in csv.DictReader(open(fn)) if r["name"] == "latest"]
        if m and rows:
            runs[m.group(1)][int(m.group(2))] = dict(ck=rows, latest=latest[0] if latest else rows[-1])
    if not runs:
        sys.exit(f"no {out}/*_seed*/exact_scores.csv yet")

    print(f"{'run':16} {'games':>11} {'regret':>8} {'optimal':>8} {'R²':>6}   (last network)")
    for arch, seeds in runs.items():
        for s, r in sorted(seeds.items()):
            last, ck = r["latest"], r["ck"][-1]
            print(f"{arch + ' seed ' + str(s):16} {int(ck['games']):11,d} {float(last['regret']):8.4f} {100 * float(last['optimal']):7.1f}% {float(last['r2']):6.3f}")
    print(f"\n{'mean ± s.e.':16} {'regret':>18} {'optimal':>16} {'R²':>16}")
    for arch, seeds in runs.items():
        a = np.array([[float(r["latest"][k]) for k in ("regret", "optimal", "r2")] for r in seeds.values()])
        se = a.std(0, ddof=1) / len(a) ** 0.5 if len(a) > 1 else np.zeros(3)
        print(f"{arch + f' ({len(a)} seeds)':16} {a[0:, 0].mean():9.4f} ± {se[0]:.4f} {100 * a[:, 1].mean():8.1f} ± {100 * se[1]:.1f}% {a[:, 2].mean():8.3f} ± {se[2]:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#2a6fdb", "#e0782b", "#3a9e5c", "#c3423f", "#8a5cc2"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, xk, xl in ((0, "hours", "training time (hours)"), (1, "games", "self-play games")):
        for col, (k, lab) in enumerate((("regret", "regret per decision (TD, lower is better)"), ("optimal", "optimal choices"), ("r2", "R² of exact values"))):
            ax = axes[row, col]
            for i, (arch, seeds) in enumerate(runs.items()):
                for j, r in enumerate(seeds.values()):
                    x = [float(c[xk]) for c in r["ck"]]
                    y = [float(c[k]) * (100 if k == "optimal" else 1) for c in r["ck"]]
                    ax.plot(x, y, color=cols[i % len(cols)], lw=2, alpha=0.85, marker="o", ms=3, label=arch if j == 0 else None)
            ax.set_xlabel(xl)
            ax.set_ylabel(lab if k != "optimal" else "optimal choices (%)")
            ax.grid(color="#e3e3e3")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if k == "regret":
                ax.set_ylim(0, None)
            if row == 0 and col == 0:
                ax.legend(frameon=False)
    fig.suptitle(f"{os.path.basename(os.path.normpath(out))}: network alone vs the exact solution (one line per seed)")
    fig.tight_layout()
    fig.savefig(f"{out}/ds_mini.pdf")
    print(f"\n-> {out}/ds_mini.pdf")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/ds_mini")
