#!/usr/bin/env python3
"""Draw a chart saved as JSON by the Rust code (src/plot.rs) into a PDF.

    python scripts/plot.py outputs/run/checkpoints/elo.json            # -> elo.pdf next to it
    python scripts/plot.py chart.json out.pdf

JSON: {"title", "xlabel", "ylabel", "logx", "logy",
       "series": [{"name", "x": [...], "y": [...], "err": [...] (optional), "line": true}],
       "refs":   [{"name", "y"}]}           # horizontal reference lines
Every chart in the project is drawn by this script; re-run it on any .json to redraw.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def draw(spec, out):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, s in enumerate(spec.get("series", [])):
        x, y = s["x"], s["y"]
        style = "-o" if s.get("line", True) else "o"
        if s.get("err"):
            ax.errorbar(x, y, yerr=s["err"], fmt=style, ms=4, lw=1.6, capsize=3, label=s["name"])
        else:
            ax.plot(x, y, style, ms=4, lw=1.6, label=s["name"])
    for j, r in enumerate(spec.get("refs", [])):
        ax.axhline(r["y"], ls=(0, (6, 4)), lw=1.3, color=["#333333", "#888888", "#bbbbbb"][j % 3],
                   label=f"{r['name']} ({r['y']:.4g})")
    if spec.get("logx"):
        ax.set_xscale("log", base=2)
    if spec.get("logy"):
        ax.set_yscale("log")
    ax.set_title(spec.get("title", ""), fontsize=12, loc="left")
    ax.set_xlabel(spec.get("xlabel", ""))
    ax.set_ylabel(spec.get("ylabel", ""))
    ax.grid(True, alpha=0.3)
    if spec.get("series") or spec.get("refs"):
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".pdf"
    draw(json.load(open(src)), out)


if __name__ == "__main__":
    main()
