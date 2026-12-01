#!/usr/bin/env python3
"""Score of a run's checkpoints inside botbowl, one line per opponent (scripted, Drefsante).

    python3 scripts/plot_bbbot.py outputs/bb2016      # -> outputs/bb2016/bbbot/bbbot.pdf (+ .png)

Reads <run>/bbbot/results*.csv (written by bridge/watch.py). Score = (wins + draws / 2) / games,
error bars one standard error.
"""
import csv
import glob
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_elo as P  # noqa: E402  (style and colours; sets the Agg backend)

plt = P.plt


COLOURS = {"scripted": None, "drefsante": "#c4501a", "random": "#6e7781"}
LABELS = {"scripted": "botbowl's scripted bot", "drefsante": "Drefsante (Bot Bowl IV, V winner)", "random": "random bot"}


def series(path):
    rows = [r for r in csv.DictReader(open(path)) if r["name"] != "name"]
    rows = list({r["name"]: r for r in rows}.values())  # a checkpoint evaluated twice: the later row
    rows.sort(key=lambda r: float(r["hours"]))
    pts = []
    for r in rows:
        n = int(r["games"])
        s = (int(r["wins"]) + 0.5 * int(r["draws"])) / n
        pts.append((float(r["hours"]), s, math.sqrt(max(s * (1 - s), 0.25 / n) / n),
                    (int(r["td_for"]) - int(r["td_against"])) / n, r, n))
    return pts


def main(run):
    d = os.path.join(run, "bbbot")
    files = sorted(glob.glob(os.path.join(d, "results*.csv")))
    if not files:
        print(f"no results in {d}")
        return
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    P.style(ax)
    games = set()
    for path in files:
        pts = series(path)
        if not pts:
            continue
        opp, _, search = pts[-1][4]["opp"].partition("+")  # "drefsante+depth=2": the agent searched
        col = COLOURS.get(opp) or P.ACCENT
        x, y, e = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
        games.add(pts[-1][5])
        r = pts[-1][4]
        who = f"vs {LABELS.get(opp, opp)}" + (f", agent with search ({search})" if search else "")
        # the latest result goes in the legend, not on the plot, so lines never hide it
        lab = f"{who}: {y[-1]:.2f}  (W/D/L {r['wins']}/{r['draws']}/{r['losses']}, touchdown margin {pts[-1][3]:+.2f} per game)"
        ax.errorbar(x, y, yerr=e, fmt="--s" if search else "-o", color=col, ms=5, lw=2, capsize=3,
                    mfc="white" if search else col, label=lab)
    ax.axhline(0.5, ls=(0, (6, 4)), lw=1.2, color=P.INK, label="level (0.5)")
    ax.set_ylim(0, 1)
    # games per point: the planned number (a few games can be lost to a bot crashing)
    g = max(games) if games else 0
    ax.set_title(f"BB2016 inside botbowl: score of each checkpoint (up to {g} games each, ± 1 s.e.)", loc="left", fontsize=11, color=P.INK)
    ax.set_xlabel("training time (hours)")
    ax.set_ylabel("score (win = 1, draw = 0.5)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=9, title="latest checkpoint", title_fontsize=9)
    fig.tight_layout()
    out = os.path.join(d, "bbbot.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out[:-4] + ".png", dpi=110, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/bb2016")
