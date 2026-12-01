#!/usr/bin/env python3
"""Draw the network's input for one real position: the board, the bit planes (74 in BB2016, 266 in BB2025), and the
56 game-level bits. Input from `blood_bowl_rl planes-figure` (make bitplanes).

    python scripts/bitplanes.py docs/bitplanes.json            # -> docs/bitplanes.pdf and .png

The PNG is for the README (GitHub cannot show a PDF inline); every other figure is a PDF.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

MINE, THEIRS, BALL, GLOBAL = "#c0392b", "#2c5aa0", "#d4a017", "#2f7d4a"
OFF = "#eef0ec"
# planes that are not skills (by name, after "mine: " / "theirs: ")
STATIC = {"standing", "prone", "stunned", "can still act", "distracted", "rooted", "chomped", "eye-gouged"}
STATIC_PREFIX = ("MA ", "ST ", "AG ", "AV ", "PA ", "tackle zones")
ROLE = {"Blitzer": "B", "Thrower": "T", "Catcher": "C", "Lineman": "L"}


def draw(spec, out_base):
    w, h, nsq = spec["w"], spec["h"], spec["nsq"]
    names, gnames = spec["planes"], spec["globals"]
    bits = set(spec["bits"])
    n_planes = len(names)
    side = (n_planes - 2) // 2  # planes per team (36 in BB2016, 132 in BB2025)

    def used(k):
        return any(k * nsq + s in bits for s in range(nsq))

    # BB2025 has a plane per skill (94): show the skill planes set in this position, list the rest
    skill = [k for k in range(side) if names[k].split(": ", 1)[-1] not in STATIC and not names[k].split(": ", 1)[-1].startswith(STATIC_PREFIX)]
    if side > 40:
        keep = [k for k in range(side) if k not in skill or used(k) or used(side + k)]
    else:
        keep = list(range(side))
    hidden = side - len(keep)
    mine = keep
    theirs = [side + k for k in keep] + [2 * side, 2 * side + 1]

    cols = 12
    rows_mine = -(-len(mine) // cols)
    rows_theirs = -(-len(theirs) // cols)
    fig = plt.figure(figsize=(17, 8.5 + 1.25 * (rows_mine + rows_theirs)))
    gs = GridSpec(4 + rows_mine + rows_theirs, cols, figure=fig,
                  height_ratios=[5.2, 0.35] + [1] * rows_mine + [0.35] + [1] * rows_theirs + [2.2], hspace=0.55, wspace=0.12)

    # ---- the board
    ax = fig.add_subplot(gs[0, 1:11])
    board = np.zeros((h, w))
    ax.imshow(board, cmap=ListedColormap(["#4f8f58"]), extent=(-0.5, w - 0.5, h - 0.5, -0.5))
    for x in range(w + 1):
        ax.axvline(x - 0.5, color="#5f9f68", lw=0.5)
    for y in range(h + 1):
        ax.axhline(y - 0.5, color="#5f9f68", lw=0.5)
    ax.axvline(12.5, color="white", lw=2)
    for y in (3.5, 10.5):
        ax.axhline(y, color="white", lw=0.8)
    for x in (0.5, w - 1.5):
        ax.axvline(x, color="white", lw=0.8)
    for p in spec["players"]:
        col = MINE if p["mine"] else THEIRS
        down = p["status"] != "Standing"
        ax.add_patch(plt.Circle((p["x"], p["y"]), 0.42, color=col, alpha=0.45 if down else 1.0, ec="white", lw=1.2))
        ax.text(p["x"], p["y"], ROLE.get(p["position"], p["position"][:1]), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if p["ball"]:
            ax.add_patch(plt.Circle((p["x"] + 0.3, p["y"] - 0.3), 0.2, color=BALL, ec="black", lw=0.6))
    if spec.get("ball_loose"):
        b = spec["ball_loose"]
        ax.add_patch(plt.Circle((b["x"], b["y"]), 0.25, color=BALL, ec="black", lw=0.8))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"A {spec['ruleset']} position from a stock-vs-stock game, as the network sees it: from the side to move "
                 f"(red; blue = opponents; faded = down; gold = ball)\nhalf {spec['half']}, turn {spec['turn']}, score {spec['score'][0]}-{spec['score'][1]}:  "
                 f"{len(bits)} of {n_planes * nsq + len(gnames):,} inputs are 1. The network never sees which team or race a player is: only these planes.",
                 fontsize=11, loc="left")

    def plane_panel(r, c, k, color):
        a = fig.add_subplot(gs[r, c])
        img = np.zeros((h, w))
        for s in range(nsq):
            if k * nsq + s in bits:
                y, x = divmod(s, w)
                if y < h:
                    img[y, x] = 1
        a.imshow(img, cmap=ListedColormap([OFF, color]), vmin=0, vmax=1, interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("#bbbbbb")
            sp.set_linewidth(0.5)
        label = names[k].split(": ", 1)[-1]
        a.set_title(label, fontsize=7.5, pad=2)

    def header(r, text, color):
        a = fig.add_subplot(gs[r, :])
        a.axis("off")
        a.text(0, 0.2, text, fontsize=12, fontweight="bold", color=color, transform=a.transAxes)

    note = f" — {len(keep)} shown; the {hidden} skill planes nobody on the pitch has are all 0" if hidden else ""
    header(1, f"My players ({side} planes): state, stat thresholds, skills, tackle zones they stand in{note}", MINE)
    for i, k in enumerate(mine):
        plane_panel(2 + i // cols, i % cols, k, MINE)
    header(2 + rows_mine, f"Their players ({side} planes)   ·   the ball (last 2 planes, gold)", THEIRS)
    for i, k in enumerate(theirs):
        plane_panel(3 + rows_mine + i // cols, i % cols, k, THEIRS if k < 2 * side else BALL)
    # ---- the game-level bits
    ax = fig.add_subplot(gs[3 + rows_mine + rows_theirs, :])
    ax.axis("off")
    g0 = n_planes * nsq
    per = 14
    nrow = -(-len(gnames) // per)
    for i, n in enumerate(gnames):
        on = (g0 + i) in bits
        r, c = divmod(i, per)
        x, y = c / per, 1 - (r + 1) / nrow
        ax.add_patch(plt.Rectangle((x + 0.004, y + 0.42 / nrow), 1 / per - 0.008, 0.45 / nrow, transform=ax.transAxes,
                                   color=GLOBAL if on else OFF, ec="#999999", lw=0.4))
        ax.text(x + 0.5 / per, y + 0.2 / nrow, n, transform=ax.transAxes, fontsize=7, ha="center", va="center",
                color="black" if on else "#888888", fontweight="bold" if on else "normal")
    ax.text(0, 1.04, "Game-level bits (56): turn, half, score difference, re-rolls, actions used, ball, weather", fontsize=12,
            fontweight="bold", color=GLOBAL, transform=ax.transAxes)
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    fig.savefig(out_base + ".png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "docs/bitplanes.json"
    out = os.path.splitext(src)[0]
    draw(json.load(open(src)), out)
    print(f"-> {out}.pdf, {out}.png")


if __name__ == "__main__":
    main()
