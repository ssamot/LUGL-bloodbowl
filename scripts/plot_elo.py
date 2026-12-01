#!/usr/bin/env python3
"""Elo charts of a training run, drawn from the CSV files the Rust code saves.

    python scripts/plot_elo.py outputs/bb2025_auto

Reads (whatever exists):
  <run>/checkpoints/matches.csv + index.csv -> checkpoints/elo_progress.pdf (+ elo_fit.csv)
      the network against its own earlier checkpoints, stock and random (Human vs Human)
  <run>/teams/<label>/matches.csv            -> teams/elo_teams.pdf (+ elo_teams.csv)
      one network playing every team against every other (team icons from assets.zip); page 1 is the latest ranking,
      page 2 how the ranking moves from one tournament to the next

Ratings are a Bradley-Terry fit to all games at once (a draw counts half, one virtual draw
against the anchor keeps them finite), on the Elo scale; error bars are one standard error
from the Fisher information. Edit this file to change the charts: nothing needs re-running.
"""
import csv
import glob
import math
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets.zip")
_zip = None


def icon(team):
    """The team's icon (bb2025/icons/<race>.png inside assets.zip), or None."""
    global _zip
    import io
    import zipfile
    if _zip is None:
        _zip = zipfile.ZipFile(ASSETS) if os.path.exists(ASSETS) else False
    name = "bb2025/icons/" + team.lower().replace(" ", "_") + ".png"
    if not _zip or name not in _zip.namelist():
        return None
    return plt.imread(io.BytesIO(_zip.read(name)), format="png")


def put_icon(ax, team, xy, coords, zoom, xbox=0):
    img = icon(team)
    if img is None:
        return
    ab = AnnotationBbox(OffsetImage(img, zoom=zoom), xy, xycoords=coords, xybox=(xbox, 0),
                        boxcoords="offset points", frameon=False, box_alignment=(0.5, 0.5),
                        annotation_clip=False)
    ax.add_artist(ab)

K = 400 / math.log(10)
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
ACCENT = "#2f6fdb"
HIGHLIGHT = ["#2f6fdb", "#d1495b", "#2a9d8f", "#e9a23b", "#7b4fc9"]


def fit(names, results, anchor=None):
    """results: {(i, j): [score_i, games]} for i != j. Returns elo, se lists.

    anchor = index pinned at 1000 (with a virtual draw against everyone); None = mean 1000
    (a virtual draw against an average opponent for each player)."""
    n = len(names)
    w = [[0.0] * n for _ in range(n)]
    g = [[0.0] * n for _ in range(n)]
    for (i, j), (s, m) in results.items():
        w[i][j] += s
        g[i][j] += m
    virt = [0.0] * n  # virtual draws against a fixed average player (strength 1)
    for i in range(n):
        if anchor is not None and i != anchor:
            w[i][anchor] += 0.5
            w[anchor][i] += 0.5
            g[i][anchor] += 1
            g[anchor][i] += 1
        elif anchor is None:
            virt[i] = 1.0
    p = [1.0] * n
    for _ in range(5000):
        q = p[:]
        for i in range(n):
            wins = sum(w[i]) + 0.5 * virt[i]
            den = sum(g[i][j] / (p[i] + p[j]) for j in range(n) if j != i and g[i][j] > 0) + virt[i] / (p[i] + 1)
            if den > 0 and wins > 0:
                q[i] = wins / den
        if anchor is not None:
            a = q[anchor]
        else:
            a = math.exp(sum(math.log(x) for x in q) / n)
        q = [x / a for x in q]
        d = max(abs(math.log(x) - math.log(y)) for x, y in zip(q, p))
        p = q
        if d < 1e-10:
            break
    elo = [1000 + K * math.log(x) for x in p]
    # standard errors: inverse of the Fisher information (anchor removed when there is one)
    idx = [i for i in range(n) if i != anchor]
    m = len(idx)
    h = [[0.0] * m for _ in range(m)]
    for a_, i in enumerate(idx):
        h[a_][a_] += virt[i] * p[i] / (p[i] + 1) ** 2
        for j in range(n):
            if j == i or g[i][j] == 0:
                continue
            v = g[i][j] * p[i] * p[j] / (p[i] + p[j]) ** 2
            h[a_][a_] += v
            if j in idx:
                h[a_][idx.index(j)] -= v
    inv = invert(h)
    se = [0.0] * n
    for a_, i in enumerate(idx):
        se[i] = K * math.sqrt(max(inv[a_][a_], 0.0)) if inv else float("nan")
    return elo, se


def invert(a):
    n = len(a)
    a = [r[:] for r in a]
    inv = [[float(i == j) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(a[r][c]))
        if abs(a[piv][c]) < 1e-12:
            return None
        a[c], a[piv] = a[piv], a[c]
        inv[c], inv[piv] = inv[piv], inv[c]
        d = a[c][c]
        a[c] = [x / d for x in a[c]]
        inv[c] = [x / d for x in inv[c]]
        for r in range(n):
            if r != c and a[r][c] != 0:
                f = a[r][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c])]
                inv[r] = [x - f * y for x, y in zip(inv[r], inv[c])]
    return inv


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ checkpoints
def checkpoints(run):
    d = os.path.join(run, "checkpoints")
    mpath = os.path.join(d, "matches.csv")
    if not os.path.exists(mpath):
        return
    hours, tgames = {"stock": None, "random": None}, {}
    ipath = os.path.join(d, "index.csv")
    if os.path.exists(ipath):
        for r in csv.DictReader(open(ipath)):
            hours[r["name"]] = float(r["hours"])
            tgames[r["name"]] = int(r["training_games"])
    names = ["stock", "random"]
    res = {}
    for r in csv.DictReader(open(mpath)):
        if r["a"] == "a":  # header repeated by a restart
            continue
        for x in (r["a"], r["b"]):
            if x not in names:
                names.append(x)
        i, j = names.index(r["a"]), names.index(r["b"])
        n, s = int(r["games"]), int(r["wins_a"]) + 0.5 * int(r["draws"])
        res.setdefault((i, j), [0.0, 0])
        res.setdefault((j, i), [0.0, 0])
        res[(i, j)][0] += s
        res[(i, j)][1] += n
        res[(j, i)][0] += n - s
        res[(j, i)][1] += n
    elo, se = fit(names, res, anchor=0)
    with open(os.path.join(d, "elo_fit.csv"), "w") as f:
        f.write("name,hours,training_games,elo,se\n")
        for k, nm in enumerate(names):
            h = hours.get(nm)
            f.write(f"{nm},{'' if h is None else f'{h:.3f}'},{tgames.get(nm, '')},{elo[k]:.1f},{se[k]:.1f}\n")
    ck = [k for k, nm in enumerate(names) if nm.startswith("ck_") and hours.get(nm) is not None]
    ck.sort(key=lambda k: hours[names[k]])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    style(ax)
    x = [hours[names[k]] for k in ck]
    ax.errorbar(x, [elo[k] for k in ck], yerr=[se[k] for k in ck], fmt="-o", color=ACCENT, ms=5, lw=2,
                capsize=3, label="checkpoints (± 1 s.e.)")
    ax.axhline(elo[0], ls=(0, (6, 4)), lw=1.2, color=INK, label="stock bot (1000)")
    ax.axhline(elo[1], ls=(0, (2, 3)), lw=1.2, color=MUTED, label=f"random bot ({elo[1]:.0f})")
    ax.set_title("Elo of the hourly checkpoints (Human vs Human)", loc="left", fontsize=12, color=INK)
    ax.set_xlabel("training time (hours)")
    ax.set_ylabel("Elo (stock bot = 1000)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    out = os.path.join(d, "elo_progress.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(os.path.join(d, "elo_progress.png"), dpi=110, bbox_inches="tight", pad_inches=0.15)  # for the README
    plt.close(fig)
    print(out)


# ------------------------------------------------------------------ teams
def label_hours(label):
    m = re.match(r"^([\d.]+)h$", label)
    return float(m.group(1)) if m else None


def teams(run):
    d = os.path.join(run, "teams")
    dirs = [p for p in glob.glob(os.path.join(d, "*", "matches.csv"))]
    if not dirs:
        return
    rounds = []
    for p in dirs:
        label = os.path.basename(os.path.dirname(p))
        names, res, played, tds = [], {}, {}, 0
        rows = list(csv.DictReader(open(p)))
        for r in rows:
            for x in (r["home"], r["away"]):
                if x not in names:
                    names.append(x)
            i, j = names.index(r["home"]), names.index(r["away"])
            a, b = int(r["home_td"]), int(r["away_td"])
            s = 1.0 if a > b else 0.5 if a == b else 0.0
            for (u, v, t) in ((i, j, s), (j, i, 1 - s)):
                res.setdefault((u, v), [0.0, 0])
                res[(u, v)][0] += t
                res[(u, v)][1] += 1
                played[u] = played.get(u, 0) + 1
            tds += a + b
        elo, se = fit(names, res)
        score = {nm: sum(v[0] for (u, _), v in res.items() if u == k) / max(played.get(k, 1), 1) for k, nm in enumerate(names)}
        h = label_hours(label)
        rounds.append(dict(label=label, hours=h if h is not None else float("inf"), names=names, elo=elo, se=se,
                           score=score, games=len(rows), tds=tds))
    rounds.sort(key=lambda r: (r["hours"], r["label"]))
    with open(os.path.join(d, "elo_teams.csv"), "w") as f:
        f.write("label,hours,team,elo,se,score\n")
        for r in rounds:
            for k, nm in enumerate(r["names"]):
                hh = "" if r["hours"] == float("inf") else r["hours"]
                f.write(f"{r['label']},{hh},{nm},{r['elo'][k]:.1f},{r['se'][k]:.1f},{r['score'][nm]:.3f}\n")
    last = rounds[-1]
    order = sorted(range(len(last["names"])), key=lambda k: last["elo"][k])
    out = os.path.join(d, "elo_teams.pdf")
    with PdfPages(out) as pdf:
        # page 1: latest ranking
        n = len(order)
        fig, ax = plt.subplots(figsize=(8.5, 0.28 * n + 1.6))
        style(ax)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.grid(False, axis="y")
        y = list(range(n))
        ax.errorbar([last["elo"][k] for k in order], y, xerr=[last["se"][k] for k in order], fmt="o", color=ACCENT,
                    ms=6, lw=1.6, capsize=2.5)
        ax.axvline(1000, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_yticks(y)
        ax.set_yticklabels([f"{last['names'][k]}  ({last['score'][last['names'][k]]:.2f})" for k in order], fontsize=9)
        ax.tick_params(axis="y", pad=18)
        for yy, k in zip(y, order):
            put_icon(ax, last["names"][k], (0, yy), ("axes fraction", "data"), 0.13, xbox=-10)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xlabel("Elo (average team = 1000; ± 1 s.e.)")
        ax.set_title(f"BB2025 teams, one network playing both sides — after {last['label']} of training\n"
                     f"({last['games']} games, {last['tds'] / max(last['games'], 1):.2f} touchdowns per game; score in brackets)",
                     loc="left", fontsize=10.5, color=INK)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(os.path.join(d, "elo_teams.png"), dpi=110, bbox_inches="tight", pad_inches=0.15)  # for the README
        plt.close(fig)
        # page 2: the ranking over the tournaments
        if len(rounds) > 1:
            fig, ax = plt.subplots(figsize=(10, 6.5))
            style(ax)
            xs = [r["hours"] if r["hours"] != float("inf") else (rounds[-2]["hours"] + 1) for r in rounds]
            top = [last["names"][k] for k in order[::-1][:5]]
            ends = []
            for nm in last["names"]:
                ys = [r["elo"][r["names"].index(nm)] if nm in r["names"] else float("nan") for r in rounds]
                if nm in top:
                    c = HIGHLIGHT[top.index(nm)]
                    ax.plot(xs, ys, "-o", color=c, lw=2, ms=4, zorder=3)
                    ends.append([ys[-1], nm])
                else:
                    ax.plot(xs, ys, "-", color="#b8c0c8", lw=1, zorder=2)
            # end labels, pushed apart so they do not overlap
            lo, hi = ax.get_ylim()
            gap = 0.035 * (hi - lo)
            ends.sort()
            for k in range(1, len(ends)):
                ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
            for y_, nm in ends:
                put_icon(ax, nm, (xs[-1], y_), "data", 0.13, xbox=14)
                ax.annotate(nm, (xs[-1], y_), xytext=(26, 0), textcoords="offset points", va="center",
                            fontsize=9, color=INK)
            ax.axhline(1000, color=MUTED, lw=1, ls=(0, (4, 3)))
            ax.set_xlabel("training time (hours)")
            ax.set_ylabel("Elo (average team = 1000)")
            ax.set_title("Team ratings at each tournament (top five of the latest highlighted, others grey)",
                         loc="left", fontsize=11, color=INK)
            ax.margins(x=0.18)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.15)
            plt.close(fig)
    print(out)


def all_teams(run):
    """All-teams strength at each round robin (teams/<label>/versus.csv): the network against the
    stock bot and against the previous round's network, over every pair of teams with the bots
    swapping teams. Elo: the first round from its score against stock (stock = 1000), every later
    round = the round before + the gain measured head to head (a score against stock near 1
    carries no information; the head-to-head games do)."""
    d = os.path.join(run, "teams")
    rounds = []
    for p in glob.glob(os.path.join(d, "*", "versus.csv")):
        h = label_hours(os.path.basename(os.path.dirname(p)))
        if h is None:
            continue
        r = {}
        for row in csv.DictReader(open(p)):
            n = int(row["games"])
            if n:
                sc = (int(row["wins"]) + 0.5 * int(row["draws"])) / n
                r["stock" if row["opp"] == "stock" else "prev"] = (sc, math.sqrt(max(sc * (1 - sc), 0.25 / n) / n), n)
        if "stock" in r:
            rounds.append((h, r))
    if not rounds:
        return
    rounds.sort(key=lambda x: x[0])
    elo_of = lambda sc: K * math.log(min(max(sc, 0.01), 0.99) / (1 - min(max(sc, 0.01), 0.99)))
    dse = lambda sc, se: K * se / max(min(max(sc, 0.01), 0.99) * (1 - min(max(sc, 0.01), 0.99)), 1e-6)
    xs, elo, err, stock = [], [], [], []
    for k, (h, r) in enumerate(rounds):
        s0, e0, _ = r["stock"]
        if k == 0 or "prev" not in r:
            e, v = 1000 + elo_of(s0), dse(s0, e0) ** 2
        else:
            sp, ep, _ = r["prev"]
            e, v = elo[-1] + elo_of(sp), err[-1] ** 2 + dse(sp, ep) ** 2
        xs.append(h); elo.append(e); err.append(math.sqrt(v)); stock.append((s0, e0))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True, height_ratios=[3, 2])
    for ax in (a1, a2):
        style(ax)
    a1.errorbar(xs, elo, yerr=err, fmt="-o", color=ACCENT, ms=5, lw=2, capsize=3, label="network, all teams (± 1 s.e., accumulated)")
    a1.axhline(1000, ls=(0, (6, 4)), lw=1.2, color=INK, label="stock bot (1000)")
    a1.annotate(f"{elo[-1]:.0f}", (xs[-1], elo[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    a1.set_ylabel("Elo (stock bot = 1000)")
    a1.set_title("BB2025, all teams: strength of the network at each round robin\n(every pair of teams, the two bots swapping teams)", loc="left", fontsize=11, color=INK)
    a1.legend(frameon=False, loc="upper left")
    a2.errorbar(xs, [s[0] for s in stock], yerr=[s[1] for s in stock], fmt="-o", color=ACCENT, ms=5, lw=2, capsize=3)
    a2.axhline(0.5, ls=(0, (6, 4)), lw=1.2, color=INK)
    a2.set_ylim(0, 1)
    a2.set_ylabel("score against the stock bot")
    a2.set_xlabel("training time (hours)")
    a1.margins(x=0.08)
    fig.tight_layout()
    out = os.path.join(d, "elo_all_teams.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out[:-4] + ".png", dpi=110, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    with open(os.path.join(d, "elo_all_teams.csv"), "w") as f:
        f.write("hours,elo,se,score_vs_stock\n")
        for x, e, se, s0 in zip(xs, elo, err, stock):
            f.write(f"{x},{e:.1f},{se:.1f},{s0[0]:.4f}\n")
    print(out)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = sys.argv[1]
    checkpoints(run)
    teams(run)
    all_teams(run)


if __name__ == "__main__":
    main()
