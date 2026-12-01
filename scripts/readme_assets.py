#!/usr/bin/env python3
"""Copy the latest results of the two default runs into docs/readme/ for the README.

    python3 scripts/readme_assets.py outputs/bb2016 outputs/bb2025      (make readme)

BB2016: the Elo chart of the checkpoints, the score against botbowl's scripted bot, and the
latest recorded game against it. BB2025: the team ranking of the latest round robin and its two
recorded games (the top two teams, and the biggest upset). Charts are redrawn from the runs' CSV
files first. Missing pieces are skipped with a note.
"""
import glob
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "docs", "readme")


def put(src, name):
    if src and os.path.exists(src):
        shutil.copyfile(src, os.path.join(OUT, name))
        print(f"{src} -> docs/readme/{name}")
    else:
        print(f"(none: {src or name})")


def poster(name):
    """A still of a GIF (a frame from the middle of the game), shown in the README with a link to
    the GIF, so the page loads fast."""
    gif = os.path.join(OUT, name + ".gif")
    if not os.path.exists(gif):
        return
    from PIL import Image
    im = Image.open(gif)
    im.seek(int(im.n_frames * 0.45))
    im.convert("RGB").save(os.path.join(OUT, name + ".png"), optimize=True)
    print(f"docs/readme/{name}.png (still of {name}.gif)")


def hours(label):
    m = re.match(r"^([\d.]+)h$", label)
    return float(m.group(1)) if m else -1.0


def main(r16, r25):
    os.makedirs(OUT, exist_ok=True)
    for run in (r16, r25):
        if os.path.isdir(run):
            subprocess.run([sys.executable, os.path.join(HERE, "plot_elo.py"), run], cwd=ROOT)
    if os.path.isdir(r16):
        subprocess.run([sys.executable, os.path.join(HERE, "plot_bbbot.py"), r16], cwd=ROOT)
    put(os.path.join(r16, "checkpoints", "elo_progress.png"), "bb2016_elo.png")
    put(os.path.join(r16, "bbbot", "bbbot.png"), "bb2016_vs_scripted.png")
    put(os.path.join(r16, "bbbot", "latest_drefsante.gif"), "bb2016_vs_drefsante.gif")
    put(os.path.join(r25, "checkpoints", "elo_progress.png"), "bb2025_elo.png")
    put(os.path.join(r25, "teams", "elo_teams.png"), "bb2025_teams.png")
    # the all-teams curve needs two rounds to be a curve (one round is a number, in the README text)
    at = os.path.join(r25, "teams", "elo_all_teams.csv")
    if os.path.exists(at) and len(open(at).read().strip().splitlines()) >= 3:
        put(os.path.join(r25, "teams", "elo_all_teams.png"), "bb2025_all_teams.png")
    rounds = sorted((d for d in glob.glob(os.path.join(r25, "teams", "*")) if os.path.isdir(d)), key=lambda d: hours(os.path.basename(d)))
    last = rounds[-1] if rounds else None
    put(last and os.path.join(last, "top_match.gif"), "bb2025_top_match.gif")
    put(last and os.path.join(last, "upset.gif"), "bb2025_upset.gif")
    for g in ("bb2016_vs_drefsante", "bb2025_top_match", "bb2025_upset"):
        poster(g)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/bb2016", sys.argv[2] if len(sys.argv) > 2 else "outputs/bb2025")
