#!/usr/bin/env python3
"""Background evaluation of a BB2016 training run inside botbowl, against botbowl's scripted bot
and/or Drefsante (Bot Bowl IV and V winner).

    python3 bridge/watch.py outputs/bb2016 [--opp scripted,drefsante] [--games 100] [--procs 4] [--all]

`train-auto` starts this itself (`--bbbot-games`, `--bbbot-procs`, `--bbbot-opps`), at low
priority, so training never waits for it. It can also run next to a run that is already going
(`make bbbot RUN=... OPP=drefsante ALL=1`): the results files are per opponent, so it and the
run's own watcher do not get in each other's way.

It follows `<run>/checkpoints/index.csv`. For each opponent, whenever there are checkpoints it has
not evaluated against that opponent, it takes the latest (with --all: every one, newest first) and:
  - plays `--games` games in `--procs` parallel botbowl processes, sides alternating, the same
    seeds for every checkpoint;
  - appends to <run>/bbbot/results.csv (scripted) or results_<opp>.csv and redraws
    <run>/bbbot/bbbot.pdf (+ .png): one line per opponent;
  - records one full game as <run>/bbbot/game_<ck>[_<opp>].gif (and latest[_<opp>].gif).
It exits once the run has finished (<run>/finished, or the process that started it is gone) and
everything is evaluated.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LINE = re.compile(r"W/D/L (\d+)/(\d+)/(\d+), touchdowns (\d+)-(\d+)")


def checkpoints(run):
    p = os.path.join(run, "checkpoints", "index.csv")
    if not os.path.exists(p):
        return []
    out = []
    for r in csv.DictReader(open(p)):
        if r.get("name") == "name" or not r.get("path"):
            continue
        out.append(r)
    out.sort(key=lambda r: float(r["hours"]))
    return out


def done(path):
    if not os.path.exists(path):
        return set()
    return {r["name"] for r in csv.DictReader(open(path))}


def tag_of(search):
    """File-name tag of the agent's search options: 'depth=2' -> '_depth2'."""
    return "_" + re.sub(r"[^a-z0-9]+", "", search.lower()) if search else ""


def results_path(d, opp, search=""):
    base = "results" if opp == "scripted" else f"results_{opp}"
    return os.path.join(d, base + tag_of(search) + ".csv")


def evaluate(ck, opp, args, env):
    """Play args.games games in args.procs processes; returns (W, D, L, td_for, td_against)."""
    per = [args.games // args.procs + (1 if k < args.games % args.procs else 0) for k in range(args.procs)]
    procs = []
    for k, n in enumerate(per):
        if n == 0:
            continue
        cmd = [sys.executable, os.path.join(HERE, "match.py"), "--bot", f"agent:{ck['path']}" + (f",{args.search}" if getattr(args, "search", "") else ""), "--opp", opp,
               "--games", str(n), "--seed", str(1000 + k), "--quiet"]
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    tot = [0, 0, 0, 0, 0]
    aborted = {}
    for p in procs:
        out, _ = p.communicate()
        m = None
        for line in out.splitlines():
            m = LINE.search(line) or m
            if "aborted" in line and ":" in line:
                why = line.split(":", 1)[1].strip()
                aborted[why] = aborted.get(why, 0) + 1
        if m is None:
            print(f"bbbot: a match process failed:\n{out[-1500:]}", flush=True)
            continue
        for i in range(5):
            tot[i] += int(m.group(i + 1))
    for why, k in sorted(aborted.items(), key=lambda x: -x[1])[:3]:
        print(f"bbbot: {k} game(s) vs {opp} {why}", flush=True)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--opp", default="scripted", help="opponents, comma-separated: scripted, drefsante, random")
    ap.add_argument("--all", action="store_true", help="evaluate every checkpoint, not only the latest")
    ap.add_argument("--search", default="", help="agent search options, e.g. depth=2 (its own results files and chart lines)")
    ap.add_argument("--stride", type=int, default=1, help="with --all: every Nth checkpoint, counted back from the newest")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between looks at the run")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    env = dict(os.environ)
    env.setdefault("BOTBOWL_DIR", os.path.join(ROOT, "ext", "botbowl"))
    d = os.path.join(args.run, "bbbot")
    os.makedirs(d, exist_ok=True)
    opps = [o.strip() for o in args.opp.split(",") if o.strip()]
    parent = os.getppid()
    while True:
        cks = checkpoints(args.run)
        work = []
        for opp in opps:
            seen = done(results_path(d, opp, args.search))
            todo = [c for c in cks[::-1][::max(1, args.stride)][::-1] if c["name"] not in seen]
            if not args.all:
                todo = [c for c in cks[-1:] if c["name"] not in seen]  # only the newest checkpoint
            if todo:
                work.append((opp, todo[-1]))  # newest first
        if not work:
            if os.path.exists(os.path.join(args.run, "finished")):
                print("bbbot: run finished, every checkpoint evaluated", flush=True)
                return
            if os.getppid() != parent:  # the process that started us is gone
                print("bbbot: the training process has stopped; every checkpoint evaluated", flush=True)
                return
            time.sleep(args.poll)
            continue
        played = 0
        for opp, ck in work:
            res = results_path(d, opp, args.search)
            who = opp + (f"+{args.search}" if args.search else "")
            t0 = time.time()
            w, dr, l, tf, ta = evaluate(ck, opp, args, env)
            n = w + dr + l
            played += n
            if n == 0:
                print(f"bbbot: no game against {opp} completed (is it set up? see the output above); trying again later", flush=True)
                continue
            new = not os.path.exists(res)
            with open(res, "a") as f:
                if new:
                    f.write("name,hours,training_games,opp,games,wins,draws,losses,td_for,td_against,secs\n")
                f.write(f"{ck['name']},{ck['hours']},{ck['training_games']},{who},{n},{w},{dr},{l},{tf},{ta},{time.time() - t0:.0f}\n")
            print(f"bbbot: {ck['name']} ({float(ck['hours']):.1f} h) vs {opp}: W/D/L {w}/{dr}/{l}, "
                  f"touchdowns {tf}-{ta}, score {(w + 0.5 * dr) / n:.2f} ({time.time() - t0:.0f}s)", flush=True)
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "plot_bbbot.py"), args.run], cwd=ROOT)
            latest = max(cks, key=lambda c: float(c["hours"]))
            if not args.no_gif and not args.search and ck["name"] == latest["name"]:
                record(ck, opp, d, env)
        if played == 0:
            time.sleep(max(args.poll, 300))  # nothing worked: do not spin


def record(ck, opp, d, env):
    """One full game of the checkpoint against `opp`, as a GIF."""
    num = int(re.sub(r"\D", "", ck["name"]) or 0)
    tag = "" if opp == "scripted" else f"_{opp}"
    gif = os.path.join(d, f"game_{ck['name']}{tag}.gif")
    home, away = (f"rust:agent:{ck['path']}", opp) if num % 2 == 0 else (opp, f"rust:agent:{ck['path']}")
    r = subprocess.run([sys.executable, os.path.join(HERE, "gif.py"), "--home", home, "--away", away,
                        "--seed", str(num + 1), "--scale", "0.8", "--out", gif], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(gif):
        shutil.copyfile(gif, os.path.join(d, f"latest{tag}.gif"))
        print(f"bbbot: {r.stdout.strip().splitlines()[-1]}", flush=True)
    else:
        print(f"bbbot: no GIF vs {opp}: {(r.stderr or r.stdout)[-800:]}", flush=True)


if __name__ == "__main__":
    main()
