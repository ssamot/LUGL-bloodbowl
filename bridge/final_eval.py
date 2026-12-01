#!/usr/bin/env python3
"""Final evaluation of a BB2016 run inside botbowl: one network (by default the run's latest.net,
the newest weights, newer than the last hourly checkpoint) against scripted and Drefsante.

    python3 bridge/final_eval.py outputs/bb2016 [--model F.net] [--games 200] [--opp scripted,drefsante] [--procs 4]
    make final-eval RUN=outputs/bb2016 [GAMES=200]

Writes <run>/final/results.csv (one row per opponent), summary.txt, and one recorded game
against each opponent (game_final.gif vs scripted, game_final_<opp>.gif otherwise). Run it after training has stopped (Ctrl-C), so the
whole machine is free; it takes about games x 10 s / procs per opponent.
"""
import argparse
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import watch  # noqa: E402

ROOT = watch.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model", default=None, help="default: <run>/latest.net")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--opp", default="scripted,drefsante")
    ap.add_argument("--procs", type=int, default=max(1, min(32, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    model = args.model or os.path.join(args.run, "latest.net")
    if not os.path.exists(model):
        sys.exit(f"no {model}: give --model (e.g. the last checkpoint in {args.run}/checkpoints/)")
    d = os.path.join(args.run, "final")
    os.makedirs(d, exist_ok=True)
    # keep a copy: latest.net changes if training is started again
    kept = os.path.join(d, "model.net")
    if os.path.abspath(model) != os.path.abspath(kept):
        shutil.copyfile(model, kept)
    ck = {"name": "final", "path": os.path.relpath(kept, ROOT), "hours": "0", "training_games": "0"}
    env = dict(os.environ)
    env.setdefault("BOTBOWL_DIR", os.path.join(ROOT, "ext", "botbowl"))
    res = os.path.join(d, "results.csv")
    lines = []
    with open(res, "w") as f:
        f.write("model,opp,games,wins,draws,losses,td_for,td_against,score,se,secs\n")
    for opp in [o.strip() for o in args.opp.split(",") if o.strip()]:
        t0 = time.time()
        print(f"final: {model} vs {opp}, {args.games} games in {args.procs} processes ...", flush=True)
        w, dr, l, tf, ta = watch.evaluate(ck, opp, args, env)
        n = w + dr + l
        if n == 0:
            lines.append(f"{opp}: no games completed (is it set up? make drefsante)")
            print(lines[-1], flush=True)
            continue
        s = (w + 0.5 * dr) / n
        se = math.sqrt(s * (1 - s) / n)
        secs = time.time() - t0
        with open(res, "a") as f:
            f.write(f"{model},{opp},{n},{w},{dr},{l},{tf},{ta},{s:.4f},{se:.4f},{secs:.0f}\n")
        lines.append(f"{opp:>10}: {n} games, W/D/L {w}/{dr}/{l}, touchdowns {tf}-{ta} ({(tf - ta) / n:+.2f}/game), "
                     f"score {s:.3f} +- {se:.3f} ({secs / 60:.0f} min)")
        print(lines[-1], flush=True)
        if not args.no_gif:
            watch.record(ck, opp, d, env)
    for g in ("latest.gif", "latest_drefsante.gif"):  # watch.record's copies; the game_*.gif are kept
        if os.path.exists(os.path.join(d, g)):
            os.remove(os.path.join(d, g))
    with open(os.path.join(d, "summary.txt"), "w") as f:
        f.write(f"{model} inside botbowl (BB2016, Human vs Human)\n" + "\n".join(lines) + "\n")
    print(f"-> {d}/summary.txt, results.csv")


if __name__ == "__main__":
    main()
