#!/usr/bin/env python3
"""Play our bot (via the bridge) against a botbowl bot under the Bot Bowl rules (BB2016).

    python3 bridge/match.py --bot stock --opp scripted --games 20
    python3 bridge/match.py --bot agent:models/bb2016.net --opp random --games 20

--opp: random (botbowl's random bot), scripted (botbowl's example scripted bot, from the botbowl
repository's examples/), or rust:SPEC (another of our bots, e.g. rust:random, through the bridge).
"""
import argparse
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def headless_tk():
    # botbowl imports tkinter for an optional renderer; stub it on machines without it
    try:
        import tkinter  # noqa: F401
    except ImportError:
        tk = types.ModuleType("tkinter")
        for n in ("Tk", "Canvas", "Label", "Frame", "PhotoImage"):
            setattr(tk, n, type(n, (), {}))
        sys.modules["tkinter"] = tk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", default="stock", help="first bot: ours (stock, agent:path/to/model.net) or a botbowl bot (scripted, random, drefsante)")
    ap.add_argument("--opp", default="scripted", help="random, scripted, drefsante or rust:SPEC")
    ap.add_argument("--drefsante-dir", default=None, help="Drefsante release folder (default ext/drefsante; see bridge/drefsante.py)")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bin", default=os.path.join(ROOT, "target", "release", "blood_bowl_rl"))
    ap.add_argument("--botbowl-dir", default=os.environ.get("BOTBOWL_DIR", os.path.join(ROOT, "ext", "botbowl")),
                    help="botbowl repository (for examples/scripted_bot_example.py)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="compare what botbowl does after each of our activations with our engine's predicted outcomes")
    args = ap.parse_args()
    args.botbowl_dir = os.path.abspath(args.botbowl_dir)  # drefsante.load changes the working directory

    headless_tk()
    sys.path.insert(0, args.botbowl_dir)
    import botbowl
    sys.path.insert(0, HERE)
    from bbbridge import RustBot, check_report

    # botbowl's own bots may play either side (e.g. --bot scripted --opp drefsante)
    BB = ("scripted", "random", "drefsante")
    names = {}
    for spec in sorted({args.bot, args.opp} & set(BB), key=lambda b: b == "drefsante"):
        if spec == "scripted":
            sys.path.insert(0, os.path.join(args.botbowl_dir, "examples"))
            import scripted_bot_example  # noqa: F401  (registers 'scripted')
            names[spec] = "scripted"
        elif spec == "random":
            names[spec] = "random"
        else:
            import drefsante
            try:
                names[spec] = drefsante.load(botbowl, args.drefsante_dir)
            except drefsante.SetupError as e:
                sys.exit(f"drefsante is not ready: {e}")
    opp_name = names.get(args.opp, args.opp)

    config = botbowl.load_config("bot-bowl")
    config.competition_mode = False
    config.pathfinding_enabled = True
    config.fast_mode = True
    ruleset = botbowl.load_rule_set(config.ruleset, all_rules=False)
    arena = botbowl.load_arena(config.arena)

    ours_bb = args.bot in BB
    ours = None if ours_bb else RustBot("ours", args.bin, args.bot, workdir=ROOT, seed=args.seed, check=args.check)
    rust_opp = None
    res = {"W": 0, "D": 0, "L": 0, "td_for": 0, "td_against": 0}
    t0 = time.time()
    for g in range(args.games):
        if args.opp.startswith("rust:"):
            rust_opp = rust_opp or RustBot("opp", args.bin, args.opp[5:], workdir=ROOT, seed=args.seed + 7)
            opp = rust_opp
        else:
            opp = botbowl.make_bot(opp_name)
        home_is_ours = g % 2 == 0
        me = botbowl.make_bot(names[args.bot]) if ours_bb else ours
        home_agent, away_agent = (me, opp) if home_is_ours else (opp, me)
        home = botbowl.load_team_by_filename("human", ruleset)
        away = botbowl.load_team_by_filename("human", ruleset)
        game = botbowl.Game(args.seed * 1000 + g, home, away, home_agent, away_agent, config, arena=arena, ruleset=ruleset)
        game.config.fast_mode = True
        try:
            game.init()
        except Exception as e:  # noqa: BLE001  (a bot crashed: e.g. Drefsante on some Quick Snap kick-offs)
            res["aborted"] = res.get("aborted", 0) + 1
            print(f"game {g + 1:>3}: aborted, {type(e).__name__}: {e} (not counted)", flush=True)
            continue
        sh, sa = game.state.home_team.state.score, game.state.away_team.state.score
        mine, theirs = (sh, sa) if home_is_ours else (sa, sh)
        res["td_for"] += mine
        res["td_against"] += theirs
        res["W" if mine > theirs else "D" if mine == theirs else "L"] += 1
        if not args.quiet:
            print(f"game {g + 1:>3}: ours {'home' if home_is_ours else 'away'}  {mine}-{theirs}   "
                  f"W/D/L {res['W']}/{res['D']}/{res['L']}  ({time.time() - t0:.0f}s)", flush=True)
    n = max(1, args.games - res.get("aborted", 0))
    print(f"{args.bot} vs {args.opp}: {n} games" + (f" ({res['aborted']} aborted)" if res.get("aborted") else "") + f", W/D/L {res['W']}/{res['D']}/{res['L']}, "
          f"touchdowns {res['td_for']}-{res['td_against']}, win rate {(res['W'] + 0.5 * res['D']) / n:.2f}, "
          f"{(time.time() - t0) / n:.1f}s/game" + (f" | bridge: {ours.stats}" if ours else ""))
    if args.check:
        print(check_report(ours.checks, os.path.join(ROOT, "outputs", f"bridge_check_{args.seed}.jsonl")))
    if ours:
        ours.close()
    if rust_opp:
        rust_opp.close()


if __name__ == "__main__":
    main()
