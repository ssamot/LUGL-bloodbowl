#!/usr/bin/env python3
"""Record one full botbowl game as an animated GIF.

    python bridge/gif.py --home scripted --away rust:stock --out outputs/game.gif
    python bridge/gif.py --home rust:agent:models/check.net --away scripted --seed 3

    python bridge/gif.py --film game.json --out game.gif     # a game from our engine (any ruleset)

Bots: scripted (botbowl's example scripted bot), drefsante (see bridge/drefsante.py), random, or
rust:SPEC for any of our Rust bots (rust:stock, rust:agent:FILE.net). --film draws the frames
that `blood_bowl_rl film` (or team-elo) wrote, one per action, instead of playing in botbowl. A frame is drawn every
time the board changes (each square of a move, each block, each bounce); touchdowns, turnovers
and turn changes are held longer. `--half 1` records only the first half (a smaller file).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from match import headless_tk  # noqa: E402

CELL = 22
TOP = 44
BOTTOM = 26
W, H = 26, 15
GRASS = [(58, 125, 68), (52, 115, 62)]
LINE = (225, 232, 225)
TEAM = [(190, 40, 40), (40, 80, 190)]  # home red, away blue
LIGHT = [(240, 170, 170), (170, 190, 245)]
BALL = (250, 205, 40)
TEXT = (245, 245, 245)
BG = (24, 28, 26)

ROLE_LETTER = {"Blitzer": "B", "Thrower": "T", "Catcher": "C", "Lineman": "L", "Ogre": "O"}

# botbowl outcomes worth a caption
EVENTS = {
    "TOUCHDOWN": "TOUCHDOWN!", "TURNOVER": "turnover", "KNOCKED_DOWN": "knocked down",
    "CASUALTY": "casualty", "KNOCKED_OUT": "knocked out", "STUNNED": "stunned",
    "FAILED_DODGE": "failed dodge", "FAILED_GFI": "failed going for it", "FAILED_PICKUP": "failed pick-up",
    "SUCCESSFUL_PICKUP": "picked up the ball", "FAILED_CATCH": "failed catch", "SUCCESSFUL_CATCH": "caught the ball",
    "INTERCEPTION": "interception", "PASS_ACCURATE": "accurate pass", "PASS_INACCURATE": "inaccurate pass",
    "PASS_FUMBLE": "fumble", "HAND_OFF": "hand-off", "PUSHED_INTO_CROWD": "pushed into the crowd",
    "THROW_IN": "throw-in", "TOUCHBACK": "touchback", "KICKOFF_BLITZ": "kick-off: blitz",
    "KICKOFF_QUICK_SNAP": "kick-off: quick snap", "KICKOFF_HIGH_KICK": "kick-off: high kick",
    "KICKOFF_PITCH_INVASION": "kick-off: pitch invasion", "KICKOFF_THROW_A_ROCK": "kick-off: throw a rock",
    "KICKOFF_CHEERING_FANS": "kick-off: cheering fans", "KICKOFF_BRILLIANT_COACHING": "kick-off: brilliant coaching",
    "KICKOFF_CHANGING_WHEATHER": "kick-off: changing weather", "KICKOFF_PERFECT_DEFENSE": "kick-off: perfect defence",
    "KICKOFF_GET_THE_REF": "kick-off: get the ref", "KICKOFF_RIOT": "kick-off: riot",
    "END_OF_FIRST_HALF": "end of the first half", "END_OF_GAME_WINNER": "end of the game", "END_OF_GAME_DRAW": "end of the game",
}
HOLD = {"TOUCHDOWN": 2500, "END_OF_FIRST_HALF": 1500, "END_OF_GAME_WINNER": 3000, "END_OF_GAME_DRAW": 3000,
        "TURNOVER": 700, "CASUALTY": 600, "INTERCEPTION": 900}


class Recorder:
    """Wraps a botbowl agent and records the board before each of its actions."""

    def __init__(self, inner, rec):
        self.inner, self.rec = inner, rec
        self.name = inner.name

    def __getattr__(self, k):  # human, agent_id, ... from the wrapped agent
        return getattr(self.inner, k)

    def new_game(self, game, team):
        self.inner.new_game(game, team)

    def act(self, game):
        self.rec.capture(game)
        return self.inner.act(game)

    def end_game(self, game):
        self.rec.capture(game, final=True)
        self.inner.end_game(game)


class Film:
    def __init__(self, names, half_limit):
        self.frames = []  # (state dict, caption, hold ms)
        self.names = names
        self.nrep = 0
        self.last_sig = None
        self.half_limit = half_limit
        self.done = False

    def capture(self, game, final=False):
        if self.done:
            return
        st = game.state
        if self.half_limit and st.half > self.half_limit:
            self.done = True
            return
        reps = st.reports[self.nrep:]
        self.nrep = len(st.reports)
        events = [r.outcome_type.name for r in reps if r.outcome_type.name in EVENTS]
        players = []
        for t, team in enumerate((st.home_team, st.away_team)):
            for p in team.players:
                if p.position is None:
                    continue
                players.append((t, p.position.x - 1, p.position.y - 1, p.state.up, p.state.stunned,
                                ROLE_LETTER.get(p.role.name, p.role.name[:1]), p.nr, p.state.used))
        ball = None
        for b in st.pitch.balls:
            if b.position is not None and b.on_ground or (b.position is not None and b.is_carried):
                ball = (b.position.x - 1, b.position.y - 1, b.is_carried)
        sig = (tuple(players), ball, st.home_team.state.score, st.away_team.state.score)
        if sig == self.last_sig and not events and not final:
            return
        self.last_sig = sig
        active = None
        tp = None
        for proc in reversed(st.stack.items):
            if type(proc).__name__ == "Turn":
                tp = proc
                break
        if tp is not None:
            active = 0 if tp.team == st.home_team else 1
        info = {
            "players": players, "ball": ball, "score": (st.home_team.state.score, st.away_team.state.score),
            "half": st.half, "turns": (st.home_team.state.turn, st.away_team.state.turn), "active": active,
            "rerolls": (st.home_team.state.rerolls, st.away_team.state.rerolls),
            "weather": st.weather.name.replace("_", " ").lower() if st.weather is not None else "",
        }
        caption = ", ".join(dict.fromkeys(EVENTS[e] for e in events))
        hold = max([HOLD.get(e, 0) for e in events] + [110])
        if final:
            hold = 4000
        self.frames.append((info, caption, hold))


def render(film, out, scale=1.0):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
        small = ImageFont.truetype("DejaVuSans-Bold.ttf", 10)
        big = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = small = big = ImageFont.load_default()
    pw, ph = W * CELL, H * CELL
    base = Image.new("RGB", (pw, TOP + ph + BOTTOM), BG)
    d = ImageDraw.Draw(base)
    for x in range(W):
        for y in range(H):
            col = GRASS[(x + y) % 2]
            if x == 0 or x == W - 1:
                col = tuple(int(c * 0.8) for c in col)  # end zones
            d.rectangle([x * CELL, TOP + y * CELL, (x + 1) * CELL - 1, TOP + (y + 1) * CELL - 1], fill=col)
    mid = W // 2 * CELL
    d.line([mid, TOP, mid, TOP + ph], fill=LINE, width=2)
    for yy in (4, 11):  # wide zones
        d.line([0, TOP + yy * CELL, pw, TOP + yy * CELL], fill=LINE, width=1)
    for xx in (1, W - 1):
        d.line([xx * CELL, TOP, xx * CELL, TOP + ph], fill=LINE, width=1)

    images, durations = [], []
    last_caption, age = "", 0
    for info, caption, hold in film.frames:
        im = base.copy()
        d = ImageDraw.Draw(im)
        # header
        sh, sa = info["score"]
        hdr = f"{film.names[0]}  {sh} - {sa}  {film.names[1]}"
        d.text((pw // 2, 13), hdr, fill=TEXT, font=big, anchor="mm")
        d.ellipse([8, 7, 20, 19], fill=TEAM[0])
        d.ellipse([pw - 20, 7, pw - 8, 19], fill=TEAM[1])
        th, ta = info["turns"]
        act = info["active"]
        sub = f"half {info['half']}  |  turn {th if act == 0 else ta if act == 1 else max(th, ta)}"
        if act is not None:
            sub += f"  |  {'home' if act == 0 else 'away'} to move"
        sub += f"  |  re-rolls {info['rerolls'][0]}-{info['rerolls'][1]}"
        if info["weather"]:
            sub += f"  |  {info['weather']}"
        d.text((pw // 2, 33), sub, fill=(190, 200, 190), font=small, anchor="mm")
        if act is not None:
            d.rectangle([0, TOP - 3, pw, TOP - 1], fill=TEAM[act])
        # players
        for (t, x, y, up, stunned, letter, nr, used) in info["players"]:
            cx, cy = x * CELL + CELL // 2, TOP + y * CELL + CELL // 2
            r = CELL // 2 - 2
            if up:
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=TEAM[t], outline=(255, 255, 255) if not used else (120, 120, 120), width=2)
                d.text((cx, cy), letter, fill=(255, 255, 255), font=font, anchor="mm")
            else:
                # down: a flat lozenge; stunned: with an X
                d.ellipse([cx - r, cy - r // 2, cx + r, cy + r // 2], fill=LIGHT[t], outline=TEAM[t], width=2)
                if stunned:
                    d.line([cx - 4, cy - 4, cx + 4, cy + 4], fill=(30, 30, 30), width=2)
                    d.line([cx - 4, cy + 4, cx + 4, cy - 4], fill=(30, 30, 30), width=2)
        if info["ball"] is not None:
            bx, by, carried = info["ball"]
            cx, cy = bx * CELL + CELL // 2, TOP + by * CELL + CELL // 2
            if carried:
                d.ellipse([cx + 3, cy - CELL // 2 + 1, cx + CELL // 2 - 1, cy - 3], fill=BALL, outline=(60, 40, 0))
            else:
                d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=BALL, outline=(60, 40, 0), width=1)
        # caption (kept on screen a little)
        if caption:
            last_caption, age = caption, 0
        age += 1
        if age > 14:
            last_caption = ""
        d.text((pw - 6, TOP + ph + BOTTOM // 2), "grey ring = has acted", fill=(170, 180, 170), font=small, anchor="rm")
        d.text((6, TOP + ph + BOTTOM // 2), last_caption, fill=(255, 225, 120), font=font, anchor="lm")
        if scale != 1.0:
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        images.append(im.convert("P", palette=Image.ADAPTIVE, colors=64))
        durations.append(hold)
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True, disposal=1)
    return len(images), sum(durations) / 1000.0


def make_agent(spec, name, args, botbowl, RustBot):
    if spec.startswith("rust:"):
        return RustBot(name, args.bin, spec[5:], workdir=ROOT, seed=args.seed)
    if spec == "scripted":
        sys.path.insert(0, os.path.join(args.botbowl_dir, "examples"))
        import scripted_bot_example  # noqa: F401
    if spec == "drefsante":
        import drefsante
        return botbowl.make_bot(drefsante.load(botbowl, args.drefsante_dir, quiet=True))
    return botbowl.make_bot(spec)


def label(spec):
    if spec.startswith("rust:agent:"):
        kind = spec.split(":")[1]
        f = os.path.basename(spec.split(":", 2)[2].split(",")[0])
        return f"{kind} ({f})"
    return spec.replace("rust:", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", default="scripted")
    ap.add_argument("--away", default="rust:stock")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "game.gif"))
    ap.add_argument("--half", type=int, default=0, help="record only up to this half (0 = whole game)")
    ap.add_argument("--scale", type=float, default=1.0, help="resize the frames (e.g. 0.75 for a smaller file)")
    ap.add_argument("--drefsante-dir", default=None)
    ap.add_argument("--bin", default=os.path.join(ROOT, "target", "release", "blood_bowl_rl"))
    ap.add_argument("--botbowl-dir", default=os.environ.get("BOTBOWL_DIR", os.path.join(ROOT, "ext", "botbowl")))
    ap.add_argument("--film", default=None, help="draw frames written by `blood_bowl_rl film` instead of playing")
    args = ap.parse_args()
    # drefsante.load changes the working directory: make every path absolute first
    args.out = os.path.abspath(args.out)
    args.botbowl_dir = os.path.abspath(args.botbowl_dir)

    if args.film:
        import json
        js = json.load(open(args.film))
        film = Film(tuple(js["names"]), 0)
        film.frames = [(f, f.get("caption", ""), f.get("hold", 400)) for f in js["frames"]]
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        n, secs = render(film, args.out, args.scale)
        print(f"{film.names[0]} vs {film.names[1]}: {n} frames, {secs / 60:.1f} min, {os.path.getsize(args.out) / 1e6:.1f} MB -> {args.out}")
        return

    headless_tk()
    sys.path.insert(0, args.botbowl_dir)
    import botbowl
    from bbbridge import RustBot

    config = botbowl.load_config("bot-bowl")
    config.competition_mode = False
    config.pathfinding_enabled = True
    config.fast_mode = True
    ruleset = botbowl.load_rule_set(config.ruleset, all_rules=False)
    arena = botbowl.load_arena(config.arena)

    names = (label(args.home), label(args.away))
    film = Film(names, args.half)
    home = Recorder(make_agent(args.home, "home", args, botbowl, RustBot), film)
    away = Recorder(make_agent(args.away, "away", args, botbowl, RustBot), film)
    t0 = time.time()
    game = botbowl.Game(args.seed, botbowl.load_team_by_filename("human", ruleset), botbowl.load_team_by_filename("human", ruleset),
                        home, away, config, arena=arena, ruleset=ruleset)
    game.config.fast_mode = True
    game.init()
    film.capture(game, final=True)
    sh, sa = game.state.home_team.state.score, game.state.away_team.state.score
    for a in (home.inner, away.inner):
        if hasattr(a, "close"):
            a.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n, secs = render(film, args.out, args.scale)
    print(f"{names[0]} {sh} - {sa} {names[1]} (seed {args.seed}): {n} frames, {secs / 60:.1f} min, "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB -> {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
