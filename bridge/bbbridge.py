"""botbowl bridge: plays our Rust bot inside botbowl (Bot Bowl, BB2016).

The Rust process (`blood_bowl_rl serve --ruleset bb2016 --bot ...`) receives the position
(this engine's coordinates) at the start of each of our activations and returns one macro action
(move / block / blitz / pass / hand-off / end turn). This file plays it out as botbowl actions and
answers botbowl's smaller prompts with the same fixed rules the Rust engine uses internally
(see src/bb16.rs and src/game.rs), so training and play see the same game.

Coordinates: ours x = 26 - botbowl x, ours y = botbowl y - 1. botbowl's home team is our team 0.
Player ids: home team players in botbowl order are 0..11, away 12..23 (same order as
data/bb2016/teams/human.toml).
"""
import json
import os
import subprocess
import sys

import botbowl
from botbowl import ActionType as AT
from botbowl.core.table import WeatherType

WEATHER = {WeatherType.NICE: 0, WeatherType.SWELTERING_HEAT: 1, WeatherType.VERY_SUNNY: 2,
           WeatherType.POURING_RAIN: 3, WeatherType.BLIZZARD: 4}

DIRS8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


def to_ours(sq):
    return 26 - sq.x, sq.y - 1


def to_bb(game, x, y):
    return game.get_square(26 - x, y + 1)


class RustBot(botbowl.Agent):
    """A botbowl agent backed by `blood_bowl_rl serve`."""

    def __init__(self, name, bin_path, bot_spec="stock", workdir=None, seed=1, check=False):
        super().__init__(name)
        # check mode: after each activation, report what botbowl did to the Rust side, which
        # compares it with the outcomes our engine predicted (see src/serve.rs, `check`)
        self.check = check
        self.pending = None
        self.checks = []
        self.bin_path = bin_path
        self.bot_spec = bot_spec
        self.workdir = workdir
        self.seed = seed
        self.proc = None
        self.queue = []
        self.setup_tries = 0
        self.stats = {"activations": 0, "fallbacks": 0, "errors": 0}

    # ------------------------------------------------------------------ process
    def _start(self):
        if self.proc is None:
            if not os.path.isfile(self.bin_path):
                raise RuntimeError(f"Rust binary not found: {self.bin_path} (run: cargo build --release)")
            if self.bot_spec.startswith("agent:"):
                model = os.path.join(self.workdir or ".", self.bot_spec[6:].split(",")[0])
                if not os.path.isfile(model):
                    raise RuntimeError(f"model not found: {model}")
            os.makedirs(os.path.join(self.workdir or ".", "outputs"), exist_ok=True)
            self.err_path = os.path.join(self.workdir or ".", "outputs", f"bridge_{self.name}.err")
            self.err = open(self.err_path, "w")
            self.proc = subprocess.Popen(
                [self.bin_path, "serve", "--ruleset", "bb2016", "--bot", self.bot_spec],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                text=True, bufsize=1, cwd=self.workdir)

    def _ask(self, snap):
        self._start()
        try:
            self.proc.stdin.write(json.dumps(snap) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except BrokenPipeError:
            line = ""
        if not line.strip():
            self.err.flush()
            self.proc.wait(timeout=5)
            msg = open(self.err_path).read().strip()[-2000:]
            raise RuntimeError(f"the Rust bot '{self.bot_spec}' stopped without answering "
                               f"(exit code {self.proc.returncode}); its error output:\n{msg or '(empty)'}")
        return json.loads(line)

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None
            self.err.close()

    # ------------------------------------------------------------------ helpers
    def new_game(self, game, team):
        self.my_team = team
        self.queue = []
        self.setup_tries = 0
        self.pending = None

    def end_game(self, game):
        self._resolve(game, None)

    # ------------------------------------------------------------------ check mode
    def _turn_key(self, game):
        return (game.state.half, self.my_team.state.turn)

    def _resolve(self, game, after):
        """Report how the pending activation ended: `after` is the snapshot at our next
        activation in the same turn (result ok); None means our turn ended, and botbowl's reports
        say how: TURNOVER, our TOUCHDOWN, or a plain end of turn (no player left to act; counted
        as ok without a position to compare)."""
        if self.pending is None:
            return
        p, self.pending = self.pending, None
        reps = game.state.reports[p["nrep"]:]
        if after is not None:
            msg = {"result": "ok", "after": after}
        else:
            res = "turn_end"
            for rep in reps:
                t = rep.outcome_type.name
                if t == "TURNOVER":
                    res = "turnover"
                    break
                if t == "TOUCHDOWN" and getattr(rep, "team", None) == self.my_team:
                    res = "td"
                    break
                if t in ("END_OF_TURN", "END_OF_FIRST_HALF", "END_OF_SECOND_HALF"):
                    break
            msg = {"result": res, "after": None}
        r = self._ask({"check": msg})
        if r.get("type") == "checked":
            if "dice" in p:
                r["bb_dice"] = p["dice"]
            # what botbowl reported during the activation (and up to the end of our turn)
            names = []
            for rep in reps:
                names.append(rep.outcome_type.name)
                if names[-1] in ("END_OF_TURN", "TURNOVER") or len(names) >= 20:
                    break
            r["reports"] = names
            self.checks.append(r)

    def _check_turn_end(self, game):
        if self.pending is None:
            return
        turn = self._turn_proc(game)
        if turn is None or turn.team != self.my_team or self._turn_key(game) != self.pending["turn"]:
            self._resolve(game, None)

    def _tidx(self, game, team):
        return 0 if team == game.state.home_team else 1

    def _pid(self, game, player):
        team = player.team
        return self._tidx(game, team) * 12 + team.players.index(player)

    def _player(self, game, pid):
        team = game.state.home_team if pid < 12 else game.state.away_team
        return team.players[pid % 12]

    def _turn_proc(self, game):
        for p in reversed(game.state.stack.items):
            if type(p).__name__ == "Turn":
                return p
        return None

    def snapshot(self, game):
        turn = self._turn_proc(game)
        active = self._tidx(game, turn.team)
        tA = turn.team.state.turn
        other = game.state.away_team if active == 0 else game.state.home_team
        tB = other.state.turn
        teams = []
        for ti, team in enumerate([game.state.home_team, game.state.away_team]):
            act = ti == active
            teams.append({
                "score": team.state.score, "rerolls": team.state.rerolls, "reroll_used": team.state.reroll_used,
                "blitz_used": act and not turn.blitz_available, "pass_used": act and not turn.pass_available,
                "handoff_used": act and not turn.handoff_available})
        players = []
        for ti, team in enumerate([game.state.home_team, game.state.away_team]):
            cas = set(game.get_dugout(team).casualties) if hasattr(game.get_dugout(team), "casualties") else set()
            for i, pl in enumerate(team.players):
                d = {"pid": ti * 12 + i, "x": None, "y": None, "used": bool(pl.state.used)}
                if pl.position is not None:
                    d["x"], d["y"] = to_ours(pl.position)
                    d["status"] = "standing" if pl.state.up else ("stunned" if pl.state.stunned else "prone")
                elif pl.state.knocked_out:
                    d["status"] = "ko"
                elif pl in cas or pl.state.ejected:
                    d["status"] = "cas"
                else:
                    d["status"] = "reserve"
                players.append(d)
        snap = {"half": game.state.half, "turn_in_half": max(0, tA - 1 + tB), "active": active,
                "weather": WEATHER.get(game.state.weather, 0), "teams": teams, "players": players,
                "ball": "out", "seed": self.seed}
        self.seed += 1
        carrier = game.get_ball_carrier()
        bpos = game.get_ball_position()
        if carrier is not None:
            snap["ball"], snap["ball_pid"] = "held", self._pid(game, carrier)
        elif bpos is not None:
            snap["ball"] = "loose"
            snap["ball_x"], snap["ball_y"] = to_ours(bpos)
        return snap

    # ------------------------------------------------------------------ act
    def act(self, game):
        if self.check:
            self._check_turn_end(game)
        avail = game.state.available_actions
        types = {a.action_type for a in avail}
        proc = game.get_procedure()
        pname = type(proc).__name__

        def has(t):
            return t in types

        def pick(t, position=None, player=None):
            return botbowl.Action(t, position=position, player=player)

        # --- pre-game, set-up and kick-off
        if has(AT.HEADS):
            return pick(AT.HEADS)
        if has(AT.KICK):
            return pick(AT.KICK)
        if pname == "Setup":
            kicking = game.get_kicking_team() == self.my_team
            if getattr(proc, "reorganize", False):
                return pick(AT.END_SETUP)
            on_pitch = game.get_players_on_pitch(self.my_team)
            self.setup_tries = getattr(self, "setup_tries", 0) + 1 if on_pitch else 0
            if not on_pitch or self.setup_tries > 3:
                # place by formation (if botbowl rejected END_SETUP repeatedly, use the other one)
                prefs = [AT.SETUP_FORMATION_ZONE, AT.SETUP_FORMATION_SPREAD] if kicking else [AT.SETUP_FORMATION_WEDGE, AT.SETUP_FORMATION_LINE]
                if self.setup_tries > 3:
                    prefs = prefs[::-1]
                    self.setup_tries = 0
                for f in prefs:
                    if has(f):
                        return pick(f)
            return pick(AT.END_SETUP)
        if has(AT.PLACE_BALL):
            receiver = 1 - self._tidx(game, self.my_team)
            x = 5 if receiver == 0 else 20
            return pick(AT.PLACE_BALL, position=to_bb(game, x, 7))
        if pname == "HighKick" and has(AT.SELECT_PLAYER):
            ch = next(a for a in avail if a.action_type == AT.SELECT_PLAYER)
            ball = game.get_ball_position()
            def key(pl):
                return (0 if pl.has_skill(botbowl.Skill.CATCH) else 1, pl.position.distance(ball), self._pid(game, pl))
            return pick(AT.SELECT_PLAYER, player=min(ch.players, key=key))
        if pname == "Touchback" and has(AT.SELECT_PLAYER):
            ch = next(a for a in avail if a.action_type == AT.SELECT_PLAYER)
            me = self._tidx(game, self.my_team)
            def prog(pl):
                x, _ = to_ours(pl.position)
                return (x if me == 0 else 25 - x, self._pid(game, pl))
            return pick(AT.SELECT_PLAYER, player=min(ch.players, key=prog))
        if pname == "Interception" and has(AT.SELECT_PLAYER):
            ch = next(a for a in avail if a.action_type == AT.SELECT_PLAYER)
            return pick(AT.SELECT_PLAYER, player=ch.players[0])

        # --- prompts during actions
        if has(AT.SELECT_ATTACKER_DOWN) or has(AT.SELECT_DEFENDER_DOWN) or has(AT.SELECT_PUSH) or has(AT.SELECT_BOTH_DOWN) or has(AT.SELECT_DEFENDER_STUMBLES):
            return self._block_choice(game, proc, avail, types)
        if has(AT.PUSH):
            return self._push_choice(game, proc, avail)
        if has(AT.FOLLOW_UP):
            ch = next(a for a in avail if a.action_type == AT.FOLLOW_UP)
            # follow up: the square that is not the attacker's own
            att = getattr(proc, "attacker", None)
            cand = [p for p in ch.positions if att is None or p != att.position]
            return pick(AT.FOLLOW_UP, position=(cand or ch.positions)[0])
        if has(AT.USE_REROLL) or has(AT.DONT_USE_REROLL):
            ctx_obj = getattr(proc, "context", None)
            ctx = type(ctx_obj).__name__
            if ctx == "Block":
                self._note_dice(ctx_obj)
                # as the engine (exec_block): re-roll only if the die that will be chosen is bad
                use = has(AT.USE_REROLL) and self._block_die_value(ctx_obj) < 0
            else:
                # our engine never spends a team re-roll on a catch; otherwise always re-rolls
                use = has(AT.USE_REROLL) and ctx not in ("Catch",)
            return pick(AT.USE_REROLL if use else AT.DONT_USE_REROLL)
        if has(AT.USE_SKILL):
            return pick(AT.USE_SKILL)
        if has(AT.STAND_UP) and self.queue:
            return pick(AT.STAND_UP)

        # --- our turn
        turn = self._turn_proc(game)
        if turn is not None and turn.team == self.my_team:
            if (getattr(turn, "blitz", False) or getattr(turn, "quick_snap", False)) and has(AT.END_TURN):
                self.queue = []
                return pick(AT.END_TURN)
            a = self._next_queued(game, avail)
            if a is not None:
                return a
            if has(AT.END_PLAYER_TURN):
                self.queue = []
                return pick(AT.END_PLAYER_TURN, player=None)
            if any(t in types for t in (AT.START_MOVE, AT.START_BLOCK, AT.START_BLITZ, AT.START_PASS, AT.START_HANDOFF, AT.END_TURN)):
                self._plan(game)
                a = self._next_queued(game, avail)
                if a is not None:
                    return a
                if has(AT.END_TURN):
                    return pick(AT.END_TURN)
        return self._fallback(game, avail)

    def _plan(self, game):
        snap = self.snapshot(game)
        if self.check and self.pending is not None:
            if self._turn_key(game) == self.pending["turn"]:
                self._resolve(game, snap)
            else:
                self._resolve(game, None)
        r = self._ask(snap)
        self.stats["activations"] += 1
        if self.check and r.get("type") not in (None, "error", "end_turn"):
            self.pending = {"turn": self._turn_key(game), "score": self.my_team.state.score, "nrep": len(game.state.reports)}
        t = r.get("type")
        if t in (None, "error"):
            self.stats["errors"] += 1
            self.queue = [("END_TURN", None, None)]
            return
        if t == "end_turn":
            self.queue = [("END_TURN", None, None)]
            return
        pl = self._player(game, r["pid"])
        start = {"move": AT.START_MOVE, "block": AT.START_BLOCK, "blitz": AT.START_BLITZ,
                 "pass": AT.START_PASS, "handoff": AT.START_HANDOFF}[t]
        q = [("ACT", start, pl)]
        for x, y in r.get("path", []):
            q.append(("ACT", AT.MOVE, to_bb(game, x, y)))
        if r.get("target") is not None:
            tgt = self._player(game, r["target"])
            final = {"block": AT.BLOCK, "blitz": AT.BLOCK, "pass": AT.PASS, "handoff": AT.HANDOFF}[t]
            q.append(("TARGET", final, tgt))
        q.append(("ACT", AT.END_PLAYER_TURN, None))
        self.queue = q

    def _next_queued(self, game, avail):
        while self.queue:
            kind, t, arg = self.queue[0]
            if kind == "END_TURN":
                self.queue.pop(0)
                if any(a.action_type == AT.END_TURN for a in avail):
                    return botbowl.Action(AT.END_TURN)
                continue
            if kind == "TARGET":
                if arg.position is None:
                    self.queue = []
                    return None
                arg = arg.position
            for a in avail:
                if a.action_type != t:
                    continue
                if t in (AT.START_MOVE, AT.START_BLOCK, AT.START_BLITZ, AT.START_PASS, AT.START_HANDOFF):
                    if arg in a.players:
                        self.queue.pop(0)
                        return botbowl.Action(t, player=arg)
                elif t == AT.END_PLAYER_TURN:
                    self.queue.pop(0)
                    return botbowl.Action(t, player=None)
                elif arg in a.positions:
                    self.queue.pop(0)
                    return botbowl.Action(t, position=arg)
            # the planned step is not available (the activation ended early: fall, turnover, ...)
            self.queue = []
            return None
        return None

    # ------------------------------------------------------------------ block / push
    def _note_dice(self, block):
        if self.pending is not None and "dice" not in self.pending and block is not None and getattr(block, "roll", None) is not None:
            self.pending["dice"] = [len(block.roll.dice), bool(block.favor == block.attacker.team),
                                    [d.get_value().name for d in block.roll.dice]]

    def _block_choice(self, game, proc, avail, types):
        self._note_dice(proc)
        att = getattr(proc, "attacker", None)
        dfd = getattr(proc, "defender", None)
        S = botbowl.Skill
        ab = att is not None and att.has_skill(S.BLOCK)
        db = dfd is not None and dfd.has_skill(S.BLOCK)
        dd = dfd is not None and dfd.has_skill(S.DODGE)
        tk = att is not None and att.has_skill(S.TACKLE)
        eff = {AT.SELECT_ATTACKER_DOWN: (True, False, False), AT.SELECT_BOTH_DOWN: (not ab, not db, False),
               AT.SELECT_PUSH: (False, False, True),
               AT.SELECT_DEFENDER_STUMBLES: (False, False, True) if (dd and not tk) else (False, True, True),
               AT.SELECT_DEFENDER_DOWN: (False, True, True)}
        def value(e):
            return (3 if e[1] else 0) + (1 if e[2] else 0) - (5 if e[0] else 0)
        opts = [t for t in eff if t in types]
        we_attack = att is not None and att.team == self.my_team
        best = max(opts, key=lambda t: value(eff[t])) if we_attack else min(opts, key=lambda t: value(eff[t]))
        if we_attack and AT.USE_REROLL in types and value(eff[best]) < 0:
            return botbowl.Action(AT.USE_REROLL)
        return botbowl.Action(best)

    def _block_die_value(self, block):
        """Value (engine's block_value) of the die the chooser will take from a rolled block."""
        from botbowl.core.table import BBDieResult as R
        S = botbowl.Skill
        att, dfd = block.attacker, block.defender
        ab, db = att.has_skill(S.BLOCK), dfd.has_skill(S.BLOCK)
        dd, tk = dfd.has_skill(S.DODGE), att.has_skill(S.TACKLE)
        def val(r):
            e = {R.ATTACKER_DOWN: (True, False, False), R.BOTH_DOWN: (not ab, not db, False), R.PUSH: (False, False, True),
                 R.DEFENDER_STUMBLES: (False, False, True) if (dd and not tk) else (False, True, True),
                 R.DEFENDER_DOWN: (False, True, True)}[r]
            return (3 if e[1] else 0) + (1 if e[2] else 0) - (5 if e[0] else 0)
        vals = [val(d.get_value()) for d in block.roll.dice]
        return max(vals) if block.favor == att.team else min(vals)

    def _push_choice(self, game, proc, avail):
        ch = next(a for a in avail if a.action_type == AT.PUSH)
        pusher = getattr(proc, "pusher", None)
        player = getattr(proc, "player", None)
        opts = list(ch.positions)
        if pusher is None or player is None or pusher.position is None or player.position is None:
            return botbowl.Action(AT.PUSH, position=opts[0])
        ax, ay = to_ours(pusher.position)
        dx, dy = to_ours(player.position)
        sx, sy = (dx > ax) - (dx < ax), (dy > ay) - (dy < ay)
        if sx != 0 and sy != 0:
            order = [(sx, sy), (sx, 0), (0, sy)]
        elif sx != 0:
            order = [(sx, 0), (sx, 1), (sx, -1)]
        else:
            order = [(0, sy), (1, sy), (-1, sy)]
        cands = []
        for k, (ox, oy) in enumerate(order):
            x, y = dx + ox, dy + oy
            for o in opts:
                if to_ours(o) == (x, y):
                    cands.append((k, x, y, o))
        if not cands:
            return botbowl.Action(AT.PUSH, position=opts[0])
        on = [c for c in cands if 0 <= c[1] <= 25 and 0 <= c[2] <= 14]
        if on:
            best = min(on, key=lambda c: (min(c[2], 14 - c[2]), c[0]))
        else:
            best = min(cands, key=lambda c: c[0])
        return botbowl.Action(AT.PUSH, position=best[3])

    def _fallback(self, game, avail):
        self.stats["fallbacks"] += 1
        prefer = [AT.CONTINUE, AT.USE_SKILL, AT.DONT_USE_REROLL, AT.END_PLAYER_TURN, AT.SELECT_NONE, AT.END_SETUP, AT.END_TURN]
        for t in prefer:
            for a in avail:
                if a.action_type == t:
                    return botbowl.Action(t)
        for a in avail:
            if a.action_type == AT.PLACE_PLAYER:
                continue
            pos = a.positions[0] if a.positions else None
            pl = a.players[0] if a.players else None
            return botbowl.Action(a.action_type, position=pos, player=pl)
        a = avail[0]
        return botbowl.Action(a.action_type, position=a.positions[0] if a.positions else None,
                              player=a.players[0] if a.players else None)


def check_report(checks, path=None, examples=12):
    """Summary of check mode: predicted vs observed results per kind of action, calibration, and
    the most common differences between botbowl's positions and the closest predicted one."""
    import collections
    if path:
        with open(path, "w") as f:
            for c in checks:
                f.write(json.dumps(c) + "\n")
    lines = []
    n = len(checks)
    lines.append(f"\n=== check: {n} activations compared with our engine's predicted outcomes ===")
    if n == 0:
        return "\n".join(lines)

    def se(p, k):
        return (max(p * (1 - p), 1e-9) / max(k, 1)) ** 0.5

    lines.append(f"{'action':<13}{'n':>6}  {'ok pred':>8} {'ok seen':>8}  {'TO pred':>8} {'TO seen':>8}  {'TD pred':>8} {'TD seen':>8}  {'z(TO)':>6}  {'ok unmatched':>13}  {'P(seen)':>6} {'E[P]':>6}")
    by = collections.defaultdict(list)
    for c in checks:
        by[c["kind"]].append(c)
    for k in sorted(by, key=lambda k: -len(by[k])):
        cs = by[k]
        m = len(cs)
        po = sum(c["p_ok"] for c in cs) / m
        pt = sum(c["p_turnover"] for c in cs) / m
        pd = sum(c["p_td"] for c in cs) / m
        so = sum(c["result"] in ("ok", "turn_end") for c in cs) / m
        st = sum(c["result"] == "turnover" for c in cs) / m
        sd = sum(c["result"] == "td" for c in cs) / m
        z = (st - pt) / se(pt, m) if m else 0
        okc = [c for c in cs if c["result"] == "ok" and "matched" in c]
        um = sum(not c["matched"] for c in okc)
        lk = [c for c in okc if "p_match" in c]
        pm = sum(c["p_match"] for c in lk) / max(1, len(lk))
        pe = sum(c["p_expect"] for c in lk) / max(1, len(lk))
        lines.append(f"{k:<13}{m:>6}  {po:>8.3f} {so:>8.3f}  {pt:>8.3f} {st:>8.3f}  {pd:>8.3f} {sd:>8.3f}  {z:>+6.1f}  {um:>6}/{len(okc):<6}  {pm:>6.3f} {pe:>6.3f}")
    lines.append("(TO = turnover; z(TO) = (seen - predicted) / standard error; |z| > 3 means the odds differ;")
    lines.append(" P(seen) = mean engine probability of the position botbowl produced, given ok; E[P] = its expected")
    lines.append(" value if botbowl drew from the engine's distribution: P(seen) well below E[P] = wrong odds within ok)")

    lines.append("\ncalibration of P(turnover):")
    bins = [0, 0.01, 0.05, 0.15, 0.3, 0.5, 1.0001]
    for lo, hi in zip(bins, bins[1:]):
        cs = [c for c in checks if lo <= c["p_turnover"] < hi]
        if not cs:
            continue
        pt = sum(c["p_turnover"] for c in cs) / len(cs)
        st = sum(c["result"] == "turnover" for c in cs) / len(cs)
        lines.append(f"  predicted {lo:.2f}-{min(hi, 1):.2f}: n {len(cs):>6}, predicted {pt:.3f}, seen {st:.3f}, z {(st - pt) / se(pt, len(cs)):+.1f}")

    okc = [c for c in checks if c["result"] == "ok" and "matched" in c]
    um = [c for c in okc if not c["matched"]]
    lines.append(f"\npositions after an ok activation that our engine never predicts: {len(um)}/{len(okc)}")
    tags = collections.Counter(t for c in um for t in set(c.get("tags", [])))
    for t, k in tags.most_common(12):
        lines.append(f"  {k:>6}  {t}")
    if um:
        lines.append("examples (closest predicted outcome):")
        for c in um[:examples]:
            lines.append(f"  {c['kind']}: {c['action'][:140]}")
            for d in c.get("diffs", [])[:4]:
                lines.append(f"      {d}")
    if path:
        lines.append(f"\nall records: {path}")
    return "\n".join(lines)
