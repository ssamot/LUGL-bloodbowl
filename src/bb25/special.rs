//! BB2025 special actions: Foul (Dirty Player, Chainsaw, sent off on doubles, Argue the Call),
//! Stab, Projectile Vomit, Breathe Fire, Hypnotic Gaze, Chainsaw, Monstrous Mouth, Throw / Kick
//! Team-mate (Right Stuff, Always Hungry, Strong Arm, Swoop, crash landings), Throw Bomb
//! (Bombardier), Ball & Chain.

use super::injury::{injury_probs, Hit};
use crate::game::*;

/// The special actions aimed at one adjacent standing opponent.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Spec {
    Stab,
    Vomit,
    Fire,
    Gaze,
    Chainsaw,
    Chomp,
}

impl Spec {
    pub const ALL: [Spec; 6] = [Spec::Stab, Spec::Vomit, Spec::Fire, Spec::Gaze, Spec::Chainsaw, Spec::Chomp];
    pub fn skill(self) -> skill::Skills {
        match self {
            Spec::Stab => skill::STAB,
            Spec::Vomit => skill::PROJECTILE_VOMIT,
            Spec::Fire => skill::BREATHE_FIRE,
            Spec::Gaze => skill::HYPNOTIC_GAZE,
            Spec::Chainsaw => skill::CHAINSAW,
            Spec::Chomp => skill::MONSTROUS_MOUTH,
        }
    }
}

/// Injury class (0 stunned, 1 KO, 2 casualty) of a 2d6 total for player `pl`.
fn inj_class(pl: &Player, total: i32) -> usize {
    let (stunty, ts) = (pl.has(skill::STUNTY), pl.has(skill::THICK_SKULL));
    let (ko, cas) = match (stunty, ts) {
        (false, false) => (8, 10),
        (false, true) => (9, 10),
        (true, false) => (7, 9),
        (true, true) => (8, 9),
    };
    if total >= cas {
        2
    } else if total >= ko {
        1
    } else {
        0
    }
}

impl GameState {
    /// Foul assists: (offensive, defensive), with the block assist rules.
    fn foul_assists(&self, att: usize, def: usize) -> (i32, i32) {
        let (at, dt) = (self.players[att].team, self.players[def].team);
        let (ap, dp) = (self.players[att].pos.unwrap(), self.players[def].pos.unwrap());
        let count = |team: usize, near: Pos, excl: usize| -> i32 {
            DIRS.iter()
                .filter_map(|d| {
                    let q = near.add(*d);
                    if !q.on_pitch() {
                        return None;
                    }
                    self.at(q)
                })
                .filter(|&hl| {
                    let hp = &self.players[hl];
                    hl != att && hl != def && hp.team == team && hp.has_tz() && hp.flags & flag::GOUGED == 0
                        && (hp.has(skill::GUARD) || self.opp_tz_ex(hp.pos.unwrap(), team, excl) == 0)
                })
                .count() as i32
        };
        (count(at, dp, def), count(dt, ap, att))
    }

    /// Foul `target` (Prone or Stunned, adjacent). Doubles on the armour or injury roll send the
    /// fouler off (Argue the Call: a 6 keeps them on, the turnover stays).
    pub(crate) fn exec_foul25(&mut self, pid: usize, target: usize) {
        let (off, def) = self.foul_assists(pid, target);
        let fouler = self.players[pid];
        let victim = self.players[target];
        let n = self.pname(pid);
        let vn = self.pname(target);
        self.note(|| format!("  {n} fouls {vn}"));
        let mut plus = off - def;
        if fouler.has(skill::CHAINSAW) {
            // the chainsaw adds +3, but can kick back
            if !self.roll_ok(2) {
                self.note(|| "  the chainsaw kicks back".into());
                self.knock_down25(pid, Hit::default());
                return;
            }
            plus += 3;
        }
        let ihs = victim.has(skill::IRON_HARD_SKIN);
        if ihs {
            plus = 0;
        }
        let dirty = fouler.has(skill::DIRTY_PLAYER);
        // armour classes: (0 holds, 1 broken by Dirty Player, 2 broken) x (not double, double)
        let mut pa = [0.0f32; 6];
        for a in 1..=6 {
            for b in 1..=6 {
                let s = a + b + plus;
                let c = if s >= victim.av { 2 } else if dirty && !ihs && s + 1 >= victim.av { 1 } else { 0 };
                pa[c * 2 + (a == b) as usize] += 1.0 / 36.0;
            }
        }
        let k = self.draw(&pa);
        let (cls, mut dbl) = (k / 2, k % 2 == 1);
        if cls > 0 {
            let m = if cls == 2 && dirty { 1 } else { 0 };
            let mut pi = [0.0f32; 6];
            for a in 1..=6 {
                for b in 1..=6 {
                    pi[inj_class(&victim, a + b + m) * 2 + (a == b) as usize] += 1.0 / 36.0;
                }
            }
            let j = self.draw(&pi);
            dbl |= j % 2 == 1;
            let hit = Hit { by: Some(pid), ..Hit::default() };
            let had_ball = self.ball == Ball::Held(target);
            let vp = victim.pos.unwrap();
            self.apply_injury25(target, j / 2, &hit);
            if had_ball {
                self.drop_ball25(target, vp);
            }
        } else {
            self.note(|| format!("  {vn}'s armour holds"));
        }
        if dbl {
            if self.roll_ok(6) {
                self.note(|| format!("  {n} argues the call and stays on"));
            } else {
                let p = self.players[pid].pos.unwrap();
                let had = self.ball == Ball::Held(pid);
                self.remove_player(pid, Status::Cas);
                self.note(|| format!("  {n} is SENT OFF"));
                if had {
                    self.ball = Ball::Loose(p);
                    self.bounce(p, 0);
                }
            }
            self.turnover = true;
        }
    }

    /// A special action on an adjacent standing opponent; the activation ends after it.
    pub(crate) fn exec_special25(&mut self, pid: usize, target: usize, kind: Spec) {
        if !self.foul_appearance(pid, target) {
            return;
        }
        self.react_to_target(pid, target);
        let adj = matches!((self.players[pid].pos, self.players[target].pos), (Some(a), Some(b)) if a.dist(b) == 1);
        if !adj || !self.players[target].standing() {
            return;
        }
        let (n, tn) = (self.pname(pid), self.pname(target));
        match kind {
            Spec::Stab => {
                self.note(|| format!("  {n} stabs {tn}"));
                self.armour_only25(target, Hit { plain: true, ..Hit::default() });
            }
            Spec::Vomit => {
                if self.roll_ok(2) {
                    self.note(|| format!("  {n} vomits on {tn}"));
                    self.armour_only25(target, Hit { plain: true, ..Hit::default() });
                } else {
                    self.note(|| format!("  {n} vomits on themself"));
                    self.armour_only25(pid, Hit { plain: true, ..Hit::default() });
                }
            }
            Spec::Fire => {
                // D6 (−1 against ST 5+): 1 we go down, 2-3 nothing, 4+ prone, natural 6 down
                let m = (self.players[target].st >= 5) as i32;
                let f = self.draw(&[1.0 / 6.0; 6]) as i32 + 1;
                if f == 6 {
                    self.note(|| format!("  {n} breathes fire: {tn} is knocked down"));
                    self.knock_down25(target, Hit { by: Some(pid), ..Hit::default() });
                } else if f - m >= 4 {
                    self.note(|| format!("  {n} breathes fire: {tn} goes prone"));
                    self.knock_down25(target, Hit { prone: true, ..Hit::default() });
                } else if f - m <= 1 {
                    self.note(|| format!("  {n}'s fire breath backfires"));
                    self.knock_down25(pid, Hit::default());
                }
            }
            Spec::Gaze => {
                if self.roll_ok(3) {
                    self.players[target].flags |= flag::DISTRACTED;
                    self.note(|| format!("  {n} hypnotises {tn}"));
                }
            }
            Spec::Chainsaw => {
                if self.roll_ok(2) {
                    self.note(|| format!("  {n} chainsaws {tn}"));
                    self.armour_only25(target, Hit { plus: 3, ..Hit::default() });
                } else {
                    self.note(|| format!("  {n}'s chainsaw kicks back"));
                    self.knock_down25(pid, Hit::default());
                }
            }
            Spec::Chomp => {
                if self.roll_ok(3) {
                    self.players[target].flags |= flag::CHOMPED;
                    self.note(|| format!("  {n} chomps {tn}"));
                }
            }
        }
    }

    /// Throw (or kick) team-mate `thrown` to `to`.
    pub(crate) fn exec_throw25(&mut self, pid: usize, thrown: usize, to: Pos, kick: bool) {
        let team = self.players[pid].team;
        let (Some(tp), Some(sp)) = (self.players[pid].pos, self.players[thrown].pos) else { return };
        if tp.dist(sp) != 1 || !self.players[thrown].has(skill::RIGHT_STUFF) {
            return;
        }
        let Some(band) = GameState::pass_band(tp.euclid(to)).filter(|b| *b <= 1) else { return };
        let had_ball = self.ball == Ball::Held(thrown);
        let was_down = self.players[thrown].status != Status::Standing || !self.players[thrown].alert();
        let (n, tn) = (self.pname(pid), self.pname(thrown));
        let mut fumble = false;
        if !kick && self.players[pid].has(skill::ALWAYS_HUNGRY) && !self.roll_ok(2) {
            if self.roll_ok(2) {
                self.note(|| format!("  {tn} squirms free of {n}'s jaws"));
                fumble = true;
            } else {
                self.note(|| format!("  {n} EATS {tn}"));
                self.remove_player(thrown, Status::Cas);
                if had_ball {
                    self.ball = Ball::Loose(sp);
                    self.bounce(sp, 0);
                }
                self.turnover = true;
                return;
            }
        }
        let mut res = 0; // 0 fumble, 1 subpar, 2 superb
        if !fumble {
            let pl = self.players[pid];
            let pa = if pl.pa == 0 { 6 } else { pl.pa };
            let mods = band + self.opp_tz(tp, team) + self.disturbing(tp, team) - pl.has(skill::STRONG_ARM) as i32;
            let eval = |r: i32| -> usize {
                if r == 6 {
                    2
                } else if r == 1 || r - mods <= 1 {
                    0
                } else if r - mods >= pa {
                    2
                } else {
                    1
                }
            };
            let mut pr = [0.0f32; 3];
            for r in 1..=6 {
                pr[eval(r)] += 1.0 / 6.0;
            }
            res = self.draw(&pr);
            if res < 2 && self.can_team_reroll(team) {
                if self.team_reroll(pid) {
                    res = self.draw(&pr);
                }
            } else if res < 2 && self.pro_reroll(pid) {
                res = self.draw(&pr);
            }
        }
        let verb = if kick { "kicks" } else { "throws" };
        // the thrown player leaves its square
        self.grid[sp.idx()] = -1;
        self.players[thrown].pos = None;
        let mut land_mod = 0;
        let mut swoop = false;
        let land = match res {
            0 => {
                self.note(|| format!("  {n} fumbles the {}", if kick { "kick" } else { "throw" }));
                if kick {
                    // the kicked player is hurt where they stood
                    self.grid[sp.idx()] = thrown as i16;
                    self.players[thrown].pos = Some(sp);
                    let hit = Hit { ko_stun: true, ..Hit::default() };
                    let pr = injury_probs(&self.players[thrown], 0);
                    let inj = self.draw(&pr);
                    self.apply_injury25(thrown, inj, &hit);
                    if had_ball {
                        self.ball = Ball::Loose(sp);
                        self.bounce(sp, 0);
                        self.turnover = true;
                    }
                    return;
                }
                land_mod = 1;
                tp.add(DIRS[self.draw(&[0.125; 8])])
            }
            r => {
                self.note(|| format!("  {n} {verb} {tn}{}", if r == 1 { " (subpar)" } else { "" }));
                if r == 1 {
                    land_mod = 1;
                }
                if self.players[thrown].has(skill::SWOOP) && self.players[thrown].alert() {
                    swoop = true;
                    let fx = if team == 0 { 1 } else { -1 };
                    let dy = self.draw(&[1.0 / 3.0; 3]) as i32 - 1;
                    let dist = self.draw(&[1.0 / 6.0; 6]) as i32 + 1;
                    let mut p = to;
                    for _ in 0..dist {
                        let q = Pos::new(p.x + fx, p.y + dy);
                        if !q.on_pitch() {
                            break;
                        }
                        p = q;
                    }
                    p
                } else {
                    let mut p = to;
                    for _ in 0..3 {
                        p = p.add(DIRS[self.draw(&[0.125; 8])]);
                    }
                    p
                }
            }
        };
        self.land25(thrown, land, land_mod, was_down, swoop, had_ball, 0);
    }

    /// A thrown player comes down on `p`.
    pub(crate) fn land25(&mut self, pid: usize, p: Pos, m: i32, auto_fail: bool, swoop: bool, had_ball: bool, depth: u32) {
        let team = self.players[pid].team;
        let n = self.pname(pid);
        if !p.on_pitch() {
            // into the crowd: injured, a turnover; the ball is thrown in
            let edge = Pos::new(p.x.clamp(0, w() - 1), p.y.clamp(0, h() - 1));
            // (the player is in the air, on no square; the crowd injures them and, if they held
            // the ball, throws it back in from the edge)
            self.crowd25(pid, edge);
            self.turnover = true;
            return;
        }
        if let Some(o) = self.at(p) {
            if depth < 8 {
                self.note(|| format!("  {n} crash-lands"));
                self.knock_down25(o, Hit { no_turnover: true, ..Hit::default() });
                let q = p.add(DIRS[self.draw(&[0.125; 8])]);
                if q.on_pitch() && self.at(q).is_none() {
                    self.move_player(pid, q);
                    self.players[pid].status = Status::Standing;
                    self.knock_down25(pid, Hit { no_turnover: true, ..Hit::default() });
                    if had_ball {
                        self.turnover = true;
                    }
                    return;
                }
                self.land25(pid, q, m, true, false, had_ball, depth + 1);
                return;
            }
        }
        self.move_player(pid, p);
        self.players[pid].status = Status::Standing;
        let target = self.players[pid].ag + self.opp_tz(p, team) + m;
        let ok = !auto_fail && (self.roll_ok(target) || (swoop && self.roll_ok(target)));
        if ok {
            self.note(|| format!("  {n} lands on their feet at ({},{})", p.x, p.y));
            if self.ball == Ball::Loose(p) {
                self.pick_up25(pid, p);
            }
        } else {
            self.note(|| format!("  {n} crashes down"));
            self.knock_down25(pid, Hit { no_turnover: true, ..Hit::default() });
            if had_ball {
                self.turnover = true;
            }
            if self.ball == Ball::Loose(p) {
                self.bounce(p, 0);
            }
        }
    }

    /// Throw a bomb at `to`.
    pub(crate) fn exec_bomb25(&mut self, pid: usize, to: Pos) {
        let team = self.players[pid].team;
        let ball_before = self.ball;
        self.throw_bomb25(pid, to, 0);
        // a turnover if we lost the ball (or the thrower went down)
        if let Ball::Held(h) = ball_before {
            if self.players[h].team == team && self.ball != ball_before {
                self.turnover = true;
            }
        }
        if !self.players[pid].standing() {
            self.turnover = true;
        }
    }

    /// One throw of a bomb (the first by the Bombardier, or a re-throw by whoever caught or
    /// intercepted it). Pass rules: fumbled bombs explode on the thrower; an opponent on the line
    /// may intercept it; a bomb landing on a standing player may be caught; a caught or
    /// intercepted bomb must be thrown again at once; otherwise it explodes where it lands.
    fn throw_bomb25(&mut self, pid: usize, to: Pos, depth: u32) {
        let team = self.players[pid].team;
        let tp = self.players[pid].pos.unwrap();
        let Some(band) = GameState::pass_band(tp.euclid(to)) else {
            self.explode25(tp);
            return;
        };
        let pl = self.players[pid];
        let marked = if pl.has(skill::NERVES_OF_STEEL) { 0 } else { self.opp_tz(tp, team) };
        let mods = band + marked + self.sunny() + self.disturbing(tp, team);
        let pa = if pl.pa == 0 { 6 } else { pl.pa };
        let eval = |r: i32| -> usize {
            if r == 6 {
                2
            } else if r == 1 || r - mods <= 1 {
                0
            } else if r - mods >= pa {
                2
            } else {
                1
            }
        };
        let mut pr = [0.0f32; 3];
        for r in 1..=6 {
            pr[eval(r)] += 1.0 / 6.0;
        }
        let mut res = self.draw(&pr);
        if res < 2 && pl.has(skill::PASS) && pl.alert() {
            res = self.draw(&pr);
        } else if res < 2 && team == self.active && self.can_team_reroll(team) {
            if self.team_reroll(pid) {
                res = self.draw(&pr);
            }
        } else if res < 2 && self.pro_reroll(pid) {
            res = self.draw(&pr);
        }
        let n = self.pname(pid);
        if res == 0 {
            self.note(|| format!("  {n} fumbles the bomb"));
            self.explode25(tp);
            return;
        }
        if depth < 3 && !pl.has(skill::CLOUD_BURSTER) {
            if let Some((target, o)) = self.interceptor25(pid, tp, to, res == 2) {
                if self.roll_ok(target) {
                    let on = self.pname(o);
                    self.note(|| format!("  {on} intercepts the bomb and must throw it on"));
                    self.rethrow_bomb25(o, depth + 1);
                    return;
                }
            }
        }
        let at = if res == 2 {
            self.note(|| format!("  {n} throws a bomb"));
            to
        } else {
            self.note(|| format!("  {n}'s bomb goes astray"));
            let mut p = to;
            for _ in 0..3 {
                p = p.add(DIRS[self.draw(&[0.125; 8])]);
            }
            p
        };
        if !at.on_pitch() {
            self.note(|| "  the bomb goes off in the crowd".into());
            return;
        }
        if let Some(c) = self.at(at) {
            let cp = self.players[c];
            if depth < 3 && cp.status == Status::Standing && cp.alert() && !cp.has(skill::NO_BALL) {
                let m = if res == 2 { 0 } else { 1 };
                let marked = if cp.has(skill::NERVES_OF_STEEL) { 0 } else { self.opp_tz(at, cp.team) };
                let target = cp.ag + marked + m + self.rain() + self.disturbing(at, cp.team);
                if self.roll_ok(target) || (cp.has(skill::CATCH) && self.roll_ok(target)) {
                    let cn = self.pname(c);
                    self.note(|| format!("  {cn} catches the bomb and must throw it on"));
                    self.rethrow_bomb25(c, depth + 1);
                    return;
                }
            }
        }
        self.explode25(at);
    }

    /// Where a player who caught a bomb throws it: the square in range hitting the most of its
    /// opponents and the fewest of its team-mates (as far from them as possible if none is worth it).
    fn rethrow_bomb25(&mut self, pid: usize, depth: u32) {
        let team = self.players[pid].team;
        let from = self.players[pid].pos.unwrap();
        let mut best: Option<(i32, Pos)> = None;
        for i in 0..NSQ {
            let q = Pos::from_idx(i);
            if !q.on_pitch() || q.dist(from) <= 1 || GameState::pass_band(from.euclid(q)).is_none() {
                continue;
            }
            let mut v = 0;
            for o in &self.players {
                if let Some(p) = o.pos {
                    let d = p.dist(q);
                    if d <= 1 {
                        v += (if o.team == team { -6 } else { 4 }) / (if d == 0 { 1 } else { 2 });
                    }
                }
            }
            let near_own = self.players.iter().filter(|o| o.team == team && o.pos.is_some_and(|p| p.dist(q) <= 2)).count() as i32;
            let v = v * 10 - near_own + q.dist(from);
            if best.map_or(true, |b| v > b.0) {
                best = Some((v, q));
            }
        }
        match best {
            Some((_, q)) => self.throw_bomb25(pid, q, depth),
            None => self.explode25(from),
        }
    }

    pub(crate) fn explode25(&mut self, at: Pos) {
        self.note(|| format!("  BOOM at ({},{})", at.x, at.y));
        let mut hit: Vec<usize> = vec![];
        if let Some(o) = self.at(at) {
            hit.push(o);
        }
        for d in DIRS {
            let q = at.add(d);
            if q.on_pitch() {
                if let Some(o) = self.at(q) {
                    if self.roll_ok(4) {
                        hit.push(o);
                    }
                }
            }
        }
        for o in hit {
            let h = Hit { no_turnover: true, ..Hit::default() };
            if self.players[o].status == Status::Standing {
                self.knock_down25(o, h);
            } else if self.players[o].pos.is_some() {
                self.armour_only25(o, h);
            }
        }
    }

    /// Ball & Chain: MA squares, each in a random direction (D6: left diagonal, ahead, right
    /// diagonal), ahead being towards the nearest standing opponent. Players in the way are
    /// blocked (standing) or pushed and hit (down); the crowd injures.
    pub(crate) fn exec_chain25(&mut self, pid: usize) {
        let team = self.players[pid].team;
        let Some(start) = self.players[pid].pos else { return };
        let near = self.players.iter().filter(|o| o.team != team && o.standing()).map(|o| o.pos.unwrap()).min_by_key(|q| q.dist(start));
        let (fx, fy) = match near {
            Some(q) if (q.x - start.x).abs() >= (q.y - start.y).abs() => ((q.x - start.x).signum(), 0),
            Some(q) => (0, (q.y - start.y).signum()),
            None => (if team == 0 { 1 } else { -1 }, 0),
        };
        let (fx, fy) = if fx == 0 && fy == 0 { (if team == 0 { 1 } else { -1 }, 0) } else { (fx, fy) };
        let n = self.pname(pid);
        self.note(|| format!("  {n} swings the ball and chain"));
        let ma = self.players[pid].ma;
        for step in 0..ma + self.opt.rush as i32 {
            if !self.players[pid].standing() || self.turnover {
                break;
            }
            // a rush: on a 1 it still enters the square, then falls over there
            let fell = step >= ma && !self.roll_ok(self.gfi_target() + self.players[pid].has(skill::DRUNKARD) as i32);
            let cur = self.players[pid].pos.unwrap();
            let side = self.draw(&[1.0 / 3.0; 3]) as i32 - 1;
            let d = if fx != 0 { (fx, side) } else { (side, fy) };
            let q = cur.add(d);
            if !q.on_pitch() {
                self.crowd25(pid, cur);
                break;
            }
            if let Some(o) = self.at(q) {
                if self.players[o].status == Status::Standing {
                    let mut left = 0;
                    self.exec_block25(pid, o, false, &mut left, true);
                } else {
                    self.push25(cur, o, None, false);
                    self.armour_only25(o, Hit { no_turnover: true, ..Hit::default() });
                }
            }
            if self.players[pid].standing() && self.at(q).is_none() && self.players[pid].pos == Some(cur) {
                self.move_player(pid, q);
                if self.ball == Ball::Loose(q) {
                    self.bounce(q, 0);
                }
            }
            if fell && self.players[pid].standing() {
                self.note(|| "  the ball and chain trips".into());
                self.knock_down25(pid, Hit::default());
                break;
            }
        }
    }
}
