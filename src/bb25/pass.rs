//! BB2025 passing, hand-offs and catching: Pass, Safe Pass, Nerves of Steel, Hail Mary Pass,
//! Cloud Burster, Disturbing Presence, On the Ball, Animosity, Give and Go, Dump-off, Punt;
//! catching with Catch, Diving Catch, No Ball, Distracted players; interceptions (Stunty, No Ball).

use crate::game::*;

impl GameState {
    /// Opponents of `team` with Disturbing Presence within 3 squares of `p`.
    pub fn disturbing(&self, p: Pos, team: usize) -> i32 {
        self.players.iter().filter(|o| o.team != team && o.has(skill::DISTURBING_PRESENCE) && o.pos.is_some_and(|q| q.dist(p) <= 3)).count() as i32
    }

    /// Animosity: a pass or hand-off to a team-mate with the keyword is refused on a 1.
    pub(crate) fn animosity(&mut self, pid: usize, target: usize) -> bool {
        let p = &self.players[pid];
        if !p.has(skill::ANIMOSITY) {
            return true;
        }
        // Underworld Denizens' Skaven hate Goblins; Chaos Renegades hate everyone
        let goblin_only = self.teams[p.team].race == "Underworld Denizens";
        if goblin_only && !self.players[target].position.contains("Goblin") {
            return true;
        }
        if self.roll_ok(2) {
            return true;
        }
        let n = self.pname(pid);
        self.note(|| format!("  {n} refuses to give the ball to that team-mate (Animosity)"));
        false
    }

    /// The catch test of player `pid` at `p` (`m` extra difficulty). True if caught.
    pub(crate) fn catch25(&mut self, pid: usize, p: Pos, m: i32) -> bool {
        let pl = self.players[pid];
        let n = self.pname(pid);
        if pl.has(skill::NO_BALL) || !pl.alert() || pl.status != Status::Standing {
            self.note(|| format!("  {n} cannot catch the ball"));
            return false;
        }
        let marked = if pl.has(skill::NERVES_OF_STEEL) { 0 } else { self.opp_tz(p, pl.team) };
        let target = pl.ag + marked + m + self.rain() + self.disturbing(p, pl.team);
        if self.test(target, pl.has(skill::CATCH), pid, false) || (self.pro_reroll(pid) && self.roll_ok(target)) {
            self.ball = Ball::Held(pid);
            self.note(|| format!("  {n} catches the ball"));
            true
        } else {
            self.note(|| format!("  {n} fails to catch"));
            false
        }
    }

    /// BB2025 version of the ball arriving on `p` (see `ball_arrives`): Diving Catch for a ball
    /// landing next to its player (not from a bounce).
    pub(crate) fn arrive25(&mut self, p: Pos, catch_mod: i32, depth: u32, bouncing: bool) {
        match self.at(p) {
            Some(pid) => {
                if self.players[pid].status == Status::Standing && self.catch25(pid, p, catch_mod) {
                    return;
                }
                self.ball = Ball::Loose(p);
                self.bounce(p, depth + 1);
            }
            None => {
                if !bouncing {
                    let dc = DIRS.iter().filter_map(|d| Some(p.add(*d)).filter(|q| q.on_pitch()).and_then(|q| self.at(q))).find(|&o| {
                        let q = &self.players[o];
                        q.has(skill::DIVING_CATCH) && q.has_tz()
                    });
                    if let Some(o) = dc {
                        let q = self.players[o].pos.unwrap();
                        if self.catch25(o, q, catch_mod) {
                            return;
                        }
                        self.ball = Ball::Loose(p);
                        self.bounce(p, depth + 1);
                        return;
                    }
                }
                self.ball = Ball::Loose(p);
            }
        }
    }

    /// The opponent most likely to intercept a pass from `a` to `b`, with the target number.
    pub(crate) fn interceptor25(&self, passer: usize, a: Pos, b: Pos, accurate: bool) -> Option<(i32, usize)> {
        let team = self.players[passer].team;
        let m = if accurate { 3 } else { 2 };
        self.interceptors16(a, b, 1 - team)
            .into_iter()
            .filter(|&o| self.players[o].has_tz() && !self.players[o].has(skill::NO_BALL))
            .map(|o| {
                let q = &self.players[o];
                let p = q.pos.unwrap();
                (q.ag + m + self.opp_tz(p, 1 - team) + self.rain() + q.has(skill::STUNTY) as i32 + self.disturbing(p, 1 - team), o)
            })
            .min()
    }

    /// Interception attempt (returns true if intercepted: the interceptor holds the ball).
    pub(crate) fn intercept25(&mut self, passer: usize, a: Pos, b: Pos, accurate: bool) -> bool {
        let Some((target, o)) = self.interceptor25(passer, a, b, accurate) else { return false };
        if self.roll_ok(target) {
            self.ball = Ball::Held(o);
            let n = self.pname(o);
            self.note(|| format!("  {n} INTERCEPTS the pass"));
            true
        } else {
            false
        }
    }

    /// On the Ball: an opponent moves up to 3 squares (no rush) towards the receiver after the
    /// pass is declared.
    fn on_the_ball(&mut self, passer: usize, rp: Pos) {
        let team = self.players[passer].team;
        let cand = self.players.iter().filter(|o| o.team != team && o.has(skill::ON_THE_BALL) && o.has_tz()).map(|o| o.id).next();
        let Some(o) = cand else { return };
        let r = crate::actions::reach(self, o);
        let lim = 3.min(self.players[o].ma);
        let mut best: Option<(i32, Pos)> = None;
        for i in 0..NSQ {
            if r.best[i] < 0.75 || r.best_k[i] as i32 > lim {
                continue;
            }
            let q = Pos::from_idx(i);
            let score = -2 * q.dist(rp) + (q.dist(rp) == 1) as i32 * 4;
            if best.map_or(true, |b| score > b.0) {
                best = Some((score, q));
            }
        }
        if let Some((_, q)) = best {
            let here = self.players[o].pos.unwrap();
            if q.dist(rp) < here.dist(rp) {
                let path = r.path_to(q);
                let n = self.pname(o);
                self.note(|| format!("  {n} is on the ball"));
                let turnover = self.turnover;
                self.exec_move25(o, &path);
                self.turnover = turnover;
            }
        }
    }

    /// BB2025 pass from `pid` to team-mate `target`. `dump`: a Dump-off (a Quick pass in the
    /// opponent's turn that cannot cause a turnover).
    pub(crate) fn exec_pass25(&mut self, pid: usize, target: usize, dump: bool) {
        let team = self.players[pid].team;
        if !dump && !self.animosity(pid, target) {
            return;
        }
        let tp = self.players[pid].pos.unwrap();
        if !dump {
            let rp0 = self.players[target].pos.unwrap();
            self.on_the_ball(pid, rp0);
        }
        let Some(rp) = self.players[target].pos else { return };
        let pl = self.players[pid];
        let mut hail = false;
        let band = if dump {
            0
        } else {
            match GameState::pass_band(tp.euclid(rp)) {
                Some(b) => b,
                None => {
                    hail = true;
                    3
                }
            }
        };
        let marked = if pl.has(skill::NERVES_OF_STEEL) { 0 } else { self.opp_tz(tp, team) };
        let tz = marked + self.sunny() + self.disturbing(tp, team);
        let pa = if pl.pa == 0 { 6 } else { pl.pa };
        let safe = pl.has(skill::SAFE_PASS);
        self.stats.passes[team] += 1;
        // 0 fumble, 1 inaccurate, 2 accurate, 3 kept (Safe Pass on a natural 1)
        let eval = |r: i32| -> usize {
            if r == 1 {
                return if safe { 3 } else { 0 };
            }
            if r == 6 {
                return if hail { 1 } else { 2 };
            }
            if r - band - tz <= 1 {
                0
            } else if r - band - tz >= pa {
                if hail { 1 } else { 2 }
            } else {
                1
            }
        };
        let mut pr = [0.0f32; 4];
        for r in 1..=6 {
            pr[eval(r)] += 1.0 / 6.0;
        }
        let mut res = self.draw(&pr);
        if res < 2 && pl.has(skill::PASS) && pl.alert() {
            res = self.draw(&pr);
        } else if res < 2 && !dump && self.can_team_reroll(team) {
            if self.team_reroll(pid) {
                res = self.draw(&pr);
            }
        } else if res < 2 && self.pro_reroll(pid) {
            res = self.draw(&pr);
        }
        let (a, b) = (self.pname(pid), self.pname(target));
        if res == 3 {
            self.note(|| format!("  {a} holds on to the ball (Safe Pass)"));
            return;
        }
        if res > 0 && !hail && !pl.has(skill::CLOUD_BURSTER) && self.intercept25(pid, tp, rp, res == 2) {
            if !dump {
                self.turnover = true;
            }
            return;
        }
        self.ball = Ball::Loose(tp);
        match res {
            0 => {
                self.note(|| format!("  {a} FUMBLES the pass"));
                self.bounce(tp, 0);
            }
            2 => {
                self.note(|| format!("  {a} throws an accurate pass to {b}"));
                let dc = if self.players[target].has(skill::DIVING_CATCH) { -1 } else { 0 };
                self.arrive25(rp, dc, 0, false);
            }
            _ => {
                self.note(|| format!("  {a}'s pass to {b} is inaccurate"));
                let mut p = if hail { rp } else { rp };
                for _ in 0..3 {
                    p = p.add(DIRS[self.draw(&[0.125; 8])]);
                }
                self.ball_arrives(p, 1, 0);
            }
        }
        match self.ball {
            Ball::Held(h) if self.players[h].team == team => self.stats.completions[team] += 1,
            _ => {
                if !dump {
                    self.turnover = true;
                }
            }
        }
    }

    /// BB2025 hand-off.
    pub(crate) fn exec_handoff25(&mut self, pid: usize, target: usize) -> bool {
        if !self.animosity(pid, target) {
            return false;
        }
        let rp = self.players[target].pos.unwrap();
        let (a, b) = (self.pname(pid), self.pname(target));
        self.note(|| format!("  {a} hands off to {b}"));
        let t = self.players[target];
        let ok = if t.has(skill::NO_BALL) || !t.alert() {
            false
        } else {
            let marked = if t.has(skill::NERVES_OF_STEEL) { 0 } else { self.opp_tz(rp, t.team) };
            let target_n = t.ag + marked + self.rain() + self.disturbing(rp, t.team);
            self.test(target_n, t.has(skill::CATCH), target, true) || (self.pro_reroll(target) && self.roll_ok(target_n))
        };
        if ok {
            self.ball = Ball::Held(target);
            true
        } else {
            self.note(|| format!("  {b} drops the hand-off"));
            self.ball = Ball::Loose(rp);
            self.bounce(rp, 0);
            self.turnover = true;
            false
        }
    }

    /// Give and Go: after a hand-off or a Quick pass, move on to the safest square within the
    /// movement left (no dodging or rushing).
    pub(crate) fn give_and_go(&mut self, pid: usize, left: i32) {
        if left <= 0 || !self.players[pid].has(skill::GIVE_AND_GO) || !self.players[pid].standing() || self.turnover {
            return;
        }
        let team = self.players[pid].team;
        let r = crate::actions::reach(self, pid);
        match self.opt.go {
            Some(None) => return,
            Some(Some(q)) => {
                // the declared square, if it can still be reached safely
                if r.p(q) >= 0.999 && (r.best_k[q.idx()] as i32) <= left {
                    let path = r.path_to(q);
                    self.exec_move25(pid, &path);
                }
                return;
            }
            None => {}
        }
        let here = self.players[pid].pos.unwrap();
        let mut best: Option<(i32, Pos)> = None;
        for i in 0..NSQ {
            if r.best[i] < 0.999 || r.best_k[i] as i32 > left {
                continue;
            }
            let q = Pos::from_idx(i);
            let score = -10 * self.opp_tz(q, team) + 2 * self.friends_adj(q, team, pid) - GameState::progress(team, q);
            if best.map_or(true, |b| score > b.0) {
                best = Some((score, q));
            }
        }
        let cur = -10 * self.opp_tz(here, team) + 2 * self.friends_adj(here, team, pid) - GameState::progress(team, here);
        if let Some((s, q)) = best {
            if s > cur {
                let path = r.path_to(q);
                self.exec_move25(pid, &path);
            }
        }
    }

    /// Punt: the ball flies D6 squares forward (D6: left diagonal, straight, right diagonal) from
    /// the punter's square; caught or bounces where it lands. A turnover if the opponents have it
    /// or it goes into the crowd.
    pub(crate) fn exec_punt25(&mut self, pid: usize) {
        let team = self.players[pid].team;
        let from = self.players[pid].pos.unwrap();
        let fx = if team == 0 { 1 } else { -1 };
        let dy = self.draw(&[1.0 / 3.0; 3]) as i32 - 1;
        let dist = self.draw(&[1.0 / 6.0; 6]) as i32 + 1;
        let n = self.pname(pid);
        self.note(|| format!("  {n} punts the ball"));
        let mut p = from;
        self.ball = Ball::Loose(from);
        for _ in 0..dist {
            let q = Pos::new(p.x + fx, p.y + dy);
            if !q.on_pitch() {
                self.ball = Ball::Out;
                self.throw_in(p, 0);
                self.turnover = true;
                return;
            }
            p = q;
        }
        self.arrive25(p, 0, 0, false);
        match self.ball {
            Ball::Held(h) if self.players[h].team != team => self.turnover = true,
            Ball::Out => self.turnover = true,
            _ => {}
        }
    }
}

impl GameState {
    /// Hail Mary Pass at an empty square: tested as a Long Bomb, never accurate (it scatters),
    /// cannot be intercepted; a turnover unless a team-mate ends up with the ball.
    pub(crate) fn exec_hail_mary25(&mut self, pid: usize, to: Pos) {
        let team = self.players[pid].team;
        let tp = self.players[pid].pos.unwrap();
        let pl = self.players[pid];
        let marked = if pl.has(skill::NERVES_OF_STEEL) { 0 } else { self.opp_tz(tp, team) };
        let tz = 3 + marked + self.sunny() + self.disturbing(tp, team);
        let safe = pl.has(skill::SAFE_PASS);
        // 0 fumble, 1 scatters, 3 kept (Safe Pass)
        let eval = |r: i32| -> usize {
            if r == 1 {
                if safe { 3 } else { 0 }
            } else if r != 6 && r - tz <= 1 {
                0
            } else {
                1
            }
        };
        let mut pr = [0.0f32; 4];
        for r in 1..=6 {
            pr[eval(r)] += 1.0 / 6.0;
        }
        let mut res = self.draw(&pr);
        if res == 0 && pl.has(skill::PASS) && pl.alert() {
            res = self.draw(&pr);
        } else if res == 0 && self.can_team_reroll(team) {
            if self.team_reroll(pid) {
                res = self.draw(&pr);
            }
        } else if res == 0 && self.pro_reroll(pid) {
            res = self.draw(&pr);
        }
        self.stats.passes[team] += 1;
        let n = self.pname(pid);
        if res == 3 {
            self.note(|| format!("  {n} holds on to the ball (Safe Pass)"));
            return;
        }
        self.ball = Ball::Loose(tp);
        if res == 0 {
            self.note(|| format!("  {n} FUMBLES the Hail Mary"));
            self.bounce(tp, 0);
        } else {
            self.note(|| format!("  {n} throws a Hail Mary"));
            let mut p = to;
            for _ in 0..3 {
                p = p.add(DIRS[self.draw(&[0.125; 8])]);
            }
            self.ball_arrives(p, 1, 0);
        }
        match self.ball {
            Ball::Held(h) if self.players[h].team == team => self.stats.completions[team] += 1,
            _ => self.turnover = true,
        }
    }
}
