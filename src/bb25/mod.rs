//! Blood Bowl 2025 (core rules, https://bloodbowlbase.ru/bb2025/core_rules/): what differs from
//! the shared engine. Decisions and open points: docs/bb2025.md.
//!
//! In `game.rs` (behind `rules().bb2025`): no limit on team re-rolls per turn; Tackle cancels the
//! Dodge re-roll; Pro (3+ to re-roll one die per activation, used when no team re-roll is left);
//! Secure the Ball; a pass fumbles on a modified 1 and can be intercepted (−3 accurate / −2
//! inaccurate); the active team's player pushed into the crowd is a turnover; Cheering Fans;
//! stalling (Crowd Takes Action); a touchdown in the opponent's turn skips the scorers' next turn.
//! Shared with BB2016: the weather effects (the table is the same), throw-ins (D3 directions,
//! 2D6 squares, from the last square), bounces (catching −1), chain pushes.
//!
//! Here: the pre-game (weather, fan factor), the end of a drive (Sweltering Heat, Dodgy Snack and
//! Brilliant Coaching end), the set-up (formations per race from data/bb2025/formations), the kick
//! (deviation D8 × D6) and the BB2025 kick-off table.

pub mod activation;
pub mod block;
pub mod injury;
pub mod moves;
pub mod options;
pub mod pass;
pub mod special;
pub mod stock;
#[cfg(test)]
mod tests;

use crate::game::*;

pub use crate::bb16::{W_BLIZZARD, W_NICE, W_RAIN, W_SUNNY, W_SWELTERING};

fn d3(gs: &mut GameState) -> i32 {
    gs.draw(&[1.0 / 3.0; 3]) as i32 + 1
}

fn d6(gs: &mut GameState) -> i32 {
    gs.draw(&[1.0 / 6.0; 6]) as i32 + 1
}

fn pick(gs: &mut GameState, from: &[usize]) -> usize {
    from[gs.draw(&vec![1.0 / from.len() as f32; from.len()])]
}

impl GameState {
    /// Fan Factor (D3 + 1 Dedicated Fan each) and the weather (the same 2D6 table as BB2016).
    pub(crate) fn pregame25(&mut self) {
        for t in 0..2 {
            self.fame[t] = d3(self) + 1;
        }
        self.roll_weather25();
    }

    pub(crate) fn roll_weather25(&mut self) {
        let p: Vec<f32> = (2..=12).map(pmf2d6).collect();
        let r = self.draw(&p) as i32 + 2;
        self.weather = match r {
            2 => W_SWELTERING,
            3 => W_SUNNY,
            11 => W_RAIN,
            12 => W_BLIZZARD,
            _ => W_NICE,
        };
        let w = ["perfect conditions", "sweltering heat", "very sunny", "pouring rain", "blizzard"][self.weather as usize];
        self.note(|| format!("  weather: {w}"));
    }

    /// End of a drive: drive-long effects end; in Sweltering Heat one coach rolls D3 and each team
    /// sends that many random players on the pitch to the reserves, who miss the next drive.
    pub(crate) fn end_of_drive25(&mut self) -> Vec<usize> {
        self.drive_end25();
        if let Some((pid, ma, av)) = self.snack.take() {
            self.players[pid].ma = ma;
            self.players[pid].av = av;
        }
        for t in 0..2 {
            if self.rr_cap[t] != i32::MAX {
                self.teams[t].rerolls_left = self.teams[t].rerolls_left.min(self.rr_cap[t]);
                self.rr_cap[t] = i32::MAX;
            }
        }
        self.cheer = [false; 2];
        if self.weather != W_SWELTERING || self.half == 0 {
            return vec![];
        }
        let n = d3(self);
        let mut out = vec![];
        for t in 0..2 {
            let mut on: Vec<usize> = self.players.iter().filter(|p| p.team == t && p.pos.is_some()).map(|p| p.id).collect();
            for _ in 0..n {
                if on.is_empty() {
                    break;
                }
                let k = self.draw(&vec![1.0 / on.len() as f32; on.len()]);
                out.push(on.remove(k));
            }
        }
        out
    }

    /// The formation file for a race: data/bb2025/formations/<race>_<kick|receive>.txt, else
    /// default_<kick|receive>.txt.
    fn formation25(&self, team: usize, kicking: bool) -> String {
        let race = self.teams[team].race.to_lowercase().replace(' ', "_");
        let kind = if kicking { "kick" } else { "receive" };
        let own = format!("data/bb2025/formations/{race}_{kind}.txt");
        if std::path::Path::new(&own).exists() { own } else { format!("data/bb2025/formations/default_{kind}.txt") }
    }

    pub(crate) fn kickoff25(&mut self, kicker: usize, heated: &[usize]) {
        let receiver = 1 - kicker;
        let (fk, fr) = (self.formation25(kicker, true), self.formation25(receiver, false));
        self.setup16(kicker, &fk, heated);
        self.setup16(receiver, &fr, heated);
        self.swarm25();
        // kick: aimed deep and central, deviates D8 direction × D6 squares
        let aim = Self::kick_target(receiver);
        let d = DIRS[self.draw(&[0.125; 8])];
        let dist = d6(self);
        let mut land = Pos::new(aim.x + d.0 * dist, aim.y + d.1 * dist);
        let (kn, rn) = (self.teams[kicker].name, self.teams[receiver].name);
        self.note(|| format!("{kn} kick off to {rn}"));
        // On the Ball: one Open receiving player moves up to 3 squares before the kick-off event
        let in_half = |p: Pos| p.on_pitch() && if receiver == 0 { p.x <= 12 } else { p.x >= 13 };
        if in_half(land) {
            self.on_the_ball_kick25(receiver, land);
        }
        let mut high_kick = false;
        let p: Vec<f32> = (2..=12).map(pmf2d6).collect();
        let r = self.draw(&p) as i32 + 2;
        match r {
            3 => {
                // Time-Out: kicking team on turn 6-8: both markers back one, else forward one
                let kick_turn = self.turn_in_half as i32 / 2 + 1;
                let eff = if kick_turn >= 6 { -1 } else { 1 };
                let t = (self.turn_in_half as i32 + 2 * eff).clamp(0, 2 * rules().turns as i32 - 2);
                self.turn_in_half = t as u8;
                self.note(|| format!("  kick-off: time-out ({eff:+} turn)"));
            }
            5 => high_kick = true,
            6 | 7 => {
                // Cheering Fans / Brilliant Coaching: D6 each (no cheerleaders or coaches); ties both
                let rolls = [d6(self), d6(self)];
                let mx = rolls[0].max(rolls[1]);
                for t in 0..2 {
                    if rolls[t] == mx {
                        if r == 6 {
                            self.cheer[t] = true;
                        } else {
                            self.rr_cap[t] = self.teams[t].rerolls_left;
                            self.teams[t].rerolls_left += 1;
                        }
                    }
                }
                self.note(|| format!("  kick-off: {}", if r == 6 { "cheering fans" } else { "brilliant coaching" }));
            }
            8 => {
                self.roll_weather25();
                if self.weather == W_NICE {
                    for _ in 0..3 {
                        let d = DIRS[self.draw(&[0.125; 8])];
                        land = land.add(d);
                    }
                }
            }
            11 => {
                // Dodgy Snack: lowest D6 (ties both): a random player on the pitch; 1: to the
                // reserves for the drive, else -1 MA and -1 AV for the drive
                let rolls = [d6(self), d6(self)];
                let mn = rolls[0].min(rolls[1]);
                for t in 0..2 {
                    if rolls[t] != mn || self.snack.is_some() {
                        continue;
                    }
                    let on: Vec<usize> = self.players.iter().filter(|p| p.team == t && p.pos.is_some()).map(|p| p.id).collect();
                    if on.is_empty() {
                        continue;
                    }
                    let pid = pick(self, &on);
                    if d6(self) == 1 {
                        self.remove_player(pid, Status::Reserve);
                    } else {
                        self.snack = Some((pid, self.players[pid].ma, self.players[pid].av));
                        self.players[pid].ma -= 1;
                        self.players[pid].av -= 1;
                    }
                }
                self.note(|| "  kick-off: dodgy snack".into());
            }
            12 => {
                // Pitch Invasion: lowest D6 + Fan Factor (ties both): D3 random players Stunned
                let rolls = [d6(self) + self.fame[0], d6(self) + self.fame[1]];
                let mn = rolls[0].min(rolls[1]);
                for t in 0..2 {
                    if rolls[t] != mn {
                        continue;
                    }
                    let n = d3(self);
                    let mut on: Vec<usize> = self.players.iter().filter(|p| p.team == t && p.pos.is_some()).map(|p| p.id).collect();
                    for _ in 0..n {
                        if on.is_empty() {
                            break;
                        }
                        let k = self.draw(&vec![1.0 / on.len() as f32; on.len()]);
                        let pid = on.remove(k);
                        self.players[pid].status = Status::Stunned(self.global_turn);
                    }
                }
                self.note(|| "  kick-off: pitch invasion".into());
            }
            // 2 Get the Ref (bribes: we never foul), 4 Solid Defence, 9 Quick Snap, 10 Charge!:
            // not simulated (docs/bb2025.md)
            _ => {}
        }
        let half = |p: Pos| p.on_pitch() && if receiver == 0 { p.x <= 12 } else { p.x >= 13 };
        if !half(land) {
            self.touchback(receiver);
            return;
        }
        if high_kick && self.at(land).is_none() {
            if let Some(pid) = self.high_kick_player(receiver, land) {
                self.move_player(pid, land);
            }
        }
        match self.at(land) {
            // a kicked ball is caught with an AG test (no modifier for a bounce)
            Some(_) => self.ball_arrives(land, 0, 0),
            None => {
                // Diving Catch: a player next to where the kick lands may catch it
                let dc = DIRS.iter().filter_map(|d| Some(land.add(*d)).filter(|q| q.on_pitch()).and_then(|q| self.at(q))).find(|&o| {
                    let q = &self.players[o];
                    q.has(skill::DIVING_CATCH) && q.has_tz()
                });
                let caught = match dc {
                    Some(o) => {
                        let q = self.players[o].pos.unwrap();
                        self.catch25(o, q, 0)
                    }
                    None => false,
                };
                if !caught {
                    self.ball = Ball::Loose(land);
                    self.bounce(land, 0);
                }
            }
        }
        match self.ball {
            Ball::Loose(p) if !half(p) => self.touchback(receiver),
            Ball::Out => self.touchback(receiver),
            Ball::Held(c) if self.players[c].team != receiver || !half(self.players[c].pos.unwrap()) => self.touchback(receiver),
            _ => {}
        }
    }

    /// On the Ball at the kick-off: the first Open receiving player with it moves up to 3 squares
    /// (no dodging or rushing, staying in its half) as close as it can to where the ball will land.
    pub(crate) fn on_the_ball_kick25(&mut self, receiver: usize, land: Pos) {
        let Some(o) = self.players.iter().find(|p| p.team == receiver && p.has(skill::ON_THE_BALL) && p.has_tz() && self.opp_tz(p.pos.unwrap(), receiver) == 0).map(|p| p.id) else {
            return;
        };
        let in_half = |p: Pos| if receiver == 0 { p.x <= 12 } else { p.x >= 13 };
        let r = crate::actions::reach(self, o);
        let here = self.players[o].pos.unwrap();
        let mut best = (here.dist(land), here);
        for i in 0..NSQ {
            let q = Pos::from_idx(i);
            if r.best[i] >= 0.999 && r.best_k[i] <= 3 && (r.best_k[i] as i32) <= self.players[o].ma && in_half(q) && r.path_to(q).iter().all(|s| in_half(*s)) && q.dist(land) < best.0 {
                best = (q.dist(land), q);
            }
        }
        if best.1 != here {
            let path = r.path_to(best.1);
            for s in path {
                self.move_player(o, s);
            }
            let n = self.pname(o);
            self.note(|| format!("  {n} is on the ball at the kick-off"));
        }
    }

    // ------------------------------------------------------------------ re-rolls and skills

    /// Pro: once per activation, 3+ to re-roll a die (the caller re-rolls if this returns true).
    pub(crate) fn pro_reroll(&mut self, pid: usize) -> bool {
        if !rules().bb2025 || self.pro_used || !self.players[pid].has(skill::PRO) || self.players[pid].team != self.active {
            return false;
        }
        self.pro_used = true;
        let ok = self.roll_ok(3);
        let n = self.pname(pid);
        self.note(|| format!("  {n} uses Pro: {}", if ok { "re-roll" } else { "no re-roll" }));
        ok
    }

    /// Does a standing opponent with Tackle mark `sq`?
    pub(crate) fn tackler_marks(&self, sq: Pos, team: usize) -> bool {
        DIRS.iter().any(|d| {
            let q = sq.add(*d);
            q.on_pitch() && self.at(q).is_some_and(|o| self.players[o].team != team && self.players[o].standing() && self.players[o].has(skill::TACKLE))
        })
    }

    /// Secure the Ball (once per turn, not on a pass or hand-off): a Move ending on a loose ball
    /// with no standing opponent within 2 squares may pick it up on a 2+ (no Sure Hands; team
    /// re-roll allowed) instead of the Agility test. Used when it is more likely to succeed.
    /// Returns true if it was used (the ball is then held, or bounced with a turnover).
    pub(crate) fn secure_the_ball(&mut self, pid: usize, at: Pos, ag_target: i32, sure_hands: bool) -> bool {
        let team = self.players[pid].team;
        if self.teams[team].secure_used {
            return false;
        }
        let near = self.players.iter().any(|o| o.team != team && o.standing() && o.pos.is_some_and(|q| q.dist(at) <= 2));
        if near {
            return false;
        }
        let p_ag = p_with_rr(p_test(ag_target), sure_hands);
        if p_test(2) <= p_ag {
            return false;
        }
        self.teams[team].secure_used = true;
        let n = self.pname(pid);
        if self.test(2, false, pid, true) {
            self.ball = Ball::Held(pid);
            self.note(|| format!("  {n} secures the ball"));
        } else {
            self.note(|| format!("  {n} fails to secure the ball"));
            self.bounce(at, 0);
            self.turnover = true;
        }
        true
    }

    // ------------------------------------------------------------------ stalling

    /// Could the carrier score this activation without rolling a die: standing (or able to stand
    /// with MA 3+), not marked, and a path into the end zone within its MA that never leaves a
    /// marked square (no dodge) and needs no rush.
    pub fn can_score_free(&self, c: usize) -> bool {
        let pl = &self.players[c];
        let Some(start) = pl.pos else { return false };
        let team = pl.team;
        if pl.status != Status::Standing && pl.status != Status::Prone {
            return false;
        }
        let ma = pl.ma - if pl.status == Status::Prone { 3 } else { 0 };
        if ma < 0 || self.opp_tz(start, team) > 0 {
            return false;
        }
        let mut dist = vec![i32::MAX; NSQ];
        let mut q = std::collections::VecDeque::new();
        dist[start.idx()] = 0;
        q.push_back(start);
        while let Some(p) = q.pop_front() {
            let d = dist[p.idx()];
            if Self::in_endzone(team, p) {
                return true;
            }
            if d >= ma || (p != start && self.opp_tz(p, team) > 0) {
                continue; // out of MA, or entering a marked square ends free movement
            }
            for dd in DIRS {
                let n = p.add(dd);
                if n.on_pitch() && self.at(n).is_none() && dist[n.idx()] == i32::MAX {
                    dist[n.idx()] = d + 1;
                    q.push_back(n);
                }
            }
        }
        false
    }

    /// Crowd Takes Action: D6 ≥ the team's turn number knocks the stalling carrier down.
    pub(crate) fn crowd_takes_action(&mut self, c: usize) {
        let turn = self.team_turn() as i32;
        let r = d6(self);
        let n = self.pname(c);
        if r >= turn {
            self.note(|| format!("  {n} is stalling: the crowd takes action ({r} ≥ {turn})"));
            self.knock_down(c, false);
            self.turnover = true;
        } else {
            self.note(|| format!("  {n} is stalling ({r} < {turn})"));
        }
    }
}
