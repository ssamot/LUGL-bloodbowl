//! BB2025 movement: standing up (Jump Up, MA 2 or less and Timmm-ber!), rushing (Sprint, Sure
//! Feet, Drunkard), dodging (Dodge, Tackle, Break Tackle, Stunty, Titchy, Prehensile Tail, Diving
//! Tackle, Tentacles, Shadowing, Arm Bar), jumping over Prone or Stunned players and Leap / Pogo
//! over any square, Rooted and Chomped players, picking up (Secure the Ball, Sure Hands, No Ball,
//! Unsteady).

use super::injury::Hit;
use crate::game::*;

impl GameState {
    /// Opponents of `team` with a tackle zone on `sq`.
    pub fn markers(&self, sq: Pos, team: usize) -> impl Iterator<Item = usize> + '_ {
        DIRS.iter().filter_map(move |d| {
            let q = sq.add(*d);
            if !q.on_pitch() {
                return None;
            }
            let o = self.at(q)?;
            (self.players[o].team != team && self.players[o].has_tz()).then_some(o)
        })
    }

    /// The Marked modifier for dodging into `sq` (Titchy markers do not count; Stunty ignores it).
    pub fn dodge_markers(&self, sq: Pos, mover: usize) -> i32 {
        if self.players[mover].has(skill::STUNTY) {
            return 0;
        }
        let team = self.players[mover].team;
        self.markers(sq, team).filter(|&o| !self.players[o].has(skill::TITCHY)).count() as i32
    }

    /// Is a Chomped player still held by a Monstrous Mouth marking it?
    pub fn chomped_stuck(&self, pid: usize) -> bool {
        let p = &self.players[pid];
        p.flags & flag::CHOMPED != 0 && p.pos.is_some_and(|q| self.markers(q, p.team).any(|o| self.players[o].has(skill::MONSTROUS_MOUTH)))
    }

    /// Can the player leave its square at all?
    pub fn can_move25(&self, pid: usize) -> bool {
        let p = &self.players[pid];
        p.flags & flag::ROOTED == 0 && !self.chomped_stuck(pid) && !p.has(skill::BALL_AND_CHAIN)
    }

    /// A rush: 2+ (3+ in a blizzard), Drunkard −1; Sure Feet, a team re-roll, Pro.
    fn rush25(&mut self, pid: usize, feet_rr: &mut bool) -> bool {
        let t = self.gfi_target() + self.players[pid].has(skill::DRUNKARD) as i32;
        if self.roll_ok(t) {
            return true;
        }
        let team = self.players[pid].team;
        if *feet_rr {
            *feet_rr = false;
            return self.roll_ok(t);
        }
        if self.can_team_reroll(team) {
            return self.team_reroll(pid) && self.roll_ok(t);
        }
        self.pro_reroll(pid) && self.roll_ok(t)
    }

    /// A d6 test where a once-per-turn bonus may turn a failure into a success: 0 fail, 1 passes
    /// only with the bonus, 2 passes. Natural 1 fails and natural 6 passes.
    fn roll_bonus(&mut self, target: i32, bonus: i32) -> u8 {
        let p = p_test(target);
        let pb = if bonus > 0 { p_test(target - bonus) } else { p };
        match self.draw(&[1.0 - pb, pb - p, p]) {
            0 => 0,
            1 => 1,
            _ => 2,
        }
    }

    /// One agility test while moving (dodge or jump) with all the re-rolls allowed.
    fn agility25(&mut self, pid: usize, target: i32, dodge_rr: &mut bool, bt: &mut i32) -> bool {
        let r = self.roll_bonus(target, *bt);
        if r == 2 || (r == 1 && {
            *bt = 0;
            true
        }) {
            return true;
        }
        let team = self.players[pid].team;
        if *dodge_rr {
            *dodge_rr = false;
            return self.roll_ok(target);
        }
        if self.can_team_reroll(team) {
            return self.team_reroll(pid) && self.roll_ok(target);
        }
        self.pro_reroll(pid) && self.roll_ok(target)
    }

    /// Opponents' skills that react to a player leaving `cur` (dodging or jumping): Tentacles
    /// (holds the player: returns Err), Diving Tackle (−2, then lies down in the vacated square),
    /// Prehensile Tail (−1). Returns (extra modifier, diving tackler).
    fn leaving25(&mut self, pid: usize, cur: Pos) -> Result<(i32, Option<usize>), ()> {
        let team = self.players[pid].team;
        let ms: Vec<usize> = self.markers(cur, team).filter(|&o| self.players[o].alert()).collect();
        if let Some(&t) = ms.iter().filter(|&&o| self.players[o].has(skill::TENTACLES)).max_by_key(|&&o| self.players[o].st) {
            // D6 + their ST − our ST: 6+ (or a natural 6) holds us; a natural 1 never does
            let need = (6 - self.players[t].st + self.players[pid].st).clamp(2, 6);
            if self.roll_ok(need) {
                let (a, b) = (self.pname(t), self.pname(pid));
                self.note(|| format!("  {a}'s tentacles hold {b}"));
                return Err(());
            }
        }
        let mut m = 0;
        if ms.iter().any(|&o| self.players[o].has(skill::PREHENSILE_TAIL)) {
            m += 1;
        }
        // Diving Tackle: used against the ball carrier
        let mut dt = None;
        if self.ball == Ball::Held(pid) {
            dt = ms.iter().copied().find(|&o| self.players[o].has(skill::DIVING_TACKLE));
            if dt.is_some() {
                m += 2;
            }
        }
        Ok((m, dt))
    }

    /// After a player left `cur`: the diving tackler lies down there, or a shadower follows.
    fn after_leaving25(&mut self, pid: usize, cur: Pos, dt: Option<usize>) {
        if let Some(o) = dt {
            if self.at(cur).is_none() {
                self.move_player(o, cur);
                self.players[o].status = Status::Prone;
                let n = self.pname(o);
                self.note(|| format!("  {n} dives (Diving Tackle)"));
            }
            return;
        }
        let team = self.players[pid].team;
        // Shadowing: as many times per turn as the shadower's MA
        let sh = self.markers(cur, team).find(|&o| self.players[o].has(skill::SHADOWING) && self.players[o].alert() && (self.players[o].shadows as i32) < self.players[o].ma);
        if let Some(o) = sh {
            self.players[o].shadows += 1;
            if self.at(cur).is_none() && self.roll_ok(4) {
                self.move_player(o, cur);
                let n = self.pname(o);
                self.note(|| format!("  {n} shadows"));
            }
        }
    }

    /// The square left counts for Arm Bar if one of its markers has it.
    fn arm_bar(&self, cur: Pos, team: usize) -> bool {
        self.markers(cur, team).any(|o| self.players[o].has(skill::ARM_BAR) && self.players[o].alert())
    }

    /// Fall over on `at` after a failed dodge or jump (Arm Bar adds +1).
    fn fall25(&mut self, pid: usize, at: Pos, arm_bar: bool) -> bool {
        if self.players[pid].pos != Some(at) {
            self.move_player(pid, at);
        }
        let n = self.pname(pid);
        self.note(|| format!("  {n} falls over"));
        self.knock_down25(pid, Hit { mb: arm_bar, ..Hit::default() })
    }

    /// Stand up at the start of a move. Returns the movement allowance left, or None if the player
    /// could not stand (the activation ends, no turnover).
    pub(crate) fn stand_up25(&mut self, pid: usize) -> Option<i32> {
        let ma = self.players[pid].ma;
        if self.players[pid].status != Status::Prone {
            return Some(ma);
        }
        let n = self.pname(pid);
        if self.players[pid].has(skill::JUMP_UP) {
            self.players[pid].status = Status::Standing;
            self.note(|| format!("  {n} jumps up"));
            return Some(ma);
        }
        if ma <= 2 {
            // 4+, Timmm-ber! +1 for each adjacent Open standing team-mate (a natural 1 fails)
            let team = self.players[pid].team;
            let here = self.players[pid].pos.unwrap();
            let bonus = if self.players[pid].has(skill::TIMMM_BER) {
                DIRS.iter()
                    .filter_map(|d| Some(here.add(*d)).filter(|q| q.on_pitch()).and_then(|q| self.at(q)))
                    .filter(|&o| self.players[o].team == team && self.players[o].has_tz() && self.opp_tz(self.players[o].pos.unwrap(), team) == 0)
                    .count() as i32
            } else {
                0
            };
            if !self.test((4 - bonus).max(2), false, pid, true) {
                self.note(|| format!("  {n} cannot get up"));
                return None;
            }
            self.players[pid].status = Status::Standing;
            self.note(|| format!("  {n} stands up"));
            return Some(ma);
        }
        self.players[pid].status = Status::Standing;
        self.note(|| format!("  {n} stands up"));
        Some(ma - 3)
    }

    /// BB2025 move along `path` (consecutive squares; a square two away is a jump). Returns the
    /// movement allowance left, or None if the player fell, failed a pick-up or was held.
    pub(crate) fn exec_move25(&mut self, pid: usize, path: &[Pos]) -> Option<i32> {
        if !path.is_empty() && !self.can_move25(pid) {
            return None;
        }
        let team = self.players[pid].team;
        let budget = self.stand_up25(pid)?;
        let pl = self.players[pid];
        let mut dodge_rr = pl.has(skill::DODGE);
        let mut feet_rr = pl.has(skill::SURE_FEET);
        let mut bt = if pl.has(skill::BREAK_TACKLE) { (pl.st - 2).clamp(1, 3) } else { 0 };
        let titchy = pl.has(skill::TITCHY) as i32;
        let mut used = 0;
        for &next in path.iter() {
            let cur = self.players[pid].pos.unwrap();
            // Fumblerooski: leave the ball on a square we move out of (no turnover)
            if self.opt.drop == Some(cur) && self.ball == Ball::Held(pid) && pl.has(skill::FUMBLEROOSKI) {
                self.ball = Ball::Loose(cur);
                self.opt.drop = None;
                let n = self.pname(pid);
                self.note(|| format!("  {n} leaves the ball behind (Fumblerooski)"));
            }
            let jump = cur.dist(next) == 2;
            let cost = if jump { 2 } else { 1 };
            for _ in 0..cost {
                used += 1;
                if used > budget && !self.rush25(pid, &mut feet_rr) {
                    let n = self.pname(pid);
                    self.note(|| format!("  {n} trips while rushing"));
                    let at = if jump { cur } else { next };
                    if self.fall25(pid, at, false) {
                        return None;
                    }
                }
            }
            let marked = self.opp_tz(cur, team) > 0;
            if jump || marked {
                let (extra, dt) = match self.leaving25(pid, cur) {
                    Ok(x) => x,
                    Err(()) => return None,
                };
                let arm = self.arm_bar(cur, team);
                let target = if jump {
                    // −1 per marker on the start or landing square, whichever is more; Leap
                    // reduces it by 1 (to −1 at best), Pogo ignores it
                    let n = self.opp_tz(cur, team).max(self.opp_tz(next, team));
                    let n = if pl.has(skill::POGO) { 0 } else if pl.has(skill::LEAP) && n > 1 { n - 1 } else { n };
                    pl.ag + n + extra
                } else {
                    let tackled = self.tackler_marks(cur, team);
                    if tackled {
                        dodge_rr = false;
                    }
                    pl.ag + self.dodge_markers(next, pid) - titchy + extra
                };
                // a natural 1 on a jump falls in the starting square
                let mut no_rr = false;
                let ok = if jump {
                    let p1 = 1.0 / 6.0;
                    let pp = p_test(target);
                    match self.draw(&[p1, (1.0 - p1 - pp).max(0.0), pp]) {
                        2 => true,
                        k => {
                            no_rr = k == 0;
                            // re-rolls (not Dodge) after a failed jump
                            if self.can_team_reroll(team) {
                                self.team_reroll(pid) && self.roll_ok(target)
                            } else {
                                self.pro_reroll(pid) && self.roll_ok(target)
                            }
                        }
                    }
                } else {
                    self.agility25(pid, target, &mut dodge_rr, &mut bt)
                };
                if !ok {
                    let at = if jump && no_rr { cur } else { next };
                    if self.fall25(pid, at, arm) {
                        self.after_leaving25(pid, cur, dt);
                        return None;
                    }
                    self.after_leaving25(pid, cur, dt);
                    continue;
                }
                self.move_player(pid, next);
                self.after_leaving25(pid, cur, dt);
                continue;
            }
            self.move_player(pid, next);
        }
        let dest = self.players[pid].pos.unwrap();
        if !path.is_empty() {
            let n = self.pname(pid);
            self.note(|| format!("  {n} moves to ({},{})", dest.x, dest.y));
        }
        if self.ball == Ball::Loose(dest) && self.players[pid].standing() {
            if !self.pick_up25(pid, dest) {
                return None;
            }
            return Some(0);
        }
        Some(budget - used)
    }

    /// Pick up the ball at `dest` (the move ends there). False: failed, turnover.
    pub(crate) fn pick_up25(&mut self, pid: usize, dest: Pos) -> bool {
        let team = self.players[pid].team;
        let n = self.pname(pid);
        if self.players[pid].has(skill::NO_BALL) || !self.players[pid].alert() {
            self.note(|| format!("  {n} cannot pick up the ball"));
            self.bounce(dest, 0);
            self.turnover = true;
            return false;
        }
        let target = self.players[pid].ag + self.opp_tz(dest, team) + self.rain();
        let sh = self.players[pid].has(skill::SURE_HANDS);
        if !self.players[pid].has(skill::UNSTEADY) && self.secure_the_ball(pid, dest, target, sh) {
            return self.ball == Ball::Held(pid);
        }
        if self.test(target, sh, pid, true) || (self.pro_reroll(pid) && self.roll_ok(target)) {
            self.ball = Ball::Held(pid);
            self.note(|| format!("  {n} picks up the ball"));
            true
        } else {
            self.note(|| format!("  {n} fails to pick up the ball"));
            self.bounce(dest, 0);
            self.turnover = true;
            false
        }
    }
}
