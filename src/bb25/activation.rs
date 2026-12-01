//! BB2025 activations: the rolls made when a player is activated (Squig Rage and Squig
//! Restraint, Bone Head, Really Stupid, Unchannelled Fury, Animal Savagery, Take Root, Bloodlust),
//! running each kind of action, the end of a turn (Pick-me-up) and of a drive (Secret Weapon, the
//! conditions end), and Swarming.

use super::injury::Hit;
use super::special::Spec;
use crate::game::*;

enum Go {
    On,
    Stop,
    /// Squig Rage: a forced block instead of the declared action.
    Rage(usize),
}

impl Action {
    /// The player taking the action (None for EndTurn).
    pub fn pid(&self) -> Option<usize> {
        match self {
            Action::EndTurn => None,
            Action::Move { pid, .. }
            | Action::Block { pid, .. }
            | Action::Blitz { pid, .. }
            | Action::Pass { pid, .. }
            | Action::HandOff { pid, .. }
            | Action::Foul { pid, .. }
            | Action::Special { pid, .. }
            | Action::Throw { pid, .. }
            | Action::Bomb { pid, .. }
            | Action::Chain { pid }
            | Action::HailMary { pid, .. }
            | Action::Punt { pid, .. } => Some(*pid),
            Action::Opt { base, .. } => base.pid(),
        }
    }
    /// The action without its declared choices.
    pub fn base(&self) -> &Action {
        match self {
            Action::Opt { base, .. } => base,
            a => a,
        }
    }
    /// Does the action need the player to leave its square?
    fn moves(&self) -> bool {
        match self {
            Action::Move { path, .. } | Action::Blitz { path, .. } | Action::Pass { path, .. } | Action::HandOff { path, .. } => !path.is_empty(),
            Action::Foul { path, .. } | Action::Special { path, .. } | Action::Punt { path, .. } => !path.is_empty(),
            Action::Throw { path, .. } | Action::HailMary { path, .. } => !path.is_empty(),
            Action::Opt { base, .. } => base.moves(),
            Action::Chain { .. } => true,
            _ => false,
        }
    }
    fn is_block(&self) -> bool {
        matches!(self.base(), Action::Block { .. } | Action::Blitz { .. })
    }
}

impl GameState {
    fn distract(&mut self, pid: usize, why: &str) {
        self.players[pid].flags |= flag::DISTRACTED;
        let n = self.pname(pid);
        self.note(|| format!("  {n} is distracted ({why})"));
    }

    /// The rolls at activation. Clears the player's own Distracted / Eye-gouged / Chomped.
    fn activation25(&mut self, pid: usize, a: &Action) -> Go {
        let p = &mut self.players[pid];
        p.flags &= !(flag::DISTRACTED | flag::GOUGED);
        if !self.chomped_stuck(pid) {
            self.players[pid].flags &= !flag::CHOMPED;
        }
        let pl = self.players[pid];
        let team = pl.team;
        let here = pl.pos.unwrap();
        let block = a.is_block();
        if pl.has(skill::SQUIG_RAGE) {
            let restrained = self.players.iter().any(|o| o.team == team && o.id != pid && o.has(skill::SQUIG_RESTRAINT) && o.has_tz() && o.pos.is_some_and(|q| q.dist(here) <= 3));
            if !restrained && !self.roll_ok(3) {
                let n = self.pname(pid);
                self.note(|| format!("  {n} flies into a squig rage"));
                let t = DIRS
                    .iter()
                    .filter_map(|d| {
                        let q = here.add(*d);
                        if q.on_pitch() { self.at(q) } else { None }
                    })
                    .filter(|&o| self.players[o].team != team && self.players[o].standing())
                    .max_by_key(|&o| (self.ball == Ball::Held(o)) as i32 * 10 - self.players[o].st);
                return match t {
                    Some(t) => Go::Rage(t),
                    None => {
                        self.distract(pid, "squig rage");
                        Go::Stop
                    }
                };
            }
        }
        if pl.has(skill::BONE_HEAD) && !self.roll_ok(2) {
            self.distract(pid, "bone head");
            return Go::Stop;
        }
        if pl.has(skill::REALLY_STUPID) {
            let helper = DIRS.iter().any(|d| {
                let q = here.add(*d);
                q.on_pitch() && self.at(q).is_some_and(|o| self.players[o].team == team && self.players[o].has_tz() && !self.players[o].has(skill::REALLY_STUPID))
            });
            if !self.roll_ok(if helper { 2 } else { 4 }) {
                self.distract(pid, "really stupid");
                return Go::Stop;
            }
        }
        if pl.has(skill::UNCHANNELLED_FURY) && !self.roll_ok(if block { 2 } else { 4 }) {
            let n = self.pname(pid);
            self.note(|| format!("  {n} rages uselessly (Unchannelled Fury)"));
            return Go::Stop;
        }
        if pl.has(skill::ANIMAL_SAVAGERY) && !self.roll_ok(if block { 2 } else { 4 }) {
            let mate = DIRS
                .iter()
                .filter_map(|d| {
                    let q = here.add(*d);
                    if q.on_pitch() { self.at(q) } else { None }
                })
                .filter(|&o| self.players[o].team == team && self.players[o].standing())
                .min_by_key(|&o| (self.ball == Ball::Held(o)) as i32 * 10 + self.players[o].st);
            match mate {
                Some(m) => {
                    let n = self.pname(pid);
                    self.note(|| format!("  {n} lashes out at a team-mate (Animal Savagery)"));
                    let hit = Hit { by: Some(pid), mb: pl.has(skill::MIGHTY_BLOW), claws: pl.has(skill::CLAWS), no_turnover: true, ..Hit::default() };
                    self.knock_down25(m, hit);
                    if self.turnover {
                        return Go::Stop;
                    }
                }
                None => {
                    self.distract(pid, "animal savagery");
                    return Go::Stop;
                }
            }
        }
        if pl.has(skill::TAKE_ROOT) && pl.status == Status::Standing && pl.flags & flag::ROOTED == 0 && !self.roll_ok(2) {
            self.players[pid].flags |= flag::ROOTED;
            let n = self.pname(pid);
            self.note(|| format!("  {n} takes root"));
            if a.moves() {
                return Go::Stop;
            }
        }
        let lust = if pl.has(skill::BLOODLUST_2) { 2 } else if pl.has(skill::BLOODLUST_3) { 3 } else { 0 };
        if lust > 0 && !self.roll_ok((lust - block as i32).max(2)) {
            let n = self.pname(pid);
            self.note(|| format!("  {n} thirsts for blood"));
            self.hungry = Some(pid);
        }
        Go::On
    }

    /// Bloodlust: bite an adjacent Thrall (an injury roll, a Casualty only Badly Hurt). False if
    /// there is none: a turnover, the vampire is Distracted and drops the ball.
    fn bite25(&mut self, pid: usize) -> bool {
        self.hungry = None;
        let Some(here) = self.players[pid].pos else { return true };
        let team = self.players[pid].team;
        let thrall = DIRS
            .iter()
            .filter_map(|d| {
                let q = here.add(*d);
                if q.on_pitch() { self.at(q) } else { None }
            })
            .find(|&o| self.players[o].team == team && self.players[o].position == "Thrall Lineman");
        if let Some(t) = thrall {
            let n = self.pname(pid);
            self.note(|| format!("  {n} bites a thrall"));
            let had = self.ball == Ball::Held(t);
            let tp = self.players[t].pos.unwrap();
            if self.players[t].status == Status::Standing {
                self.players[t].status = Status::Prone;
            }
            self.injury25(t, 0, &Hit { no_turnover: true, ..Hit::default() });
            if had {
                self.ball = Ball::Loose(tp);
                self.bounce(tp, 0);
                self.turnover = true;
            }
            return true;
        }
        self.turnover = true;
        self.distract(pid, "bloodlust");
        if self.ball == Ball::Held(pid) {
            self.ball = Ball::Loose(here);
            self.bounce(here, 0);
        }
        false
    }

    /// Run the declared action once the activation rolls allow it.
    fn run25(&mut self, pid: usize, a: &Action) {
        let team = self.players[pid].team;
        match a {
            Action::EndTurn => {}
            Action::Move { path, .. } => {
                self.exec_move25(pid, path);
            }
            Action::Block { target, .. } => {
                if self.players[pid].status == Status::Prone {
                    // Jump Up: an Agility test with +1 to stand and block
                    let t = self.players[pid].ag - 1;
                    if !self.test(t.max(2), false, pid, true) {
                        let n = self.pname(pid);
                        self.note(|| format!("  {n} fails to jump up"));
                        return;
                    }
                    self.players[pid].status = Status::Standing;
                }
                let mut left = 0;
                self.exec_block25(pid, *target, false, &mut left, false);
            }
            Action::Blitz { path, target, .. } => {
                let n = self.pname(pid);
                self.note(|| format!("  {n} blitzes"));
                if let Some(mut left) = self.exec_move25(pid, path) {
                    let ok_pos = matches!((self.players[pid].pos, self.players[*target].pos), (Some(x), Some(y)) if x.dist(y) == 1) && self.players[*target].standing();
                    if ok_pos && self.players[pid].standing() && !self.turnover {
                        let can = if left >= 1 {
                            left -= 1;
                            true
                        } else {
                            let rr = self.players[pid].has(skill::SURE_FEET);
                            let t = self.gfi_target() + self.players[pid].has(skill::DRUNKARD) as i32;
                            self.test(t, rr, pid, true)
                        };
                        if can {
                            self.exec_block25(pid, *target, true, &mut left, false);
                        } else {
                            self.note(|| "  trips while rushing to block".into());
                            self.knock_down25(pid, Hit::default());
                        }
                    }
                }
            }
            Action::Pass { path, target, .. } => {
                let left = if path.is_empty() { Some(self.players[pid].ma) } else { self.exec_move25(pid, path) };
                let Some(left) = left else { return };
                if self.turnover || self.ball != Ball::Held(pid) || !self.players[pid].standing() || !self.players[*target].standing() {
                    return;
                }
                if self.hungry == Some(pid) && !self.bite25(pid) {
                    return;
                }
                // the thrall bitten may be the receiver: no pass to a player who is down or gone
                if !self.players[*target].standing() {
                    return;
                }
                let quick = matches!((self.players[pid].pos, self.players[*target].pos), (Some(x), Some(y)) if GameState::pass_band(x.euclid(y)) == Some(0));
                self.exec_pass25(pid, *target, false);
                if quick && !self.turnover && self.players[*target].pos.is_some() && self.ball == Ball::Held(*target) {
                    self.give_and_go(pid, left);
                }
            }
            Action::HandOff { path, target, .. } => {
                let Some(left) = self.exec_move25(pid, path) else { return };
                if self.turnover {
                    return;
                }
                let adj = matches!((self.players[pid].pos, self.players[*target].pos), (Some(x), Some(y)) if x.dist(y) == 1);
                if adj && self.ball == Ball::Held(pid) && self.players[*target].standing() {
                    if self.hungry == Some(pid) && !self.bite25(pid) {
                        return;
                    }
                    // the thrall bitten may be the receiver: no hand-off to a player who is down or gone
                    if !self.players[*target].standing() {
                        return;
                    }
                    if self.exec_handoff25(pid, *target) {
                        self.give_and_go(pid, left);
                    }
                }
            }
            Action::Foul { path, target, .. } => {
                if self.exec_move25(pid, path).is_none() || self.turnover {
                    return;
                }
                let t = &self.players[*target];
                let adj = matches!((self.players[pid].pos, t.pos), (Some(x), Some(y)) if x.dist(y) == 1);
                if adj && self.players[pid].standing() && matches!(t.status, Status::Prone | Status::Stunned(_)) {
                    self.exec_foul25(pid, *target);
                }
            }
            Action::Special { path, target, kind, .. } => {
                if self.exec_move25(pid, path).is_none() || self.turnover || !self.players[pid].standing() {
                    return;
                }
                self.exec_special25(pid, *target, *kind);
            }
            Action::Throw { path, thrown, to, kick, .. } => {
                if self.exec_move25(pid, path).is_none() || self.turnover {
                    return;
                }
                if self.players[pid].standing() {
                    self.exec_throw25(pid, *thrown, *to, *kick);
                }
            }
            Action::HailMary { path, to, .. } => {
                if self.exec_move25(pid, path).is_none() || self.turnover {
                    return;
                }
                if self.ball == Ball::Held(pid) && self.players[pid].standing() {
                    self.exec_hail_mary25(pid, *to);
                }
            }
            Action::Opt { base, .. } => self.run25(pid, base),
            Action::Bomb { to, .. } => {
                if self.players[pid].standing() {
                    self.exec_bomb25(pid, *to);
                }
            }
            Action::Chain { .. } => {
                if self.players[pid].status == Status::Prone {
                    // a Ball & Chain player stands up first (MA 3: it costs 3 squares, so nothing is left)
                    self.players[pid].status = Status::Standing;
                    return;
                }
                self.exec_chain25(pid);
            }
            Action::Punt { path, .. } => {
                if self.exec_move25(pid, path).is_none() || self.turnover {
                    return;
                }
                if self.ball == Ball::Held(pid) && self.players[pid].standing() {
                    self.exec_punt25(pid);
                }
            }
        }
        let _ = team;
    }

    /// BB2025 `apply`.
    pub(crate) fn apply25(&mut self, action: &Action) {
        if self.game_over {
            return;
        }
        self.actions_taken += 1;
        self.turnover = false;
        self.pro_used = false;
        self.hungry = None;
        self.opt = match action {
            Action::Opt { opt, .. } => *opt,
            _ => Default::default(),
        };
        let team = self.active;
        let mut end = false;
        let staller = match (self.ball, action.base()) {
            (Ball::Held(c), Action::Move { pid, .. } | Action::Block { pid, .. } | Action::Blitz { pid, .. })
                if *pid == c && self.players[c].team == team && self.can_score_free(c) => Some(c),
            _ => None,
        };
        match action.pid() {
            None => end = true,
            Some(pid) => {
                self.players[pid].activated = true;
                let t = &mut self.teams[team];
                match action.base() {
                    Action::Blitz { .. } => t.blitz_used = true,
                    Action::Special { path, kind, .. } if !path.is_empty() && *kind != Spec::Gaze => t.blitz_used = true,
                    Action::Pass { .. } => t.pass_used = true,
                    Action::HandOff { .. } => t.handoff_used = true,
                    Action::Foul { .. } => t.foul_used = true,
                    Action::Throw { kick: false, .. } => t.ttm_used = true,
                    Action::Throw { kick: true, .. } => t.ktm_used = true,
                    Action::Bomb { .. } | Action::Punt { .. } => t.bomb_used = true,
                    Action::HailMary { .. } => t.pass_used = true,
                    _ => {}
                }
                match self.activation25(pid, action) {
                    Go::On => self.run25(pid, action),
                    Go::Stop => {}
                    Go::Rage(t) => self.run25(pid, &Action::Block { pid, target: t }),
                }
                if self.hungry == Some(pid) && self.players[pid].pos.is_some() {
                    self.bite25(pid);
                }
            }
        }
        // Touchdown: a standing carrier in the end zone they attack.
        if let Ball::Held(c) = self.ball {
            let p = &self.players[c];
            if p.standing() && Self::in_endzone(p.team, p.pos.unwrap()) {
                let t = p.team;
                self.teams[t].score += 1;
                self.td = Some(t);
                let n = self.pname(c);
                let (a, b) = (self.teams[0].score, self.teams[1].score);
                self.note(|| format!("  TOUCHDOWN by {n}! ({a} - {b})"));
                end = true;
                self.turnover = false;
            }
        }
        if let Some(c) = staller {
            if self.td.is_none() && !self.turnover && self.ball == Ball::Held(c) && self.players[c].standing() {
                self.crowd_takes_action(c);
            }
        }
        if self.actions_taken > 4000 {
            self.game_over = true;
            return;
        }
        if end || self.turnover || self.td.is_some() {
            self.end_turn();
        }
    }

    /// End of a team's turn: the other team's Pick-me-up players help Prone team-mates within 3
    /// squares up on a 5+.
    pub(crate) fn end_turn25(&mut self) {
        let t = 1 - self.active;
        let helpers: Vec<Pos> = self.players.iter().filter(|p| p.team == t && p.has(skill::PICK_ME_UP) && p.has_tz()).map(|p| p.pos.unwrap()).collect();
        if helpers.is_empty() {
            return;
        }
        let prone: Vec<usize> = self
            .players
            .iter()
            .filter(|p| p.team == t && p.status == Status::Prone && p.pos.is_some_and(|q| helpers.iter().any(|h| h.dist(q) <= 3 && *h != q)))
            .map(|p| p.id)
            .collect();
        for pid in prone {
            if self.roll_ok(5) {
                self.players[pid].status = Status::Standing;
                let n = self.pname(pid);
                self.note(|| format!("  {n} is picked up"));
            }
        }
    }

    /// End of a drive: Secret Weapons on the pitch are sent off; conditions end.
    pub(crate) fn drive_end25(&mut self) {
        for i in 0..self.players.len() {
            self.players[i].flags = 0;
            if self.players[i].has(skill::SECRET_WEAPON) && self.players[i].pos.is_some() {
                let n = self.pname(i);
                self.note(|| format!("  {n} is sent off (Secret Weapon)"));
                self.remove_player(i, Status::Cas);
            }
        }
    }

    /// Swarming (Snotlings): after both set-ups, D3 more Snotling Linemen from the reserves.
    pub(crate) fn swarm25(&mut self) {
        for t in 0..2 {
            if self.teams[t].race != "Snotling" {
                continue;
            }
            let mut res: Vec<usize> = self.players.iter().filter(|p| p.team == t && p.status == Status::Reserve && p.position == "Snotling Lineman").map(|p| p.id).collect();
            if res.is_empty() {
                continue;
            }
            let n = self.draw(&[1.0 / 3.0; 3]) + 1;
            // free squares 2-4 behind the line of scrimmage, central lanes first
            let mut sq: Vec<Pos> = vec![];
            for depth in 2..=4 {
                for y in [7, 6, 8, 5, 9, 4, 10] {
                    let x = if t == 0 { 12 - depth } else { 13 + depth };
                    let p = Pos::new(x, y);
                    if self.at(p).is_none() {
                        sq.push(p);
                    }
                }
            }
            for k in 0..n.min(sq.len()) {
                let Some(pid) = res.pop() else { break };
                self.move_player(pid, sq[k]);
                self.players[pid].status = Status::Standing;
            }
            let name = self.teams[t].name;
            self.note(|| format!("  {name} swarm onto the pitch (+{n})"));
        }
    }
}
