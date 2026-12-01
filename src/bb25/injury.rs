//! BB2025 armour, injury and the skills that change them: Mighty Blow, Claws, Iron Hard Skin,
//! Chainsaw (+3 against its holder), Thick Skull, Stunty (its own injury table), Regeneration,
//! Steady Footing, Safe Pair of Hands, Plague Ridden and Masters of Undeath (a Dead victim adds a
//! Lineman), Decay (worse Casualty rolls, so more often Dead).
//!
//! Dice are drawn as outcome classes (not broken / broken / broken thanks to Mighty Blow; stunned /
//! knocked out / casualty) so that exact outcome enumeration stays small.

use crate::game::*;

/// How a player is hit.
#[derive(Clone, Copy, Default)]
pub struct Hit {
    /// The player causing it (Mighty Blow, Claws, Plague Ridden, Masters of Undeath).
    pub by: Option<usize>,
    /// +1 to the armour or the injury roll (Mighty Blow, Arm Bar, Dirty Player).
    pub mb: bool,
    /// A natural 8+ breaks armour.
    pub claws: bool,
    /// Other armour modifiers (Chainsaw +3, foul assists); negative allowed.
    pub plus: i32,
    /// No modifiers at all (Stab, Projectile Vomit).
    pub plain: bool,
    /// Stunned counts as Knocked Out (Ball & Chain, a fumbled Kick Team-mate).
    pub ko_stun: bool,
    /// Placed Prone: no armour roll.
    pub prone: bool,
    /// Straight to the injury roll (Ball & Chain falling over, the crowd).
    pub injury_only: bool,
    /// Caused by a Block action (Plague Ridden).
    pub block: bool,
    /// Not a turnover even for the active team, unless the player held the ball (crash landings,
    /// bombs, team-mates hit by Animal Savagery or Squig Rage).
    pub no_turnover: bool,
}

/// P(2d6 >= t)
fn ge(t: i32) -> f32 {
    p2d6_ge(t)
}

/// Injury classes [stunned, knocked out, casualty] for a 2d6 roll + `m`.
pub fn injury_probs(pl: &Player, m: i32) -> [f32; 3] {
    let (stunty, ts) = (pl.has(skill::STUNTY), pl.has(skill::THICK_SKULL));
    // (first knocked-out total, first casualty total)
    let (ko, cas) = match (stunty, ts) {
        (false, false) => (8, 10),
        (false, true) => (9, 10),
        (true, false) => (7, 9),
        (true, true) => (8, 9),
    };
    let p_cas = ge(cas - m);
    let p_stun = 1.0 - ge(ko - m);
    [p_stun, (1.0 - p_stun - p_cas).max(0.0), p_cas]
}

impl GameState {
    /// The armour roll for `pid` under `hit`: Some(injury modifier) if broken.
    pub(crate) fn armour25(&mut self, pid: usize, hit: &Hit) -> Option<i32> {
        let v = &self.players[pid];
        let av = v.av;
        let ihs = v.has(skill::IRON_HARD_SKIN);
        let mods_ok = !hit.plain && !ihs;
        let mut plus = if mods_ok { hit.plus } else { 0 };
        if mods_ok && v.has(skill::CHAINSAW) {
            plus += 3; // a Chainsaw player knocked down is easier to hurt
        }
        let claws = hit.claws && mods_ok;
        let mb = hit.mb && !hit.plain;
        // broken without Mighty Blow: total + plus >= av, or a natural 8+ with Claws
        let need = if claws { (av - plus).min(8) } else { av - plus };
        let p_broken = ge(need);
        let p_mb = if mb && mods_ok { pmf2d6(need - 1) } else { 0.0 };
        let k = self.draw(&[1.0 - p_broken - p_mb, p_mb, p_broken]);
        match k {
            0 => None,
            1 => Some(0),
            _ => Some(if mb { 1 } else { 0 }),
        }
    }

    /// Injury roll with modifier `m`: applies the result. Returns true if the player left the pitch.
    pub(crate) fn injury25(&mut self, pid: usize, m: i32, hit: &Hit) -> bool {
        let pr = injury_probs(&self.players[pid], m);
        let inj = self.draw(&pr);
        self.apply_injury25(pid, inj, hit)
    }

    /// Apply an injury class (0 stunned, 1 knocked out, 2 casualty). True if the player left.
    pub(crate) fn apply_injury25(&mut self, pid: usize, inj: usize, hit: &Hit) -> bool {
        let n = self.pname(pid);
        let team = self.players[pid].team;
        if inj == 0 && !hit.ko_stun {
            self.players[pid].status = Status::Stunned(self.global_turn);
            self.note(|| format!("  {n} is stunned"));
            return false;
        }
        if inj <= 1 {
            self.remove_player(pid, Status::Ko);
            self.note(|| format!("  {n} is knocked out"));
            return true;
        }
        // casualty: Regeneration on 4+ goes to the reserves instead
        if self.players[pid].has(skill::REGENERATION) && self.roll_ok(4) {
            self.remove_player(pid, Status::Reserve);
            self.note(|| format!("  {n} is a casualty but REGENERATES"));
            return true;
        }
        self.remove_player(pid, Status::Cas);
        self.stats.casualties_caused[1 - team] += 1;
        self.note(|| format!("  {n} is a CASUALTY"));
        self.raise_dead(pid, hit);
        true
    }

    /// Plague Ridden (a Block by its holder) and Masters of Undeath: once per game, a Dead victim
    /// (a Casualty roll of 15-16 on a D16, 14-16 with Decay) adds a Lineman to the reserves.
    fn raise_dead(&mut self, victim: usize, hit: &Hit) {
        let Some(by) = hit.by else { return };
        let t = self.players[by].team;
        if self.players[victim].team == t || self.teams[t].raised {
            return;
        }
        let v = &self.players[victim];
        let undead = matches!(self.teams[t].race, "Necromantic Horror" | "Shambling Undead" | "Tomb Kings" | "Vampire");
        let plague = hit.block && self.players[by].has(skill::PLAGUE_RIDDEN);
        let big = v.has(skill::LONER_3) || v.has(skill::LONER_4);
        let ok_plague = plague && !big && !v.has(skill::DECAY) && !v.has(skill::REGENERATION) && !v.has(skill::STUNTY);
        let ok_undead = undead && v.st <= 4 && !v.has(skill::STUNTY);
        if !ok_plague && !ok_undead {
            return;
        }
        let p_dead = if v.has(skill::DECAY) { 3.0 / 16.0 } else { 2.0 / 16.0 };
        if self.draw(&[1.0 - p_dead, p_dead]) == 0 {
            return;
        }
        // copy a Lineman (the cheapest position) of the team
        let Some(proto) = self
            .players
            .iter()
            .filter(|p| p.team == t && (p.position.contains("Lineman") || p.position == "Rotter"))
            .min_by_key(|p| p.st * 10 + p.ma)
            .copied()
        else {
            return;
        };
        self.teams[t].raised = true;
        let id = self.players.len();
        let mut np = proto;
        np.id = id;
        np.pos = None;
        np.status = Status::Reserve;
        np.activated = false;
        np.flags = 0;
        np.name = intern(&format!("{} (raised)", proto.position));
        self.players.push(np);
        let n = self.pname(victim);
        self.note(|| format!("  {n} is DEAD and rises to play for the other side"));
    }

    /// Steady Footing: on a 6 the player does not go down.
    pub(crate) fn steady(&mut self, pid: usize) -> bool {
        if self.players[pid].has(skill::STEADY_FOOTING) && self.draw(&[5.0 / 6.0, 1.0 / 6.0]) == 1 {
            let n = self.pname(pid);
            self.note(|| format!("  {n} keeps their feet (Steady Footing)"));
            return true;
        }
        false
    }

    /// BB2025 knock-down / fall / placed prone. Returns false if the player stayed on their feet.
    pub(crate) fn knock_down25(&mut self, pid: usize, mut hit: Hit) -> bool {
        let Some(p) = self.players[pid].pos else { return false };
        if self.players[pid].has(skill::BALL_AND_CHAIN) {
            // Ball & Chain: any fall is an injury roll, Stunned counts as Knocked Out
            hit.injury_only = true;
            hit.ko_stun = true;
            hit.prone = false;
        }
        if !hit.prone && self.players[pid].status == Status::Standing && self.steady(pid) {
            return false;
        }
        let team = self.players[pid].team;
        let had_ball = self.ball == Ball::Held(pid);
        if !matches!(self.players[pid].status, Status::Stunned(_)) {
            self.players[pid].status = Status::Prone;
        }
        self.players[pid].flags &= !(flag::ROOTED | flag::DISTRACTED);
        if team == self.active && (!(hit.no_turnover || hit.prone) || had_ball) {
            self.turnover = true;
        }
        let n = self.pname(pid);
        if hit.prone {
            self.note(|| format!("  {n} is placed prone"));
        } else {
            self.stats.knockdowns_caused[1 - team] += 1;
            let m = if hit.injury_only { Some(0) } else { self.armour25(pid, &hit) };
            match m {
                Some(m) => {
                    self.injury25(pid, m, &hit);
                }
                None => self.note(|| format!("  {n} is knocked down (armour holds)")),
            }
        }
        if had_ball {
            self.drop_ball25(pid, p);
        }
        true
    }

    /// An armour roll on a player who is not otherwise knocked down (Stab, Projectile Vomit,
    /// Chainsaw, a bomb on a prone player, Ball & Chain on a prone player). Returns true if hurt.
    pub(crate) fn armour_only25(&mut self, pid: usize, hit: Hit) -> bool {
        let Some(p) = self.players[pid].pos else { return false };
        let had_ball = self.ball == Ball::Held(pid);
        match self.armour25(pid, &hit) {
            None => {
                let n = self.pname(pid);
                self.note(|| format!("  {n}'s armour holds"));
                false
            }
            Some(m) => {
                let team = self.players[pid].team;
                self.players[pid].flags &= !(flag::ROOTED | flag::DISTRACTED);
                if self.players[pid].status == Status::Standing {
                    self.players[pid].status = Status::Prone;
                }
                self.injury25(pid, m, &hit);
                if team == self.active && (!hit.no_turnover || had_ball) {
                    self.turnover = true;
                }
                if had_ball {
                    self.drop_ball25(pid, p);
                }
                true
            }
        }
    }

    /// The ball carrier went down at `p`: Safe Pair of Hands places the ball in the best empty
    /// adjacent square, otherwise it bounces.
    pub(crate) fn drop_ball25(&mut self, pid: usize, p: Pos) {
        let team = self.players[pid].team;
        if self.players[pid].has(skill::SAFE_PAIR_OF_HANDS) && self.players[pid].alert() {
            let best = DIRS
                .iter()
                .map(|d| p.add(*d))
                .filter(|q| q.on_pitch() && self.at(*q).is_none())
                .max_by_key(|q| 4 * self.friends_adj(*q, team, pid) - 5 * self.opp_tz(*q, team));
            if let Some(q) = best {
                self.ball = Ball::Loose(q);
                let n = self.pname(pid);
                self.note(|| format!("  {n} places the ball safely (Safe Pair of Hands)"));
                return;
            }
        }
        self.ball = Ball::Loose(p);
        self.bounce(p, 0);
    }

    /// Pushed into the crowd: an injury roll (no armour), Stunned goes to the reserves.
    pub(crate) fn crowd25(&mut self, pid: usize, from: Pos) {
        let had_ball = self.ball == Ball::Held(pid);
        let team = self.players[pid].team;
        let pr = injury_probs(&self.players[pid], 0);
        let inj = self.draw(&pr);
        let n = self.pname(pid);
        match inj {
            0 => {
                self.remove_player(pid, Status::Reserve);
                self.note(|| format!("  {n} is pushed into the crowd"));
            }
            1 => {
                self.remove_player(pid, Status::Ko);
                self.note(|| format!("  {n} is pushed into the crowd and knocked out"));
            }
            _ => {
                if self.players[pid].has(skill::REGENERATION) && self.roll_ok(4) {
                    self.remove_player(pid, Status::Reserve);
                    self.note(|| format!("  {n} is hurt by the crowd but REGENERATES"));
                } else {
                    self.remove_player(pid, Status::Cas);
                    self.stats.casualties_caused[1 - team] += 1;
                    self.note(|| format!("  {n} is pushed into the crowd: CASUALTY"));
                }
            }
        }
        self.players[pid].flags = 0;
        if had_ball {
            self.ball = Ball::Out;
            self.throw_in(from, 0);
        }
        if team == self.active {
            self.turnover = true;
        }
    }
}
