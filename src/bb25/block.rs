//! BB2025 blocks: assists (Guard, Defensive, Distracted and Eye-gouged players), Horns,
//! Dauntless, Juggernaut, Wrestle, Brawler, Hatred, Block, Dodge, Tackle, Foul Appearance,
//! Trickster, Dump-off, pushes (Stand Firm, Rooted, Sidestep, Grab, chain pushes, the crowd),
//! Strip Ball, Eye Gouge, Fend, Taunt, Frenzy, Hit and Run, Mighty Blow, Claws.

use super::injury::Hit;
use crate::game::*;

/// What happens to one side: nothing, knocked down, or placed prone (Wrestle).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fate {
    Up,
    Down,
    Prone,
}

/// The applied block result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Eff {
    pub att: Fate,
    pub def: Fate,
    pub push: bool,
    /// The face it came from (1 Player Down .. 6 POW).
    pub face: u8,
}

impl Eff {
    /// The attacker's view of a result (the defending coach minimises it).
    pub fn value(&self) -> f32 {
        let f = |x: Fate, down: f32, prone: f32| match x {
            Fate::Up => 0.0,
            Fate::Down => down,
            Fate::Prone => prone,
        };
        f(self.def, 3.0, 2.0) - f(self.att, 5.0, 2.5) + if self.push { 1.0 } else { 0.0 }
    }
}

/// The skills in play for one block.
#[derive(Clone, Copy)]
struct Ctx {
    ab: bool,
    db: bool,
    dodge: bool,
    tackle: bool,
    jug: bool,
    aw: bool,
    dw: bool,
}

fn face_eff(face: u8, c: &Ctx) -> Eff {
    let e = |att, def, push| Eff { att, def, push, face };
    match face {
        1 => e(Fate::Down, Fate::Up, false),
        2 => {
            if c.jug {
                return e(Fate::Up, Fate::Up, true);
            }
            let (ad, dd) = (!c.ab, !c.db);
            if c.aw && ad {
                return e(Fate::Prone, Fate::Prone, false);
            }
            if c.dw && (dd || !ad) {
                return e(Fate::Prone, Fate::Prone, false);
            }
            e(if ad { Fate::Down } else { Fate::Up }, if dd { Fate::Down } else { Fate::Up }, false)
        }
        3 | 4 => e(Fate::Up, Fate::Up, true),
        5 if c.dodge && !c.tackle => e(Fate::Up, Fate::Up, true),
        _ => e(Fate::Up, Fate::Down, true),
    }
}

/// Is `p` a Troll (for Hatred (Troll))?
fn is_troll(p: &Player) -> bool {
    p.position == "Troll" || p.position == "Trained Troll"
}

impl GameState {
    /// Block dice with the attacker at `ap`: (number, attacker chooses). `bonus` is extra attacker
    /// strength (Horns, Dauntless).
    pub fn block_dice25(&self, att: usize, ap: Pos, def: usize, bonus: i32) -> (i32, bool) {
        let (at, dt) = (self.players[att].team, self.players[def].team);
        let dp = self.players[def].pos.unwrap();
        let active = self.active;
        let assists = |helper_team: usize, near: Pos, excl: usize| -> i32 {
            let mut n = 0;
            for d in DIRS {
                let q = near.add(d);
                if !q.on_pitch() {
                    continue;
                }
                let Some(hl) = self.at(q) else { continue };
                if hl == att || hl == def {
                    continue;
                }
                let hp = &self.players[hl];
                if hp.team != helper_team || !hp.has_tz() || hp.flags & flag::GOUGED != 0 {
                    continue;
                }
                // Guard, unless a Defensive opponent marks the helper during its own team's turn
                let guard = hp.has(skill::GUARD)
                    && !(helper_team == active && self.markers(q, helper_team).any(|o| self.players[o].has(skill::DEFENSIVE) && self.players[o].alert()));
                if guard || self.opp_tz_ex(q, helper_team, excl) == 0 {
                    n += 1;
                }
            }
            n
        };
        let a = self.players[att].st + bonus + assists(at, dp, def) + self.cheer[at] as i32;
        let d = self.players[def].st + assists(dt, ap, att);
        if a == d {
            (1, true)
        } else if a > d {
            (if a > 2 * d { 3 } else { 2 }, true)
        } else {
            (if d > 2 * a { 3 } else { 2 }, false)
        }
    }

    fn ctx25(&self, att: usize, def: usize, blitz: bool) -> Ctx {
        let a = &self.players[att];
        let d = &self.players[def];
        let jug = blitz && a.has(skill::JUGGERNAUT) && a.alert();
        Ctx {
            ab: a.has(skill::BLOCK),
            db: d.has(skill::BLOCK) && d.alert(),
            dodge: d.has(skill::DODGE) && d.alert(),
            tackle: a.has(skill::TACKLE),
            jug,
            aw: a.has(skill::WRESTLE) && !self.opt.no_wrestle,
            dw: d.has(skill::WRESTLE) && d.alert() && !jug,
        }
    }

    /// Distribution of the applied result, with Brawler (re-roll one Both Down) and Hatred
    /// (re-roll one Player Down) when the attacker picks.
    pub fn block_dist25(&self, att: usize, ap: Pos, def: usize, blitz: bool, bonus: i32) -> Vec<(Eff, f32)> {
        let (n, mine) = self.block_dice25(att, ap, def, bonus);
        let c = self.ctx25(att, def, blitz);
        let a = &self.players[att];
        let brawler = a.has(skill::BRAWLER);
        let hatred = a.has(skill::HATRED) && is_troll(&self.players[def]);
        let pick = |faces: &[u8]| -> Eff {
            let mut best: Option<Eff> = None;
            for &f in faces {
                let e = face_eff(f, &c);
                if best.map_or(true, |b| if mine { e.value() > b.value() } else { e.value() < b.value() }) {
                    best = Some(e);
                }
            }
            best.unwrap()
        };
        let mut out: Vec<(Eff, f32)> = vec![];
        let mut add = |e: Eff, p: f32| match out.iter_mut().find(|o| o.0 == e) {
            Some(o) => o.1 += p,
            None => out.push((e, p)),
        };
        let total = 6usize.pow(n as u32);
        let mut faces = vec![0u8; n as usize];
        for k in 0..total {
            let mut x = k;
            for f in faces.iter_mut() {
                *f = (x % 6) as u8 + 1;
                x /= 6;
            }
            let e = pick(&faces);
            let p = 1.0 / total as f32;
            let rr = mine && ((brawler && e.face == 2 && e.value() <= 0.0) || (hatred && e.face == 1));
            if rr {
                let i = faces.iter().position(|&f| f == e.face).unwrap();
                let keep = faces[i];
                for nf in 1..=6u8 {
                    faces[i] = nf;
                    add(pick(&faces), p / 6.0);
                }
                faces[i] = keep;
            } else {
                add(e, p);
            }
        }
        out
    }

    /// Foul Appearance: the attacker must roll 2+ first. False: the action is cancelled.
    pub(crate) fn foul_appearance(&mut self, att: usize, def: usize) -> bool {
        if !self.players[def].has(skill::FOUL_APPEARANCE) {
            return true;
        }
        if self.roll_ok(2) {
            return true;
        }
        let (a, d) = (self.pname(att), self.pname(def));
        self.note(|| format!("  {a} is put off by {d}'s foul appearance"));
        false
    }

    /// Trickster and Dump-off: the target of a block or special action reacts before the dice.
    pub(crate) fn react_to_target(&mut self, att: usize, def: usize) {
        let d = self.players[def];
        if !d.alert() || d.status != Status::Standing {
            return;
        }
        let ap = self.players[att].pos.unwrap();
        if d.has(skill::TRICKSTER) {
            // to the square next to the attacker that gives the attacker the fewest dice
            let here = d.pos.unwrap();
            let mut best: Option<(i32, Pos)> = None;
            for dd in DIRS {
                let q = ap.add(dd);
                if !q.on_pitch() || (self.at(q).is_some() && q != here) || self.ball == Ball::Loose(q) {
                    continue;
                }
                let mut g = self.clone();
                g.log = None;
                g.enum_ctl = None;
                g.move_player(def, q);
                let (n, mine) = g.block_dice25(att, ap, def, 0);
                let score = (if mine { n } else { -n }) * 10 + self.opp_tz(q, d.team);
                if best.map_or(true, |b| score < b.0) {
                    best = Some((score, q));
                }
            }
            if let Some((_, q)) = best {
                if q != here {
                    self.move_player(def, q);
                    let n = self.pname(def);
                    self.note(|| format!("  {n} tricks their way to ({},{})", q.x, q.y));
                }
            }
        }
        if d.has(skill::DUMP_OFF) && self.ball == Ball::Held(def) {
            let dp = self.players[def].pos.unwrap();
            let recv = self
                .players
                .iter()
                .filter(|p| p.team == d.team && p.id != def && p.has_tz() && !p.has(skill::NO_BALL))
                .filter(|p| GameState::pass_band(dp.euclid(p.pos.unwrap())) == Some(0))
                .min_by_key(|p| self.opp_tz(p.pos.unwrap(), d.team))
                .map(|p| p.id);
            if let Some(r) = recv {
                if self.opp_tz(self.players[r].pos.unwrap(), d.team) == 0 {
                    let n = self.pname(def);
                    self.note(|| format!("  {n} dumps off the ball"));
                    self.exec_pass25(def, r, true);
                }
            }
        }
    }

    /// Push `def` away from `ap`. Returns (left its square, went into the crowd).
    pub(crate) fn push25(&mut self, ap: Pos, def: usize, att: Option<usize>, jug: bool) -> (bool, bool) {
        let d = self.players[def];
        if d.flags & flag::ROOTED != 0 || (d.has(skill::STAND_FIRM) && d.alert() && !jug) {
            return (false, false);
        }
        let dp = d.pos.unwrap();
        let team = d.team;
        let grab = att.is_some_and(|a| self.players[a].has(skill::GRAB) && !self.players[a].has(skill::FRENZY));
        let side = d.has(skill::SIDESTEP) && d.alert() && !grab;
        if grab || side {
            let free: Vec<Pos> = DIRS.iter().map(|x| dp.add(*x)).filter(|q| q.on_pitch() && self.at(*q).is_none()).collect();
            let chosen = self.opt.push.filter(|q| grab && free.contains(q));
            let pick = if chosen.is_some() {
                chosen
            } else if grab {
                free.iter().copied().max_by_key(|q| 4 * self.opp_tz(*q, team) - q.y.min(h() - 1 - q.y))
            } else {
                free.iter().copied().min_by_key(|q| 4 * self.opp_tz(*q, team) - q.y.min(h() - 1 - q.y).min(2))
            };
            if let Some(to) = pick {
                self.move_player(def, to);
                if self.ball == Ball::Loose(to) {
                    self.bounce(to, 0);
                }
                return (true, false);
            }
        }
        let (dx, dy) = ((dp.x - ap.x).signum(), (dp.y - ap.y).signum());
        let cands: [(i32, i32); 3] = if dx != 0 && dy != 0 {
            [(dx, dy), (dx, 0), (0, dy)]
        } else if dx != 0 {
            [(dx, 0), (dx, 1), (dx, -1)]
        } else {
            [(0, dy), (1, dy), (-1, dy)]
        };
        let squares: Vec<Pos> = cands.iter().map(|&x| dp.add(x)).collect();
        if let Some(&to) = squares.iter().filter(|q| q.on_pitch() && self.at(**q).is_none()).min_by_key(|q| q.y.min(h() - 1 - q.y)) {
            self.move_player(def, to);
            if self.ball == Ball::Loose(to) {
                self.bounce(to, 0);
            }
            return (true, false);
        }
        if squares.iter().any(|q| !q.on_pitch()) {
            self.crowd25(def, dp);
            return (true, true);
        }
        // chain push: the occupant of the preferred square first
        if let Some(&to) = squares.iter().min_by_key(|q| q.y.min(h() - 1 - q.y)) {
            if let Some(occ) = self.at(to) {
                if self.push25(dp, occ, None, false).0 && self.at(to).is_none() {
                    self.move_player(def, to);
                    if self.ball == Ball::Loose(to) {
                        self.bounce(to, 0);
                    }
                    return (true, false);
                }
            }
        }
        (false, false)
    }

    /// One BB2025 block. `left` is the blitzer's movement left (Frenzy's second block costs one
    /// square). `chain`: a Ball & Chain block (no Foul Appearance, Trickster or Fend; a team-mate
    /// hit picks the result).
    pub(crate) fn exec_block25(&mut self, att: usize, def: usize, blitz: bool, left: &mut i32, chain: bool) {
        if !chain && !self.foul_appearance(att, def) {
            return;
        }
        if !chain {
            self.react_to_target(att, def);
        }
        self.one_block25(att, def, blitz, chain);
        // Frenzy: a second block on a target still standing next to us
        let a = self.players[att];
        let d = self.players[def];
        let adj = matches!((a.pos, d.pos), (Some(x), Some(y)) if x.dist(y) == 1);
        if a.has(skill::FRENZY) && a.standing() && d.standing() && adj && !self.turnover && !chain {
            if blitz {
                if *left >= 1 {
                    *left -= 1;
                } else {
                    let mut feet = a.has(skill::SURE_FEET);
                    let t = self.gfi_target() + a.has(skill::DRUNKARD) as i32;
                    let ok = self.roll_ok(t) || (std::mem::take(&mut feet) && self.roll_ok(t)) || (self.can_team_reroll(a.team) && self.team_reroll(att) && self.roll_ok(t));
                    if !ok {
                        self.knock_down25(att, Hit::default());
                        return;
                    }
                }
            }
            let n = self.pname(att);
            self.note(|| format!("  {n} is in a frenzy: blocks again"));
            self.one_block25(att, def, blitz, false);
        }
        // Hit and Run: one free square to where no opponent is adjacent
        let a = self.players[att];
        if a.has(skill::HIT_AND_RUN) && !a.has(skill::FRENZY) && a.standing() && !self.turnover && self.opt.run != Some(None) {
            let here = a.pos.unwrap();
            let ok = |q: &Pos| {
                q.on_pitch()
                    && self.at(*q).is_none()
                    && self.ball != Ball::Loose(*q)
                    && !DIRS.iter().any(|x| q.add(*x).on_pitch() && self.at(q.add(*x)).is_some_and(|o| self.players[o].team != a.team && self.players[o].pos.is_some()))
            };
            let chosen = match self.opt.run {
                Some(Some((dx, dy))) => Some(here.add((dx as i32, dy as i32))).filter(|q| ok(q)),
                _ => None,
            };
            let free = chosen.or_else(|| {
                DIRS.iter()
                    .map(|x| here.add(*x))
                    .filter(|q| ok(q))
                    .max_by_key(|q| self.friends_adj(*q, a.team, att) * 4 - GameState::progress(a.team, *q))
            });
            if let Some(q) = free {
                self.move_player(att, q);
                let n = self.pname(att);
                self.note(|| format!("  {n} hits and runs"));
            }
        }
    }

    fn one_block25(&mut self, att: usize, def: usize, blitz: bool, chain: bool) {
        let ap = self.players[att].pos.unwrap();
        let mut bonus = 0;
        let (ast, dst) = (self.players[att].st, self.players[def].st);
        if blitz && self.players[att].has(skill::HORNS) {
            bonus += 1;
        }
        if self.players[att].has(skill::DAUNTLESS) && dst > ast {
            // D6 + ST must beat the target's ST
            let need = (dst - ast + 1).clamp(2, 6);
            if self.roll_ok(need) {
                bonus += dst - ast;
                let n = self.pname(att);
                self.note(|| format!("  {n} is dauntless"));
            }
        }
        let mut dist = self.block_dist25(att, ap, def, blitz, bonus);
        if chain && self.players[def].team == self.players[att].team {
            // a Ball & Chain hitting a team-mate: their coach picks, so the mildest result
            let best = dist.iter().map(|x| x.0).max_by(|a, b| b.value().partial_cmp(&a.value()).unwrap()).unwrap();
            dist = vec![(best, 1.0)];
        }
        self.cheer[self.players[att].team] = false;
        let probs: Vec<f32> = dist.iter().map(|d| d.1).collect();
        let mut eff = dist[self.draw(&probs)].0;
        let team = self.players[att].team;
        if eff.value() < 0.0 && team == self.active {
            if self.can_team_reroll(team) {
                if self.team_reroll(att) {
                    eff = dist[self.draw(&probs)].0;
                }
            } else if self.pro_reroll(att) {
                eff = dist[self.draw(&probs)].0;
            }
        }
        let (an, dn) = (self.pname(att), self.pname(def));
        self.note(|| format!("  {an} blocks {dn}: {:?} / {:?}{}", eff.att, eff.def, if eff.push { ", push" } else { "" }));
        let jug = blitz && self.players[att].has(skill::JUGGERNAUT);
        if eff.push {
            let dp = self.players[def].pos.unwrap();
            let had_ball = self.ball == Ball::Held(def);
            let (moved, crowd) = self.push25(ap, def, Some(att), jug);
            if moved && !crowd {
                let a = self.players[att];
                if a.has(skill::EYE_GOUGE) {
                    self.players[def].flags |= flag::GOUGED;
                }
                let d = self.players[def];
                let fend = d.has(skill::FEND) && d.alert() && !jug && !chain;
                // following up is our choice, unless Frenzy or the target's Taunt makes us
                let forced = a.has(skill::FRENZY) || (d.has(skill::TAUNT) && d.alert());
                let follow = !self.opt.stay || forced;
                if follow && a.standing() && a.flags & flag::ROOTED == 0 && self.at(dp).is_none() && !fend {
                    self.move_player(att, dp);
                    if self.ball == Ball::Loose(dp) {
                        self.bounce(dp, 0);
                    }
                }
                if a.has(skill::STRIP_BALL) && had_ball && self.ball == Ball::Held(def) && !d.has(skill::SURE_HANDS) && !d.has(skill::MONSTROUS_MOUTH) {
                    let to = d.pos.unwrap();
                    self.note(|| "  the ball is stripped".into());
                    self.ball = Ball::Loose(to);
                    self.bounce(to, 0);
                }
            }
        }
        if self.players[def].pos.is_some() {
            match eff.def {
                Fate::Down => {
                    let a = self.players[att];
                    let hit = Hit { by: Some(att), mb: a.has(skill::MIGHTY_BLOW), claws: a.has(skill::CLAWS), block: true, ..Hit::default() };
                    self.knock_down25(def, hit);
                }
                Fate::Prone => {
                    self.knock_down25(def, Hit { prone: true, ..Hit::default() });
                }
                Fate::Up => {}
            }
        }
        if self.players[att].pos.is_some() {
            match eff.att {
                Fate::Down => {
                    self.knock_down25(att, Hit { by: Some(def), ..Hit::default() });
                }
                Fate::Prone => {
                    self.knock_down25(att, Hit { prone: true, ..Hit::default() });
                }
                Fate::Up => {}
            }
        }
    }
}
