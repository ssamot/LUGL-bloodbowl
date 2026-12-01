//! BB2016 as played by botbowl (the Bot Bowl competitions): weather, FAME, the kick-off
//! sequence (botbowl formations, kick placement and scatter, kick-off table, landing,
//! touchback), the BB2016 pass range table and interceptions.
//!
//! Coordinates: our x = 26 - botbowl x, our y = botbowl y - 1. botbowl's home team is our team 0
//! (it attacks our x = 25). The bridge (`bridge/`) uses the same conventions.
//!
//! Choices a coach makes in botbowl are fixed here and the bridge makes the same ones:
//! kicking team sets up `KICK_FORMATION`, receiving team `RECEIVE_FORMATION`, the kick is aimed
//! by `kick_target`, the touchback ball goes to `touchback_player`, the high-kick catcher is
//! `high_kick_player`. Not simulated (the bridge ends those turns at once): the Blitz and Quick
//! Snap kick-off results; Perfect Defence keeps the formation; Get the Ref has no effect.

use crate::game::*;

pub const W_NICE: u8 = 0;
pub const W_SWELTERING: u8 = 1;
pub const W_SUNNY: u8 = 2;
pub const W_RAIN: u8 = 3;
pub const W_BLIZZARD: u8 = 4;
pub const WEATHER_NAMES: [&str; 5] = ["nice", "sweltering heat", "very sunny", "pouring rain", "blizzard"];

pub const KICK_FORMATION: &str = "def_zone";
pub const RECEIVE_FORMATION: &str = "off_wedge";

/// botbowl's pass range table, indexed [|dy|][|dx|]: 1 quick, 2 short, 3 long, 4 bomb, 5 hail mary.
const PASS_MATRIX: [[u8; 14]; 14] = [
    [0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4],
    [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4],
    [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5],
    [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5],
    [2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5],
    [2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5],
    [2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5],
    [3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5],
    [3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5],
    [3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5],
    [3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5],
    [4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5],
    [4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5],
    [4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
];

/// The slots of a formation in the order botbowl's Formation.actions fills them: scrimmage
/// column first, then the rest, by player type (parsed once per formation).
fn formation_slots(name: &str) -> std::rc::Rc<Vec<(char, usize, usize)>> {
    thread_local!(static C: std::cell::RefCell<std::collections::HashMap<String, std::rc::Rc<Vec<(char, usize, usize)>>>> = Default::default());
    if let Some(v) = C.with(|c| c.borrow().get(name).cloned()) {
        return v;
    }
    let text: String = if name.ends_with(".txt") {
        std::fs::read_to_string(name).unwrap_or_else(|e| panic!("formation {name}: {e}"))
    } else {
        formation_text(name).to_string()
    };
    let rows: Vec<Vec<char>> = text.lines().filter(|l| !l.trim().is_empty()).map(|l| l.trim().chars().collect()).collect();
    let order = ['S', 's', 'p', 'b', 'c', 'm', 'a', 'v', 'd', '0', 'x'];
    let ncol = rows[0].len();
    let mut out = vec![];
    let mut used: Vec<(usize, usize)> = vec![];
    for pass in 0..2 {
        for t in order {
            for y in 0..rows.len() {
                let xs: Vec<usize> = if pass == 0 { vec![ncol - 1] } else { (0..ncol).rev().collect() };
                for x in xs {
                    if rows[y][x] != t {
                        continue;
                    }
                    let scrimmage = x == ncol - 1;
                    if (pass == 0) != scrimmage || used.contains(&(x, y)) {
                        continue;
                    }
                    used.push((x, y));
                    out.push((t, x, y));
                }
            }
        }
    }
    let v = std::rc::Rc::new(out);
    C.with(|c| c.borrow_mut().insert(name.to_string(), v.clone()));
    v
}

fn formation_text(name: &str) -> &'static str {
    match name {
        "def_spread" => include_str!("../data/bb2016/formations/def_spread.txt"),
        "def_zone" => include_str!("../data/bb2016/formations/def_zone.txt"),
        "def_boat" => include_str!("../data/bb2016/formations/def_boat.txt"),
        "off_line" => include_str!("../data/bb2016/formations/off_line.txt"),
        _ => include_str!("../data/bb2016/formations/off_wedge.txt"),
    }
}

/// Bresenham line, as botbowl's util.get_line.
fn line(a: (i32, i32), b: (i32, i32)) -> Vec<(i32, i32)> {
    let (mut x1, mut y1) = a;
    let (mut x2, mut y2) = b;
    let steep = (y2 - y1).abs() > (x2 - x1).abs();
    if steep {
        std::mem::swap(&mut x1, &mut y1);
        std::mem::swap(&mut x2, &mut y2);
    }
    let mut swapped = false;
    if x1 > x2 {
        std::mem::swap(&mut x1, &mut x2);
        std::mem::swap(&mut y1, &mut y2);
        swapped = true;
    }
    let dx = x2 - x1;
    let dy = y2 - y1;
    let mut error = (dx as f64 / 2.0) as i32;
    let ystep = if y1 < y2 { 1 } else { -1 };
    let mut y = y1;
    let mut pts = vec![];
    for x in x1..=x2 {
        pts.push(if steep { (y, x) } else { (x, y) });
        error -= dy.abs();
        if error < 0 {
            y += ystep;
            error += dx;
        }
    }
    if swapped {
        pts.reverse();
    }
    pts
}

fn d3(gs: &mut GameState) -> i32 {
    gs.draw(&[1.0 / 3.0; 3]) as i32 + 1
}

fn d6(gs: &mut GameState) -> i32 {
    gs.draw(&[1.0 / 6.0; 6]) as i32 + 1
}

fn twod6(gs: &mut GameState) -> i32 {
    let p: Vec<f32> = (2..=12).map(pmf2d6).collect();
    gs.draw(&p) as i32 + 2
}

impl GameState {
    // ------------------------------------------------------------------ weather

    /// +1 to the target of catches, pick-ups and hand-offs in pouring rain.
    #[inline]
    pub fn rain(&self) -> i32 {
        (rules().edition() && self.weather == W_RAIN) as i32
    }
    /// +1 to the target of passes when very sunny.
    #[inline]
    pub fn sunny(&self) -> i32 {
        (rules().edition() && self.weather == W_SUNNY) as i32
    }
    /// Going for it: 2+, or 3+ in a blizzard.
    #[inline]
    pub fn gfi_target(&self) -> i32 {
        if rules().edition() && self.weather == W_BLIZZARD { 3 } else { 2 }
    }

    fn roll_weather(&mut self) {
        let r = twod6(self);
        self.weather = match r {
            2 => W_SWELTERING,
            3 => W_SUNNY,
            11 => W_RAIN,
            12 => W_BLIZZARD,
            _ => W_NICE,
        };
        let w = WEATHER_NAMES[self.weather as usize];
        self.note(|| format!("  weather: {w}"));
    }

    /// FAME (botbowl's Fans procedure) and the weather, before the first kick-off.
    pub(crate) fn pregame16(&mut self) {
        let fans: Vec<i32> = (0..2).map(|_| twod6(self) + 3).collect();
        let (mx, mn) = (fans[0].max(fans[1]), fans[0].min(fans[1]));
        for t in 0..2 {
            self.fame[t] = if fans[t] == mx { if fans[t] >= 2 * mn { 2 } else if fans[t] > mn { 1 } else { 0 } } else { 0 };
        }
        self.roll_weather();
    }

    /// Sweltering heat: players on the pitch at the end of a drive miss the next one on a 1.
    pub(crate) fn heat16(&mut self) -> Vec<usize> {
        if self.weather != W_SWELTERING {
            return vec![];
        }
        let on: Vec<usize> = self.players.iter().filter(|p| p.pos.is_some()).map(|p| p.id).collect();
        on.into_iter().filter(|_| d6(self) == 1).collect()
    }

    // ------------------------------------------------------------------ passing

    /// Pass band 0 quick .. 3 long bomb (None: hail mary / out of range).
    pub fn pass_band16(from: Pos, to: Pos) -> Option<i32> {
        let (dx, dy) = ((from.x - to.x).abs() as usize, (from.y - to.y).abs() as usize);
        if dx >= 14 || dy >= 14 {
            return None;
        }
        match PASS_MATRIX[dy][dx] {
            0 | 1 => Some(0),
            m @ 2..=4 => Some(m as i32 - 1),
            _ => None,
        }
    }

    /// Whether a pass from `from` to `to` is allowed (range; in a blizzard only quick and short).
    pub fn can_pass16(&self, from: Pos, to: Pos) -> bool {
        match Self::pass_band16(from, to) {
            Some(b) => !(self.weather == W_BLIZZARD && b > 1),
            None => false,
        }
    }

    /// Players of `team` who may try to intercept a pass from `a` to `b` (botbowl's rule).
    pub fn interceptors16(&self, a: Pos, b: Pos, team: usize) -> Vec<usize> {
        let maxd = a.dist(b);
        let mut seen: Vec<Pos> = vec![];
        let mut out = vec![];
        for (x, y) in line((a.x, a.y), (b.x, b.y)) {
            let sq = Pos::new(x, y);
            for d in DIRS.iter().copied().chain(std::iter::once((0, 0))) {
                let n = sq.add(d);
                if !n.on_pitch() || seen.contains(&n) {
                    continue;
                }
                seen.push(n);
                if n.dist(a) > maxd || n.dist(b) > maxd {
                    continue;
                }
                if n.x > a.x.max(b.x) || n.x < a.x.min(b.x) || n.y > a.y.max(b.y) || n.y < a.y.min(b.y) {
                    continue;
                }
                if n == a || n == b {
                    continue;
                }
                if let Some(o) = self.at(n) {
                    if self.players[o].team == team && self.players[o].status == Status::Standing {
                        out.push(o);
                    }
                }
            }
        }
        out
    }

    /// Interception attempt before the pass roll. True if intercepted (turnover).
    pub(crate) fn intercept16(&mut self, passer: usize, a: Pos, b: Pos) -> bool {
        let team = self.players[passer].team;
        let cands = self.interceptors16(a, b, 1 - team);
        // The defending coach picks the interceptor most likely to succeed.
        let best = cands.into_iter().min_by_key(|&o| {
            let p = self.players[o].pos.unwrap();
            self.players[o].ag + self.opp_tz(p, 1 - team)
        });
        let Some(o) = best else { return false };
        let p = self.players[o].pos.unwrap();
        // agility roll with -2: botbowl target 7-AG, natural 6 always succeeds
        let target = (self.players[o].ag + 3 + self.opp_tz(p, 1 - team) + self.rain()).min(6);
        if self.roll_ok(target) {
            self.ball = Ball::Held(o);
            self.turnover = true;
            let (pn, on) = (self.pname(passer), self.pname(o));
            self.note(|| format!("  {on} INTERCEPTS the pass from {pn}"));
            return true;
        }
        false
    }

    // ------------------------------------------------------------------ set-up

    /// botbowl's Formation.actions: scrimmage squares first, then the rest, by player type.
    pub fn setup16(&mut self, team: usize, formation: &str, exclude: &[usize]) {
        let slots = formation_slots(formation);
        let mut avail: Vec<usize> = self.players.iter().filter(|p| p.team == team && p.status == Status::Reserve && !exclude.contains(&p.id)).map(|p| p.id).collect();
        let to_pos = |x: usize, y: usize| -> Pos { Pos::new(if team == 0 { x as i32 } else { 25 - x as i32 }, y as i32) };
        for &(t, x, y) in slots.iter() {
            if avail.is_empty() {
                return;
            }
            let i = self.pick_for_slot(&avail, t);
            let pid = avail.remove(i);
            self.move_player(pid, to_pos(x, y));
            self.players[pid].status = Status::Standing;
        }
    }

    fn pick_for_slot(&self, avail: &[usize], t: char) -> usize {
        let score = |pid: usize| -> f32 {
            let p = &self.players[pid];
            let has = |s| p.has(s) as i32 as f32;
            match t {
                'S' => p.st as f32 + 0.5 * has(skill::BLOCK) - 0.5 * has(skill::SURE_HANDS),
                'm' => p.ma as f32,
                'a' => -(p.ag as f32),
                'v' => p.av as f32,
                's' => has(skill::SURE_HANDS),
                'p' => has(skill::PASS),
                'c' => has(skill::CATCH),
                'b' => has(skill::BLOCK),
                'd' => has(skill::DODGE),
                '0' => -(p.skills.count_ones() as f32),
                'x' => {
                    if p.has(skill::BLOCK) {
                        1.0
                    } else if p.has(skill::PASS) || p.has(skill::CATCH) {
                        0.0
                    } else {
                        0.5
                    }
                }
                _ => 0.0,
            }
        };
        // first maximum, as numpy argmax
        let mut best = 0;
        for i in 1..avail.len() {
            if score(avail[i]) > score(avail[best]) {
                best = i;
            }
        }
        best
    }

    // ------------------------------------------------------------------ kick-off

    /// Where the kicking team aims (in the receiving half, deep and central).
    pub fn kick_target(receiver: usize) -> Pos {
        Pos::new(if receiver == 0 { 5 } else { 20 }, 7)
    }

    fn in_half(receiver: usize, p: Pos) -> bool {
        p.on_pitch() && if receiver == 0 { p.x <= 12 } else { p.x >= 13 }
    }

    /// The receiving player given the ball on a touchback: the standing player furthest back.
    pub fn touchback_player(&self, receiver: usize) -> Option<usize> {
        self.players.iter().filter(|p| p.team == receiver && p.standing()).min_by_key(|p| (Self::progress(receiver, p.pos.unwrap()), p.id)).map(|p| p.id)
    }

    /// High kick: the receiving player (not in a tackle zone) sent under the ball: catchers first,
    /// then the nearest.
    pub fn high_kick_player(&self, receiver: usize, land: Pos) -> Option<usize> {
        self.players
            .iter()
            .filter(|p| p.team == receiver && p.standing() && self.opp_tz(p.pos.unwrap(), receiver) == 0)
            .min_by_key(|p| (!p.has(skill::CATCH) as i32, p.pos.unwrap().dist(land), p.id))
            .map(|p| p.id)
    }

    pub(crate) fn kickoff16(&mut self, kicker: usize, heated: &[usize]) {
        let receiver = 1 - kicker;
        self.setup16(kicker, KICK_FORMATION, heated);
        self.setup16(receiver, RECEIVE_FORMATION, heated);
        // place and scatter (d8 direction, d6 squares)
        let aim = Self::kick_target(receiver);
        let d = DIRS[self.draw(&[0.125; 8])];
        let dist = d6(self);
        let land = Pos::new(aim.x + d.0 * dist, aim.y + d.1 * dist);
        let (kn, rn) = (self.teams[kicker].name, self.teams[receiver].name);
        self.note(|| format!("{kn} kick off to {rn}"));
        // kick-off table while the ball is in the air
        let r = twod6(self);
        let mut high_kick = false;
        match r {
            3 => {
                // Riot: the receiving team's turn counter moves
                let done = self.turn_in_half as i32 / 2;
                let eff = if done >= 7 { -1 } else if done == 0 { 1 } else if d6(self) <= 3 { 1 } else { -1 };
                let t = (self.turn_in_half as i32 + 2 * eff).max(0);
                self.turn_in_half = t as u8;
                self.note(|| format!("  kick-off: riot ({eff:+} turn)"));
            }
            5 => high_kick = true,
            6 | 8 => {
                // Cheering fans (cheerleaders 2) / brilliant coaching (assistant coaches 1)
                let extra = if r == 6 { 2 } else { 1 };
                let rolls: Vec<i32> = (0..2).map(|t| d3(self) + self.fame[t] + extra).collect();
                let mx = rolls[0].max(rolls[1]);
                for t in 0..2 {
                    if rolls[t] == mx {
                        self.teams[t].rerolls_left += 1;
                    }
                }
                self.note(|| format!("  kick-off: {} (extra re-roll)", if r == 6 { "cheering fans" } else { "brilliant coaching" }));
            }
            7 => {
                self.roll_weather();
            }
            11 => {
                // Throw a rock: lowest d3+FAME team(s) lose a random player to an injury roll
                let rolls: Vec<i32> = (0..2).map(|t| d3(self) + self.fame[t]).collect();
                let mn = rolls[0].min(rolls[1]);
                for t in 0..2 {
                    if rolls[t] == mn {
                        let on: Vec<usize> = self.players.iter().filter(|p| p.team == t && p.pos.is_some()).map(|p| p.id).collect();
                        if !on.is_empty() {
                            let k = self.draw(&vec![1.0 / on.len() as f32; on.len()]);
                            self.injure16(on[k]);
                        }
                    }
                }
            }
            12 => {
                // Pitch invasion: every player on the pitch is stunned on d6 + opposing FAME >= 6
                let on: Vec<usize> = self.players.iter().filter(|p| p.pos.is_some()).map(|p| p.id).collect();
                for pid in on {
                    let t = self.players[pid].team;
                    let roll = d6(self);
                    if roll != 1 && roll + self.fame[1 - t] >= 6 {
                        self.players[pid].status = Status::Stunned(self.global_turn);
                    }
                }
                self.note(|| "  kick-off: pitch invasion".into());
            }
            _ => {}
        }
        if !Self::in_half(receiver, land) {
            self.touchback(receiver);
            return;
        }
        if high_kick && self.at(land).is_none() {
            if let Some(pid) = self.high_kick_player(receiver, land) {
                self.move_player(pid, land);
            }
        }
        match self.at(land) {
            Some(_) => self.ball_arrives(land, 1, 0),
            None => {
                self.ball = Ball::Loose(land);
                self.bounce(land, 0);
            }
        }
        // ball ends outside the receiving half (or out of play): touchback
        match self.ball {
            Ball::Loose(p) if !Self::in_half(receiver, p) => self.touchback(receiver),
            Ball::Out => self.touchback(receiver),
            Ball::Held(c) if self.players[c].team != receiver || !Self::in_half(receiver, self.players[c].pos.unwrap()) => self.touchback(receiver),
            _ => {}
        }
    }

    /// Injury roll without an armour roll (thrown rock).
    fn injure16(&mut self, pid: usize) {
        let p_cas = p2d6_ge(10);
        let p_stun = 1.0 - p2d6_ge(8);
        let inj = self.draw(&[p_stun, 1.0 - p_stun - p_cas, p_cas]);
        let n = self.pname(pid);
        let had_ball = self.ball == Ball::Held(pid);
        let pos = self.players[pid].pos;
        match inj {
            0 => self.players[pid].status = Status::Stunned(self.global_turn),
            1 => self.remove_player(pid, Status::Ko),
            _ => {
                let t = self.players[pid].team;
                self.remove_player(pid, Status::Cas);
                self.stats.casualties_caused[1 - t] += 1;
            }
        }
        self.note(|| format!("  kick-off: a rock hits {n}"));
        if had_ball {
            if let Some(p) = pos {
                self.ball = Ball::Loose(p);
                self.bounce(p, 0);
            }
        }
    }
}
