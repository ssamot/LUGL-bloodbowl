//! BB2025 action generation for the special actions (fouls, Stab and the like, Throw / Kick
//! Team-mate, bombs, Ball & Chain, punts) and the stock bot's values for them.

use super::special::Spec;
use crate::actions::{reach, Cand, Reach};
use crate::game::*;

/// The best square next to `tp` to reach (probability), and its path.
fn approach(gs: &GameState, r: &Reach, tp: Pos) -> Option<(Vec<Pos>, f32)> {
    let mut best: Option<(Pos, f32)> = None;
    for d in DIRS {
        let q = tp.add(d);
        if !q.on_pitch() || r.p(q) <= 0.3 || (r.best_k[q.idx()] as i32) >= r.max_steps {
            continue;
        }
        if best.map_or(true, |(_, bp)| r.p(q) > bp) {
            best = Some((q, r.p(q)));
        }
    }
    let _ = gs;
    best.map(|(q, p)| (r.path_to(q), p))
}

/// Squares around the ball or ahead of the thrower for a team-mate throw: the furthest forward
/// square with no markers, the furthest forward square, the end zone square for a carrier.
fn throw_targets(gs: &GameState, from: Pos, team: usize, carrier: bool) -> Vec<Pos> {
    let mut sq: Vec<(i32, Pos)> = vec![];
    for i in 0..NSQ {
        let q = Pos::from_idx(i);
        if !q.on_pitch() || gs.at(q).is_some() {
            continue;
        }
        match GameState::pass_band(from.euclid(q)) {
            Some(b) if b <= 1 => {}
            _ => continue,
        }
        let prog = GameState::progress(team, q);
        sq.push((prog * 4 - 6 * gs.opp_tz(q, team), q));
    }
    sq.sort_by_key(|x| -x.0);
    let mut out: Vec<Pos> = sq.iter().take(2).map(|x| x.1).collect();
    if carrier {
        if let Some(q) = sq.iter().map(|x| x.1).filter(|q| GameState::in_endzone(team, *q)).min_by_key(|q| gs.opp_tz(*q, team)) {
            out.push(q);
        }
    }
    if let Ball::Loose(b) = gs.ball {
        if let Some(q) = sq.iter().map(|x| x.1).min_by_key(|q| q.dist(b) * 4 + gs.opp_tz(*q, team)) {
            out.push(q);
        }
    }
    out.dedup();
    out
}

/// Extra BB2025 actions for player `pid` (activatable).
pub fn extra_actions(gs: &GameState, pid: usize, out: &mut Vec<Cand>) {
    let team = gs.active;
    let pl = &gs.players[pid];
    let ts = &gs.teams[team];
    let pos = pl.pos.unwrap();
    let standing = pl.status == Status::Standing;
    let can_move = gs.can_move25(pid);
    let r = reach(gs, pid);
    // fouls: one candidate per Prone / Stunned opponent in reach
    if !ts.foul_used && !pl.has(skill::BALL_AND_CHAIN) {
        for o in &gs.players {
            if o.team == team || !matches!(o.status, Status::Prone | Status::Stunned(_)) {
                continue;
            }
            let tp = o.pos.unwrap();
            if standing && pos.dist(tp) == 1 {
                out.push(Cand { action: Action::Foul { pid, path: vec![], target: o.id }, p_move: 1.0 });
            } else if can_move && pos.dist(tp) <= r.max_steps + 1 {
                if let Some((path, p)) = approach(gs, &r, tp) {
                    out.push(Cand { action: Action::Foul { pid, path, target: o.id }, p_move: p });
                }
            }
        }
    }
    // special actions on standing opponents (adjacent, or as the Blitz)
    for k in Spec::ALL {
        if !pl.has(k.skill()) {
            continue;
        }
        for o in &gs.players {
            if o.team == team || !o.standing() {
                continue;
            }
            let tp = o.pos.unwrap();
            if standing && pos.dist(tp) == 1 {
                out.push(Cand { action: Action::Special { pid, path: vec![], target: o.id, kind: k }, p_move: 1.0 });
            } else if can_move && (k == Spec::Gaze || !ts.blitz_used) && pos.dist(tp) <= r.max_steps + 1 {
                if let Some((path, p)) = approach(gs, &r, tp) {
                    out.push(Cand { action: Action::Special { pid, path, target: o.id, kind: k }, p_move: p });
                }
            }
        }
    }
    // Throw / Kick Team-mate: from here, or after a move next to a team-mate with Right Stuff
    for kick in [false, true] {
        let (has, used) = if kick { (pl.has(skill::KICK_TEAM_MATE), ts.ktm_used) } else { (pl.has(skill::THROW_TEAM_MATE), ts.ttm_used) };
        if !has || used || pl.status != Status::Standing {
            continue;
        }
        for m in &gs.players {
            if m.team != team || m.id == pid || !m.has(skill::RIGHT_STUFF) || m.pos.is_none() || matches!(m.status, Status::Reserve | Status::Ko | Status::Cas) {
                continue;
            }
            let mp = m.pos.unwrap();
            let (path, from, p) = if pos.dist(mp) == 1 {
                (vec![], pos, 1.0)
            } else if can_move && pos.dist(mp) <= r.max_steps + 1 {
                match approach(gs, &r, mp) {
                    Some((path, p)) if p >= 0.5 => {
                        let f = *path.last().unwrap();
                        (path, f, p)
                    }
                    _ => continue,
                }
            } else {
                continue;
            };
            for to in throw_targets(gs, from, team, gs.ball == Ball::Held(m.id)) {
                out.push(Cand { action: Action::Throw { pid, path: path.clone(), thrown: m.id, to, kick }, p_move: p });
            }
        }
    }
    // Hail Mary at an empty square: deep, near our players, and next to the loose ball
    if pl.has(skill::HAIL_MARY_PASS) && !ts.pass_used && gs.ball == Ball::Held(pid) && standing && !pl.has(skill::MY_BALL) {
        let mut sq: Vec<(i32, Pos)> = vec![];
        for i in 0..NSQ {
            let q = Pos::from_idx(i);
            if !q.on_pitch() || gs.at(q).is_some() || q.dist(pos) < 4 {
                continue;
            }
            let mates = gs.players.iter().filter(|o| o.team == team && o.id != pid && o.standing() && o.pos.is_some_and(|x| x.dist(q) <= 2)).count() as i32;
            if mates == 0 {
                continue;
            }
            sq.push((mates * 6 + GameState::progress(team, q) - 3 * gs.opp_tz(q, team), q));
        }
        sq.sort_by_key(|x| -x.0);
        for (_, q) in sq.iter().take(2) {
            out.push(Cand { action: Action::HailMary { pid, path: vec![], to: *q }, p_move: 1.0 });
        }
    }
    // bombs: the squares hitting the most opponents
    if pl.has(skill::BOMBARDIER) && !ts.bomb_used && standing {
        let mut best: Vec<(i32, Pos)> = vec![];
        for o in &gs.players {
            if o.team == team || !o.standing() {
                continue;
            }
            let q = o.pos.unwrap();
            if GameState::pass_band(pos.euclid(q)).is_none() || q.dist(pos) <= 1 {
                continue;
            }
            let mut v = 0;
            for d in DIRS {
                if let Some(x) = Some(q.add(d)).filter(|x| x.on_pitch()).and_then(|x| gs.at(x)) {
                    v += if gs.players[x].team == team { -2 } else { 1 };
                }
            }
            best.push((v * 2 + 4 + 6 * (gs.ball == Ball::Held(o.id)) as i32, q));
        }
        best.sort_by_key(|x| -x.0);
        for (_, q) in best.iter().take(2) {
            out.push(Cand { action: Action::Bomb { pid, to: *q }, p_move: 1.0 });
        }
    }
    if pl.has(skill::PUNT) && !ts.bomb_used && gs.ball == Ball::Held(pid) && standing {
        out.push(Cand { action: Action::Punt { pid, path: vec![] }, p_move: 1.0 });
    }
}

/// The stock bot's value of a BB2025 special action (in the units of `agents::scripted_value`).
pub fn stock_value(gs: &GameState, c: &Cand) -> f32 {
    let team = gs.active;
    let carrier_of = |o: usize| (gs.ball == Ball::Held(o)) as i32 as f32;
    let p = c.p_move;
    match &c.action {
        Action::Foul { pid, target, .. } => {
            let mine = gs.ball == Ball::Held(*pid);
            let dirty = gs.players[*pid].has(skill::DIRTY_PLAYER) as i32 as f32;
            let v = gs.players[*target].av as f32;
            (0.7 + 0.6 * dirty - 0.25 * (v - 8.0)) * p - if mine { 6.0 } else { 0.4 } - 3.0 * (1.0 - p)
        }
        Action::Special { target, kind, path, .. } => {
            let tc = carrier_of(*target);
            let base = match kind {
                Spec::Stab => 1.2 + 3.0 * tc,
                Spec::Vomit => 1.0 + 3.0 * tc,
                Spec::Fire => 1.5 + 4.0 * tc,
                Spec::Gaze => 0.6 + 3.0 * tc + 0.8 * (gs.opp_tz(gs.players[*target].pos.unwrap(), 1 - team) > 0) as i32 as f32,
                Spec::Chainsaw => 2.5 + 4.0 * tc,
                Spec::Chomp => 0.3 + 2.5 * tc,
            };
            base * p - 6.0 * (1.0 - p) - if path.is_empty() { 0.0 } else { 0.5 }
        }
        Action::Throw { thrown, to, .. } => {
            let from = gs.players[*thrown].pos.unwrap();
            let gain = (GameState::progress(team, *to) - GameState::progress(team, from)) as f32;
            let carrier = carrier_of(*thrown);
            let td = (carrier > 0.0 && GameState::in_endzone(team, *to)) as i32 as f32;
            let loose = matches!(gs.ball, Ball::Loose(b) if b.dist(*to) <= 1) as i32 as f32;
            0.08 * gain + 12.0 * td + 3.0 * loose - 1.2 - 4.0 * carrier * (1.0 - td)
        }
        Action::Bomb { to, .. } => {
            let mut v = -0.5;
            for o in &gs.players {
                if let Some(q) = o.pos {
                    let d = q.dist(*to);
                    let w = if d == 0 { 1.0 } else if d == 1 { 0.5 } else { 0.0 };
                    v += w * if o.team == team { -2.5 } else { 1.5 + 3.0 * carrier_of(o.id) };
                }
            }
            v
        }
        Action::Chain { .. } => 1.0,
        Action::Punt { .. } => -2.0,
        Action::HailMary { to, .. } => {
            let mates = gs.players.iter().filter(|o| o.team == team && o.standing() && o.pos.is_some_and(|x| x.dist(*to) <= 1)).count() as f32;
            0.2 * mates - 3.0
        }
        _ => 0.0,
    }
}
