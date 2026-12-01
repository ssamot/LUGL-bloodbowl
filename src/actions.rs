//! Pathfinding and macro-action generation.
//!
//! Instead of exposing single-square steps (which is what makes Blood Bowl's
//! branching factor explode), each candidate action is a full activation:
//! "move this player to that square along the safest path", "blitz that player",
//! and so on. Move destinations are pruned to a small set of tactically
//! meaningful squares per player.

use crate::game::*;

pub const MAXS: usize = 12;

pub struct Reach {
    #[allow(dead_code)]
    pub start: Pos,
    pub budget: i32,
    pub max_steps: i32,
    /// Best success probability of reaching each square (0 = unreachable).
    pub best: Vec<f32>,
    /// Step count of that best path.
    pub best_k: Vec<u8>,
    pred: Vec<i16>,
}

impl Reach {
    pub fn path_to(&self, dest: Pos) -> Vec<Pos> {
        let mut k = self.best_k[dest.idx()] as usize;
        let mut out = Vec::with_capacity(k);
        let mut cur = dest.idx();
        while k > 0 {
            out.push(Pos::from_idx(cur));
            let prev = self.pred[k * NSQ + cur] as usize;
            // a BB2025 jump spans two layers
            k -= Pos::from_idx(prev).dist(Pos::from_idx(cur)).max(1) as usize;
            cur = prev;
        }
        out.reverse();
        out
    }
    #[inline]
    pub fn p(&self, q: Pos) -> f32 {
        self.best[q.idx()]
    }
}

/// Layered search keeping, for every square, the safest way to get there.
/// Dodge rolls use the destination's tackle zones; rush rolls are 2+.
pub fn reach(gs: &GameState, pid: usize) -> Reach {
    let pl = &gs.players[pid];
    let start = pl.pos.unwrap();
    let team = pl.team;
    let budget = (pl.ma - if pl.status == Status::Prone { 3 } else { 0 }).max(0);
    let rush = if pl.has(skill::SPRINT) { 3 } else { 2 };
    let max_steps = (budget + rush).min(MAXS as i32);
    let mut best = vec![0.0f32; NSQ];
    let mut best_k = vec![0u8; NSQ];
    let mut pred = vec![-1i16; (MAXS + 1) * NSQ];
    let is_carrier = gs.ball == Ball::Held(pid);
    let loose = if let Ball::Loose(b) = gs.ball { Some(b) } else { None };
    let b25 = rules().bb2025;
    let p_rush = p_with_rr(if b25 && pl.has(skill::DRUNKARD) { 4.0 / 6.0 } else { 5.0 / 6.0 }, pl.has(skill::SURE_FEET));
    let dodge = pl.has(skill::DODGE);
    if b25 && !gs.can_move25(pid) {
        return Reach { start, budget, max_steps: 0, best, best_k, pred };
    }
    // opposing tackle zones on every square (opponents do not move during the move)
    let mut tz = [0u8; NSQ];
    for o in &gs.players {
        if o.team != team && o.status == Status::Standing && o.alert() {
            if let Some(op) = o.pos {
                for d in DIRS {
                    let q = op.add(d);
                    if q.on_pitch() {
                        tz[q.idx()] += 1;
                    }
                }
            }
        }
    }
    let ag = pl.ag;
    let dodge_p: [f32; 9] = std::array::from_fn(|n| p_with_rr(p_test(ag + n as i32), dodge));
    // BB2025: markers that count for a dodge (no Titchy; none for Stunty), Prehensile Tail
    let (mut tzd, mut tail) = ([0u8; NSQ], [false; NSQ]);
    let jumper = b25 && (pl.has(skill::LEAP) || pl.has(skill::POGO));
    if b25 {
        for o in &gs.players {
            if o.team != team && o.has_tz() {
                let op = o.pos.unwrap();
                for d in DIRS {
                    let q = op.add(d);
                    if q.on_pitch() {
                        if !o.has(skill::TITCHY) && !pl.has(skill::STUNTY) {
                            tzd[q.idx()] += 1;
                        }
                        tail[q.idx()] |= o.has(skill::PREHENSILE_TAIL);
                    }
                }
            }
        }
    }
    let titchy = (b25 && pl.has(skill::TITCHY)) as i32;
    let dodge25 = |sq: usize, ni: usize| -> f32 { p_with_rr(p_test(ag + tzd[ni] as i32 + tail[sq] as i32 - titchy), dodge) };
    // jumps landing two layers later: (square, probability, from)
    let mut pend: Vec<Vec<(usize, f32, usize)>> = if b25 { vec![vec![]; max_steps as usize + 3] } else { vec![] };
    best[start.idx()] = 1.0;
    let mut frontier: Vec<(usize, f32)> = vec![(start.idx(), 1.0)];
    let mut next_p = vec![0.0f32; NSQ];
    for k in 1..=max_steps as usize {
        let mut next: Vec<usize> = vec![];
        for &(sq, p) in &frontier {
            let cur = Pos::from_idx(sq);
            if Some(cur) == loose && sq != start.idx() {
                continue; // stop on the ball: picking up ends the action
            }
            if is_carrier && GameState::in_endzone(team, cur) && sq != start.idx() {
                continue;
            }
            let leave_tz = tz[sq] > 0;
            for d in DIRS {
                let nb = cur.add(d);
                if !nb.on_pitch() {
                    continue;
                }
                let ni = nb.idx();
                if let Some(o) = gs.at(nb) {
                    if o != pid {
                        continue;
                    }
                }
                let mut q = p;
                if k as i32 > budget {
                    q *= p_rush;
                }
                if leave_tz {
                    q *= if b25 { dodge25(sq, ni) } else { dodge_p[tz[ni] as usize] };
                }
                if q > best[ni] + 1e-6 && q > next_p[ni] {
                    if next_p[ni] == 0.0 {
                        next.push(ni);
                    }
                    next_p[ni] = q;
                    pred[k * NSQ + ni] = sq as i16;
                }
            }
        }
        // BB2025 jumps from this layer (over a Prone / Stunned player, or anything with Leap / Pogo)
        if b25 && (k + 1) as i32 <= max_steps {
            for &(sq, p) in &frontier {
                let cur = Pos::from_idx(sq);
                if (Some(cur) == loose || (is_carrier && GameState::in_endzone(team, cur))) && sq != start.idx() {
                    continue;
                }
                for d in DIRS {
                    let mid = cur.add(d);
                    if !mid.on_pitch() {
                        continue;
                    }
                    let over_down = gs.at(mid).is_some_and(|o| matches!(gs.players[o].status, Status::Prone | Status::Stunned(_)));
                    if !(jumper || over_down) {
                        continue;
                    }
                    for e in DIRS {
                        let l = mid.add(e);
                        if !l.on_pitch() || l.dist(cur) != 2 || gs.at(l).is_some() {
                            continue;
                        }
                        let n = tz[sq].max(tz[l.idx()]) as i32;
                        let n = if pl.has(skill::POGO) { 0 } else if pl.has(skill::LEAP) && n > 1 { n - 1 } else { n };
                        let mut q = p * p_test(ag + n + tail[sq] as i32);
                        for step in [k, k + 1] {
                            if step as i32 > budget {
                                q *= p_rush;
                            }
                        }
                        pend[k + 1].push((l.idx(), q, sq));
                    }
                }
            }
        }
        // jumps landing on this layer
        if b25 {
            for &(ni, q, from) in &pend[k] {
                if q > best[ni] + 1e-6 && q > next_p[ni] {
                    if next_p[ni] == 0.0 {
                        next.push(ni);
                    }
                    next_p[ni] = q;
                    pred[k * NSQ + ni] = from as i16;
                }
            }
        }
        frontier.clear();
        for ni in next {
            let q = next_p[ni];
            next_p[ni] = 0.0;
            if q > best[ni] {
                best[ni] = q;
                best_k[ni] = k as u8;
                frontier.push((ni, q));
            }
        }
        if frontier.is_empty() && pend.get(k + 1).map_or(true, |v| v.is_empty()) {
            break;
        }
    }
    best[start.idx()] = 0.0; // staying put is not a move
    Reach { start, budget, max_steps, best, best_k, pred }
}

/// One legal macro action plus the success probability of its movement part.
#[derive(Clone, Debug)]
pub struct Cand {
    pub action: Action,
    pub p_move: f32,
}

fn push_unique(v: &mut Vec<Pos>, p: Option<Pos>) {
    if let Some(p) = p {
        if !v.contains(&p) {
            v.push(p);
        }
    }
}

/// Pick a handful of meaningful destinations for a player.
fn select_moves(gs: &GameState, pid: usize, r: &Reach) -> Vec<Pos> {
    let team = gs.players[pid].team;
    let prog = |p: Pos| GameState::progress(team, p);
    let reach: Vec<(Pos, f32)> =
        (0..NSQ).filter(|&i| r.best[i] > 0.05).map(|i| (Pos::from_idx(i), r.best[i])).collect();
    if reach.is_empty() {
        return vec![];
    }
    let mut picks: Vec<Pos> = vec![];
    // argmax helper over squares with p >= min_p
    let best_by = |min_p: f32, key: &dyn Fn(Pos, f32) -> f32| -> Option<Pos> {
        reach
            .iter()
            .filter(|(_, p)| *p >= min_p)
            .max_by(|a, b| key(a.0, a.1).partial_cmp(&key(b.0, b.1)).unwrap())
            .map(|x| x.0)
    };
    let carrier = gs.carrier();
    let ball = gs.ball_pos();
    if let Ball::Loose(b) = gs.ball {
        if r.p(b) > 0.0 {
            picks.push(b);
        }
    }
    if carrier == Some(pid) {
        push_unique(&mut picks, best_by(0.05, &|q, p| if GameState::in_endzone(team, q) { p } else { -1.0 }).filter(|q| GameState::in_endzone(team, *q)));
        push_unique(&mut picks, best_by(0.99, &|q, _| prog(q) as f32));
        push_unique(&mut picks, best_by(0.7, &|q, _| prog(q) as f32));
        push_unique(&mut picks, best_by(0.9, &|q, _| prog(q) as f32 + 2.0 * gs.friends_adj(q, team, pid) as f32 - 3.0 * gs.opp_tz(q, team) as f32));
        push_unique(&mut picks, best_by(0.99, &|q, _| -(gs.opp_tz(q, team) as f32) * 10.0 + gs.friends_adj(q, team, pid) as f32 * 3.0 - prog(q) as f32 * 0.1));
    } else {
        push_unique(&mut picks, best_by(0.99, &|q, _| prog(q) as f32));
        push_unique(&mut picks, best_by(0.75, &|q, _| prog(q) as f32));
        if let Some(c) = carrier {
            let cp = gs.players[c].pos.unwrap();
            if gs.players[c].team == team {
                // Cage corners / support around our carrier.
                let mut adj: Vec<(Pos, f32)> = reach.iter().copied().filter(|(q, _)| q.dist(cp) == 1).collect();
                let key = |x: &(Pos, f32)| x.1 + 0.02 * prog(x.0) as f32;
                adj.sort_by(|a, b| key(b).partial_cmp(&key(a)).unwrap());
                for (q, _) in adj.iter().take(2) {
                    push_unique(&mut picks, Some(*q));
                }
                // Screen ahead of the carrier.
                push_unique(&mut picks, best_by(0.8, &|q, p| if (2..=3).contains(&q.dist(cp)) && prog(q) > prog(cp) { p + 0.05 * prog(q) as f32 } else { -1.0 }).filter(|q| (2..=3).contains(&q.dist(cp)) && prog(*q) > prog(cp)));
            } else {
                // Mark the opposing carrier, and get goal-side of it.
                let mut adj: Vec<(Pos, f32)> = reach.iter().copied().filter(|(q, _)| q.dist(cp) == 1).collect();
                adj.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                for (q, _) in adj.iter().take(2) {
                    push_unique(&mut picks, Some(*q));
                }
                push_unique(&mut picks, best_by(0.8, &|q, p| if (1..=3).contains(&q.dist(cp)) && prog(q) < prog(cp) { p - 0.1 * q.dist(cp) as f32 } else { -9.0 }).filter(|q| (1..=3).contains(&q.dist(cp)) && prog(*q) < prog(cp)));
            }
        }
        if let (Some(b), None) = (ball, carrier) {
            // Get close to a loose ball without standing on it.
            let mut near: Vec<(Pos, f32)> = reach.iter().copied().filter(|(q, _)| q.dist(b) == 1).collect();
            near.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            if let Some((q, _)) = near.first() {
                push_unique(&mut picks, Some(*q));
            }
        }
        if let Some(b) = ball {
            push_unique(&mut picks, best_by(0.9, &|q, p| -(q.dist(b) as f32) + p));
        }
        // Defensive depth: safe square nearest our own end zone line.
        push_unique(&mut picks, best_by(0.99, &|q, _| -(prog(q) as f32) - 0.3 * (q.y - h() / 2).abs() as f32));
    }
    picks
}

/// Range check for a pass (BB2016 range table and blizzard rule, or the BB2020 ruler).
pub fn can_pass(gs: &GameState, from: Pos, to: Pos) -> bool {
    if rules().bb2016 {
        gs.can_pass16(from, to)
    } else {
        // BB2025 blizzard: Quick and Short passes only
        GameState::pass_band(from.euclid(to)).is_some_and(|b| !(rules().bb2025 && gs.weather == crate::bb16::W_BLIZZARD && b > 1))
    }
}

/// BB2016: the best square to move to before passing to `tp`: reachable without much risk,
/// shortest pass band, then fewest tackle zones, then most likely to get there.
fn pass_origin(gs: &GameState, pid: usize, r: &Reach, tp: Pos) -> Option<(Pos, f32)> {
    let team = gs.players[pid].team;
    let here = gs.players[pid].pos.unwrap();
    let mut best: Option<((i32, i32, i32), Pos, f32)> = None;
    for i in 0..NSQ {
        let p = r.best[i];
        if p < 0.6 {
            continue;
        }
        let q = Pos::from_idx(i);
        if q == here || !q.on_pitch() || !gs.can_pass16(q, tp) || gs.at(q).is_some() {
            continue;
        }
        let band = GameState::pass_band16(q, tp).unwrap_or(9);
        let key = (band, gs.opp_tz(q, team), -((p * 1000.0) as i32));
        if best.as_ref().map_or(true, |b| key < b.0) {
            best = Some((key, q, p));
        }
    }
    best.map(|b| (b.1, b.2))
}

/// Every legal macro action for the active team (EndTurn first).
pub fn legal_actions(gs: &GameState) -> Vec<Cand> {
    let mut out = vec![Cand { action: Action::EndTurn, p_move: 1.0 }];
    if gs.game_over {
        return out;
    }
    let team = gs.active;
    let ts = &gs.teams[team];
    let carrier = gs.carrier();
    // (target, attacker, path, p, score)
    let mut blitzes: Vec<(usize, Cand, f32)> = vec![];
    for pid in 0..gs.players.len() {
        if !gs.activatable(pid) {
            continue;
        }
        let pl = &gs.players[pid];
        let pos = pl.pos.unwrap();
        let b25 = rules().bb2025;
        if b25 && pl.has(skill::BALL_AND_CHAIN) {
            out.push(Cand { action: Action::Chain { pid }, p_move: 1.0 });
            continue;
        }
        let r = reach(gs, pid);
        let no_ball = b25 && pl.has(skill::NO_BALL);
        for dest in select_moves(gs, pid, &r) {
            if no_ball && gs.ball == Ball::Loose(dest) {
                continue;
            }
            out.push(Cand { action: Action::Move { pid, path: r.path_to(dest) }, p_move: r.p(dest) });
        }
        if b25 {
            crate::bb25::stock::extra_actions(gs, pid, &mut out);
        }
        if pl.status == Status::Standing || (b25 && pl.has(skill::JUMP_UP)) {
            for d in DIRS {
                let q = pos.add(d);
                if !q.on_pitch() {
                    continue;
                }
                if let Some(o) = gs.at(q) {
                    if gs.players[o].team != team && gs.players[o].standing() {
                        out.push(Cand { action: Action::Block { pid, target: o }, p_move: 1.0 });
                    }
                }
            }
        }
        if !ts.blitz_used {
            for o in 0..gs.players.len() {
                let op = &gs.players[o];
                if op.team == team || !op.standing() {
                    continue;
                }
                let tp = op.pos.unwrap();
                let dist = pos.dist(tp);
                if dist <= 1 || dist > r.max_steps + 1 {
                    continue;
                }
                let mut bestsq: Option<(Pos, f32)> = None;
                for d in DIRS {
                    let q = tp.add(d);
                    if !q.on_pitch() || r.p(q) <= 0.0 || r.best_k[q.idx()] as i32 + 1 > r.max_steps {
                        continue;
                    }
                    let mut p = r.p(q);
                    if r.best_k[q.idx()] as i32 + 1 > r.budget {
                        p *= p_with_rr(5.0 / 6.0, pl.has(skill::SURE_FEET));
                    }
                    if bestsq.map_or(true, |(_, bp)| p > bp) {
                        bestsq = Some((q, p));
                    }
                }
                if let Some((q, p)) = bestsq {
                    let (n, mine) = gs.block_dice(pid, q, o);
                    let quality = if mine { n as f32 } else { -(n as f32) };
                    let carrier_bonus = if carrier == Some(o) { 3.0 } else { 0.0 };
                    blitzes.push((
                        o,
                        Cand { action: Action::Blitz { pid, path: r.path_to(q), target: o }, p_move: p },
                        p * (2.0 + quality) + carrier_bonus,
                    ));
                }
            }
        }
        if carrier == Some(pid) && !(b25 && pl.has(skill::MY_BALL)) {
            for o in 0..gs.players.len() {
                let op = &gs.players[o];
                if o == pid || op.team != team || !op.standing() {
                    continue;
                }
                let tp = op.pos.unwrap();
                if !ts.pass_used {
                    if pl.status == Status::Standing && (can_pass(gs, pos, tp) || (b25 && pl.has(skill::HAIL_MARY_PASS))) {
                        out.push(Cand { action: Action::Pass { pid, path: vec![], target: o }, p_move: 1.0 });
                    }
                    if rules().edition() {
                        if let Some((q, p)) = pass_origin(gs, pid, &r, tp) {
                            out.push(Cand { action: Action::Pass { pid, path: r.path_to(q), target: o }, p_move: p });
                        }
                    }
                }
                if !ts.handoff_used {
                    if pos.dist(tp) == 1 && pl.status == Status::Standing {
                        out.push(Cand { action: Action::HandOff { pid, path: vec![], target: o }, p_move: 1.0 });
                    } else {
                        let mut bestsq: Option<(Pos, f32)> = None;
                        for d in DIRS {
                            let q = tp.add(d);
                            if q.on_pitch() && r.p(q) > 0.05 && bestsq.map_or(true, |(_, bp)| r.p(q) > bp) {
                                bestsq = Some((q, r.p(q)));
                            }
                        }
                        if let Some((q, p)) = bestsq {
                            out.push(Cand { action: Action::HandOff { pid, path: r.path_to(q), target: o }, p_move: p });
                        }
                    }
                }
            }
        }
    }
    // Keep the two most promising blitzers per target.
    blitzes.sort_by(|a, b| a.0.cmp(&b.0).then(b.2.partial_cmp(&a.2).unwrap()));
    let mut last = usize::MAX;
    let mut cnt = 0;
    for (t, c, _) in blitzes {
        if t != last {
            last = t;
            cnt = 0;
        }
        if cnt < 2 {
            out.push(c);
            cnt += 1;
        }
    }
    if rules().bb2025 {
        // the choices made in advance (follow up or not, Grab squares, ...)
        crate::bb25::options::options(gs, &mut out);
    }
    out
}

/// Every legal macro action, with no pruning: every reachable destination square for every
/// player (via its safest, then shortest, path), every block, every blitz from every reachable
/// square next to every target, every pass, and every hand-off from every reachable square.
pub fn all_actions(gs: &GameState) -> Vec<Cand> {
    let mut out = vec![Cand { action: Action::EndTurn, p_move: 1.0 }];
    if gs.game_over {
        return out;
    }
    let team = gs.active;
    let ts = &gs.teams[team];
    let carrier = gs.carrier();
    for pid in 0..gs.players.len() {
        if !gs.activatable(pid) {
            continue;
        }
        let pl = &gs.players[pid];
        let pos = pl.pos.unwrap();
        if rules().bb2025 {
            if pl.has(skill::BALL_AND_CHAIN) {
                out.push(Cand { action: Action::Chain { pid }, p_move: 1.0 });
                continue;
            }
            crate::bb25::stock::extra_actions(gs, pid, &mut out);
        }
        let r = reach(gs, pid);
        for i in 0..NSQ {
            if r.best[i] > 0.0 {
                let q = Pos::from_idx(i);
                out.push(Cand { action: Action::Move { pid, path: r.path_to(q) }, p_move: r.best[i] });
            }
        }
        let standing = pl.status == Status::Standing;
        for o in 0..gs.players.len() {
            let op = &gs.players[o];
            if !op.standing() {
                continue;
            }
            let tp = op.pos.unwrap();
            if op.team != team {
                if standing && pos.dist(tp) == 1 {
                    out.push(Cand { action: Action::Block { pid, target: o }, p_move: 1.0 });
                }
                if !ts.blitz_used && pos.dist(tp) > 1 && pos.dist(tp) <= r.max_steps + 1 {
                    for d in DIRS {
                        let q = tp.add(d);
                        if q.on_pitch() && r.p(q) > 0.0 && (r.best_k[q.idx()] as i32) < r.max_steps {
                            out.push(Cand { action: Action::Blitz { pid, path: r.path_to(q), target: o }, p_move: r.p(q) });
                        }
                    }
                }
            } else if carrier == Some(pid) && o != pid {
                if !ts.pass_used {
                    if standing && can_pass(gs, pos, tp) {
                        out.push(Cand { action: Action::Pass { pid, path: vec![], target: o }, p_move: 1.0 });
                    }
                    if rules().edition() {
                        if let Some((q, p)) = pass_origin(gs, pid, &r, tp) {
                            out.push(Cand { action: Action::Pass { pid, path: r.path_to(q), target: o }, p_move: p });
                        }
                    }
                }
                if !ts.handoff_used {
                    if standing && pos.dist(tp) == 1 {
                        out.push(Cand { action: Action::HandOff { pid, path: vec![], target: o }, p_move: 1.0 });
                    }
                    for d in DIRS {
                        let q = tp.add(d);
                        if q.on_pitch() && r.p(q) > 0.0 {
                            out.push(Cand { action: Action::HandOff { pid, path: r.path_to(q), target: o }, p_move: r.p(q) });
                        }
                    }
                }
            }
        }
    }
    if rules().bb2025 {
        crate::bb25::options::options(gs, &mut out);
    }
    out
}
