//! Hand-crafted features for (state) and (state, action) pairs.
//! The policy network scores each candidate action from its feature vector.

use crate::actions::Cand;
use crate::game::*;

pub const SF: usize = 18;
pub const AF_OWN: usize = 36;
pub const AF: usize = AF_OWN + SF;

// Indices used by the scripted bot.
pub mod ix {
    pub const END: usize = 0;
    pub const MOVE: usize = 1;
    pub const BLOCK: usize = 2;
    pub const BLITZ: usize = 3;
    pub const PASS: usize = 4;
    #[allow(dead_code)]
    pub const HANDOFF: usize = 5;
    pub const P_OK: usize = 6;
    pub const CARRIER: usize = 8;
    pub const PICKUP: usize = 9;
    pub const TD: usize = 10;
    pub const BALL_PROG: usize = 11;
    pub const DEST_TZ: usize = 12;
    pub const DEST_FRIENDS: usize = 13;
    pub const D_BALL_DELTA: usize = 15;
    pub const MARK_CARRIER: usize = 16;
    pub const DIST_OWN_CARRIER: usize = 17;
    pub const DEST_PROG: usize = 18;
    pub const DICE: usize = 25;
    pub const P_DEF_DOWN: usize = 26;
    pub const P_ATT_DOWN: usize = 27;
    pub const TARGET_CARRIER: usize = 28;
    pub const GOAL_SIDE: usize = 35;
}

pub fn state_features(gs: &GameState, team: usize) -> [f32; SF] {
    let mut f = [0.0f32; SF];
    let opp = 1 - team;
    f[0] = 1.0;
    f[1] = ((gs.teams[team].score - gs.teams[opp].score) as f32 / 3.0).clamp(-1.0, 1.0);
    f[2] = gs.team_turn() as f32 / 8.0;
    f[3] = (gs.half == 2) as i32 as f32;
    let carrier = gs.carrier();
    let ct = carrier.map(|c| gs.players[c].team);
    f[4] = (ct == Some(team)) as i32 as f32;
    f[5] = (ct == Some(opp)) as i32 as f32;
    f[6] = matches!(gs.ball, Ball::Loose(_)) as i32 as f32;
    f[7] = gs.ball_pos().map_or(0.5, |p| GameState::progress(team, p) as f32 / 25.0);
    let count = |t: usize, standing: bool| {
        gs.players.iter().filter(|p| p.team == t && p.pos.is_some() && (!standing || p.status == Status::Standing)).count() as f32 / 11.0
    };
    f[8] = count(team, true);
    f[9] = count(opp, true);
    f[10] = count(team, false);
    f[11] = count(opp, false);
    f[12] = gs.teams[team].rerolls_left as f32 / 4.0;
    f[13] = (!gs.teams[team].blitz_used) as i32 as f32;
    f[14] = 1.0;
    f[15] = 1.0;
    if let Some(c) = carrier {
        let p = gs.players[c].pos.unwrap();
        let t = gs.players[c].team;
        let d = (25 - GameState::progress(t, p)) as f32 / 25.0;
        if t == team {
            f[14] = d;
            f[16] = gs.opp_tz(p, team) as f32 / 4.0;
            f[17] = gs.friends_adj(p, team, c) as f32 / 4.0;
        } else {
            f[15] = d;
        }
    }
    f
}

/// Probabilities for a block from `ap`: (signed dice, P(defender down), P(attacker down)).
pub fn block_probs(gs: &GameState, att: usize, ap: Pos, def: usize) -> (f32, f32, f32) {
    let (n, mine) = gs.block_dice(att, ap, def);
    let a = &gs.players[att];
    let d = &gs.players[def];
    let (ab, db, dd, tk) = (a.has(skill::BLOCK), d.has(skill::BLOCK), d.has(skill::DODGE), a.has(skill::TACKLE));
    let total = 6usize.pow(n as u32);
    let (mut pdd, mut pad) = (0.0, 0.0);
    for c in 0..total {
        let mut x = c;
        let mut best: Option<((bool, bool, bool), i32)> = None;
        for _ in 0..n {
            let face = (x % 6) as u8 + 1;
            x /= 6;
            let e = block_effect(face, ab, db, dd, tk);
            let v = block_value(e);
            if best.map_or(true, |(_, bv)| if mine { v > bv } else { v < bv }) {
                best = Some((e, v));
            }
        }
        let e = best.unwrap().0;
        if e.1 {
            pdd += 1.0;
        }
        if e.0 {
            pad += 1.0;
        }
    }
    let signed = if mine { n as f32 } else { -(n as f32) };
    (signed, pdd / total as f32, pad / total as f32)
}

pub fn action_features(gs: &GameState, sf: &[f32; SF], c: &Cand, out: &mut [f32]) {
    debug_assert_eq!(out.len(), AF);
    out.fill(0.0);
    out[AF_OWN..].copy_from_slice(sf);
    let team = gs.active;
    let carrier = gs.carrier();
    let ball = gs.ball_pos();
    let unact = gs.players.iter().filter(|p| gs.activatable(p.id)).count() as f32 / 11.0;
    out[31] = unact;
    out[32] = (gs.team_turn() == rules().turns) as i32 as f32;
    let (pid, dest, kind) = match &c.action {
        Action::EndTurn => {
            out[0] = 1.0;
            out[6] = 1.0;
            return;
        }
        Action::Move { pid, path } => (*pid, path.last().copied(), 1),
        Action::Block { pid, .. } => (*pid, None, 2),
        Action::Blitz { pid, path, .. } => (*pid, path.last().copied(), 3),
        Action::Pass { pid, path, .. } => (*pid, path.last().copied(), 4),
        Action::HandOff { pid, path, .. } => (*pid, path.last().copied(), 5),
        // BB2025 special actions: valued separately by the stock bot (bb25::stock)
        _ => return,
    };
    out[kind] = 1.0;
    let pl = &gs.players[pid];
    let start = pl.pos.unwrap();
    let dest = dest.unwrap_or(start);
    let steps = match &c.action {
        Action::Move { path, .. } | Action::Blitz { path, .. } | Action::HandOff { path, .. } | Action::Pass { path, .. } => path.len(),
        _ => 0,
    };
    let prog = |p: Pos| GameState::progress(team, p);
    let is_carrier = carrier == Some(pid);
    out[7] = steps as f32 / 11.0;
    out[8] = is_carrier as i32 as f32;
    out[12] = gs.opp_tz_ex(dest, team, usize::MAX) as f32 / 4.0;
    out[13] = gs.friends_adj(dest, team, pid) as f32 / 4.0;
    if let Some(b) = ball {
        let bnow = if is_carrier { dest } else { b };
        out[14] = dest.dist(bnow) as f32 / 26.0;
        out[15] = (dest.dist(bnow) - start.dist(b)) as f32 / 10.0;
        out[35] = (prog(dest) < prog(bnow)) as i32 as f32;
    }
    if let Some(cc) = carrier {
        let cp = gs.players[cc].pos.unwrap();
        if gs.players[cc].team != team {
            out[16] = (dest.dist(cp) == 1) as i32 as f32;
        } else if cc != pid {
            out[17] = dest.dist(cp) as f32 / 26.0;
        }
    }
    out[18] = prog(dest) as f32 / 25.0;
    out[19] = pl.st as f32 / 5.0;
    out[20] = (7 - pl.ag) as f32 / 6.0;
    out[21] = pl.ma as f32 / 9.0;
    out[22] = pl.has(skill::BLOCK) as i32 as f32;
    out[23] = pl.has(skill::DODGE) as i32 as f32;
    out[24] = (gs.opp_tz(start, team) > 0) as i32 as f32;
    out[34] = (pl.status == Status::Prone) as i32 as f32;
    let mut p_ok = c.p_move;
    match &c.action {
        Action::Move { .. } => {
            if gs.ball == Ball::Loose(dest) {
                out[9] = 1.0;
                let pp = p_with_rr(p_test(pl.ag + gs.opp_tz(dest, team)), pl.has(skill::SURE_HANDS));
                p_ok *= pp;
            }
            if is_carrier {
                out[11] = (prog(dest) - prog(start)) as f32 / 10.0;
                if GameState::in_endzone(team, dest) {
                    out[10] = c.p_move;
                }
            }
        }
        Action::Block { target, .. } | Action::Blitz { target, .. } => {
            let (n, pdd, pad) = block_probs(gs, pid, dest, *target);
            out[25] = n / 3.0;
            out[26] = pdd;
            out[27] = pad;
            out[28] = (carrier == Some(*target)) as i32 as f32;
            out[29] = gs.players[*target].st as f32 / 5.0;
            p_ok *= 1.0 - pad;
        }
        Action::Pass { target, .. } | Action::HandOff { target, .. } => {
            let rp = gs.players[*target].pos.unwrap();
            let rcv = &gs.players[*target];
            let tz_r = gs.opp_tz(rp, team);
            let p_catch = p_with_rr(p_test(rcv.ag + tz_r), rcv.has(skill::CATCH));
            if let Action::Pass { .. } = c.action {
                let d = start.euclid(rp);
                let band = GameState::pass_band(d).unwrap_or(3);
                let pa = if pl.pa == 0 { 6 } else { pl.pa };
                let p_acc = p_with_rr(p_test(pa + band + gs.opp_tz(start, team)), pl.has(skill::PASS));
                p_ok = p_acc * p_catch;
                out[33] = d / 13.0;
            } else {
                p_ok *= p_catch;
            }
            out[30] = tz_r as f32 / 4.0;
            out[11] = (prog(rp) - prog(start)) as f32 / 10.0;
            if GameState::in_endzone(team, rp) {
                out[10] = p_ok;
            }
        }
        _ => {}
    }
    out[6] = p_ok;
}
