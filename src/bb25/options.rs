//! BB2025 choices the acting coach makes during an activation, declared with the action
//! (`Action::Opt`), so the agent picks among them like among any other actions:
//! follow up or not, the push square with Grab, using Wrestle, the Hit and Run step, the Give and
//! Go move, where a Fumblerooski drops the ball, Ball & Chain rushes. A choice is a plan made in
//! advance ("if the target is pushed, do not follow up"); the default (no wrapper) is what the
//! engine did before.
//!
//! Choices the *opponents* make during our turn (Sidestep, Trickster, Dump-off, Fend, Stand Firm,
//! Diving Tackle, Shadowing...) stay fixed rules: the search has one side to move.

use crate::actions::{reach, Cand};
use crate::game::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Opt {
    /// Do not follow up after a push (Frenzy and Taunt still force it).
    pub stay: bool,
    /// Grab: push the target to this square if it is free and next to it.
    pub push: Option<Pos>,
    /// Do not use Wrestle on Both Down.
    pub no_wrestle: bool,
    /// Hit and Run: Some(None) = do not step; Some(Some(d)) = step in direction d if allowed.
    pub run: Option<Option<(i8, i8)>>,
    /// Give and Go: Some(None) = do not move on; Some(Some(q)) = move to q if safe.
    pub go: Option<Option<Pos>>,
    /// Fumblerooski: leave the ball on this square of the path (or the start square).
    pub drop: Option<Pos>,
    /// Ball & Chain: rushes after its MA (0-2; 3 with Sprint).
    pub rush: u8,
}

fn wrap(base: &Action, opt: Opt) -> Action {
    Action::Opt { base: Box::new(base.clone()), opt }
}

/// Append the option variants of the candidates already in `out`.
pub fn options(gs: &GameState, out: &mut Vec<Cand>) {
    let n = out.len();
    for i in 0..n {
        let c = out[i].clone();
        let p = c.p_move;
        let mut add = |o: Opt| out.push(Cand { action: wrap(&c.action, o), p_move: p });
        match &c.action {
            Action::Block { pid, target } | Action::Blitz { pid, target, .. } => {
                let a = &gs.players[*pid];
                if !a.has(skill::FRENZY) {
                    add(Opt { stay: true, ..Opt::default() });
                }
                if a.has(skill::WRESTLE) && !a.has(skill::BLOCK) {
                    add(Opt { no_wrestle: true, ..Opt::default() });
                }
                if a.has(skill::GRAB) && !a.has(skill::FRENZY) {
                    let tp = gs.players[*target].pos.unwrap();
                    for d in DIRS {
                        let q = tp.add(d);
                        if q.on_pitch() && gs.at(q).is_none() {
                            add(Opt { push: Some(q), ..Opt::default() });
                        }
                    }
                }
                if a.has(skill::HIT_AND_RUN) && !a.has(skill::FRENZY) {
                    add(Opt { run: Some(None), ..Opt::default() });
                    // a step back, or to either side, relative to the target
                    let ap = match &c.action {
                        Action::Blitz { path, .. } => path.last().copied().unwrap_or(a.pos.unwrap()),
                        _ => a.pos.unwrap(),
                    };
                    let tp = gs.players[*target].pos.unwrap();
                    let (bx, by) = ((ap.x - tp.x).signum(), (ap.y - tp.y).signum());
                    for d in [(bx, by), (bx, 0), (0, by), (-by, bx), (by, -bx)] {
                        if d != (0, 0) {
                            add(Opt { run: Some(Some((d.0 as i8, d.1 as i8))), ..Opt::default() });
                        }
                    }
                }
            }
            Action::HandOff { pid, path, target } | Action::Pass { pid, path, target } if gs.players[*pid].has(skill::GIVE_AND_GO) => {
                let quick = matches!(c.action, Action::HandOff { .. })
                    || path.last().copied().or(gs.players[*pid].pos).zip(gs.players[*target].pos).is_some_and(|(x, y)| GameState::pass_band(x.euclid(y)) == Some(0));
                if !quick {
                    continue;
                }
                add(Opt { go: Some(None), ..Opt::default() });
                // from where the hand-off is made: up to three safe squares within the MA left
                let mut g = gs.clone();
                let from = path.last().copied().unwrap_or(g.players[*pid].pos.unwrap());
                if g.players[*pid].pos != Some(from) {
                    if g.at(from).is_some() {
                        continue;
                    }
                    g.move_player(*pid, from);
                }
                let left = g.players[*pid].ma - path.len() as i32;
                let team = g.players[*pid].team;
                let r = reach(&g, *pid);
                let mut sq: Vec<(i32, Pos)> = (0..NSQ)
                    .filter(|&i| r.best[i] >= 0.999 && (r.best_k[i] as i32) <= left)
                    .map(|i| Pos::from_idx(i))
                    .map(|q| (-10 * g.opp_tz(q, team) + 2 * g.friends_adj(q, team, *pid) + GameState::progress(team, q), q))
                    .collect();
                sq.sort_by_key(|x| -x.0);
                for (_, q) in sq.iter().take(3) {
                    add(Opt { go: Some(Some(*q)), ..Opt::default() });
                }
            }
            Action::Move { pid, path } if gs.players[*pid].has(skill::FUMBLEROOSKI) && gs.ball == Ball::Held(*pid) && !path.is_empty() => {
                // drop it where we start, or on the last square left
                add(Opt { drop: gs.players[*pid].pos, ..Opt::default() });
                if path.len() >= 2 {
                    add(Opt { drop: Some(path[path.len() - 2]), ..Opt::default() });
                }
            }
            Action::Chain { pid } => {
                let max = 2 + gs.players[*pid].has(skill::SPRINT) as u8;
                for r in 1..=max {
                    add(Opt { rush: r, ..Opt::default() });
                }
            }
            _ => {}
        }
    }
}
