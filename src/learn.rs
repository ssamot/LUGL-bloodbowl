//! The playing agent: exact-dice expectimax over the value network, greedy.
//!
//! At every decision the side to move computes, for every candidate action,
//!     Q(a) = sum over enumerated dice outcomes o of  P(o) * value(child_o)
//! where value() is the touchdown difference + the network's value of the position (from the
//! side to move; negated when the turn passes). With a table (training), positions in the table
//! use its two estimates instead. Training itself is `train_auto` (tables + continuous learner).

use crate::actions::{all_actions, legal_actions, Cand};
use crate::agents::{play_game, Bot};
use crate::game::*;
use crate::net::Net;
use crate::planes::phi;
use crate::roster::TeamDef;
use indicatif::ProgressBar;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Init {
    /// Before the first fit, unseen positions are worth their touchdown difference only.
    Zero,
    /// Before the first fit, unseen positions get the hand-written potential Phi as a prior.
    Phi,
}

#[derive(Clone, Copy, Debug)]
pub struct AgentCfg {
    /// Dice outcomes below this probability are folded into their most likely continuation.
    pub eps: f64,
    /// Search every legal action (always on in the mini game) or the pruned list.
    pub all_actions: bool,
    pub init: Init,
}

/// The learned player: expectimax (exact dice) over its value function, greedy.
pub struct Agent {
    pub model: Net,
    pub cfg: AgentCfg,
    /// experiment: search one decision deeper when choosing (agent:F.net,depth=2[,width=4][,minp=0.05][,opp])
    pub search: Search,
}

/// Search at play time. depth 1: none. depth 2: each of the best `width` actions is re-valued
/// with every outcome of probability >= min_p worth its best next action (`opp_only`: only the
/// outcomes after which the opponent is to move, i.e. the end of our turn).
#[derive(Clone, Copy, Debug)]
pub struct Search {
    pub depth: usize,
    pub width: usize,
    pub min_p: f64,
    pub opp_only: bool,
}

impl Default for Search {
    fn default() -> Self {
        Search { depth: 1, width: 4, min_p: 0.05, opp_only: false }
    }
}

impl Agent {
    pub fn load(path: &str, cfg: AgentCfg) -> Result<Self, String> {
        Ok(Agent { model: Net::load(path)?, cfg, search: Search::default() })
    }
    pub fn choose(&self, gs: &GameState) -> Action {
        let (c, qa, qb) = q_values(gs, &self.model, &self.cfg, None);
        let mut avg: Vec<f32> = qa.iter().zip(&qb).map(|(a, b)| 0.5 * (a + b)).collect();
        let sr = self.search;
        if sr.depth >= 2 && c.len() > 1 {
            let m = gs.active;
            let mut order: Vec<usize> = (0..c.len()).collect();
            order.sort_by(|x, y| avg[*y].partial_cmp(&avg[*x]).unwrap());
            order.truncate(sr.width.max(1));
            let mut ctx = Ctx::new(gs, &self.model, &self.cfg);
            let mut deep = vec![f32::MIN; c.len()];
            for &ai in &order {
                let mut v = 0.0f32;
                for (s, p) in gs.outcomes(&c[ai].action, self.cfg.eps, 512) {
                    let p32 = p as f32;
                    if s.game_over {
                        v += p32 * diff(&s, m);
                        continue;
                    }
                    let sign = if s.active == m { 1.0 } else { -1.0 };
                    if p < sr.min_p || (sr.opp_only && s.active == m) {
                        v += p32 * sign * ctx.default_value(&s);
                        continue;
                    }
                    let (_, qa2, qb2) = q_values(&s, &self.model, &self.cfg, None);
                    let best = qa2.iter().zip(&qb2).map(|(a, b)| 0.5 * (a + b)).fold(f32::MIN, f32::max);
                    v += p32 * sign * best;
                }
                deep[ai] = v;
            }
            avg = deep;
        }
        c[argmax(&avg)].action.clone()
    }
}

pub struct Entry {
    pub va: f32,
    pub na: u32,
    pub vb: f32,
    pub nb: u32,
    pub feats: Box<[crate::planes::Feat]>,
    pub diff: f32,
}
pub type Table = HashMap<Vec<u8>, Entry>;

#[inline]
pub fn diff(gs: &GameState, p: usize) -> f32 {
    (gs.teams[p].score - gs.teams[1 - p].score) as f32
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0).unwrap_or(0)
}

pub fn candidates(gs: &GameState, cfg: &AgentCfg) -> Vec<Cand> {
    if cfg.all_actions || rules().mini { all_actions(gs) } else { legal_actions(gs) }
}

/// Per-decision evaluation context.
struct Ctx<'a> {
    model: &'a Net,
    cfg: &'a AgentCfg,
}

impl<'a> Ctx<'a> {
    fn new(_gs: &GameState, model: &'a Net, cfg: &'a AgentCfg) -> Self {
        Ctx { model, cfg }
    }
    /// Default value of a non-terminal position, from its side to move.
    fn default_value(&mut self, s: &GameState) -> f32 {
        let q = s.active;
        let r = if self.model.trained() {
            self.model.eval_state(s, q)
        } else {
            match self.cfg.init {
                Init::Zero => 0.0,
                Init::Phi => phi(s, q),
            }
        };
        diff(s, q) + r
    }
}

/// Default value of a position computed from scratch (no parent).
pub fn default_value_of(gs: &GameState, feats: &[crate::planes::Feat], model: &Net, cfg: &AgentCfg) -> f32 {
    let r = if model.trained() {
        model.eval(feats)
    } else {
        match cfg.init {
            Init::Zero => 0.0,
            Init::Phi => phi(gs, gs.active),
        }
    };
    diff(gs, gs.active) + r
}

/// Q-values (two estimates) of every candidate action for the side to move.
pub fn q_values(gs: &GameState, model: &Net, cfg: &AgentCfg, table: Option<&Table>) -> (Vec<Cand>, Vec<f32>, Vec<f32>) {
    let m = gs.active;
    let cands = candidates(gs, cfg);
    let mut ctx = Ctx::new(gs, model, cfg);
    let mut qa = Vec::with_capacity(cands.len());
    let mut qb = Vec::with_capacity(cands.len());
    for c in &cands {
        let (mut a, mut b) = (0.0f32, 0.0f32);
        for (s, p) in gs.outcomes(&c.action, cfg.eps, 512) {
            let p = p as f32;
            if s.game_over {
                let v = diff(&s, m);
                a += p * v;
                b += p * v;
                continue;
            }
            let sign = if s.active == m { 1.0 } else { -1.0 };
            let (va, vb) = match table.and_then(|t| t.get(&s.canon_key())) {
                Some(e) => (e.va, e.vb),
                None => {
                    let d = ctx.default_value(&s);
                    (d, d)
                }
            };
            a += p * sign * va;
            b += p * sign * vb;
        }
        qa.push(a);
        qb.push(b);
    }
    (cands, qa, qb)
}

/// Play `games` between a and b, alternating sides and rosters. Returns (score for a, TD a, TD b).
pub fn match_up(a: &Bot, b: &Bot, teams: &[TeamDef; 2], games: usize, seed: u64, pb: Option<&ProgressBar>) -> Vec<(f64, i32, i32)> {
    (0..games)
        .into_par_iter()
        .map(|g| {
            let a_home = g % 2 == 0;
            let swap = (g / 2) % 2 == 1;
            let (t0, t1) = if swap { (&teams[1], &teams[0]) } else { (&teams[0], &teams[1]) };
            let bots = if a_home { [a, b] } else { [b, a] };
            let o = play_game(t0, t1, bots, seed.wrapping_add(g as u64 * 7919), false);
            if let Some(p) = pb {
                p.inc(1);
            }
            let (sa, sb) = if a_home { (o.score[0], o.score[1]) } else { (o.score[1], o.score[0]) };
            (if sa > sb { 1.0 } else if sa == sb { 0.5 } else { 0.0 }, sa, sb)
        })
        .collect()
}
