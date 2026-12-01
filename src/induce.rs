//! Feature induction on the mini game: search for a small set of relational features whose
//! table (one value per feature-combination "cell") plays as well as the exact, featureless table.
//!
//! 1. Ground truth: the exact solution (V*, Q*) of the mini game.
//! 2. Dataset: decision positions from optimal / stock / random play; for every candidate action,
//!    its exact dice outcomes, each child's exact value and its raw feature vector.
//! 3. Score of a key (list of (feature, cap)): give every cell the average exact value of the
//!    positions in it, choose moves by expectimax over those cell values, measure regret against
//!    Q*. Regret 0 = the features lose nothing.
//! 4. Greedy beam search over (feature, cap) pairs.
//! 5. Validation: actual table learning with direct expectimax backups (double tables), keyed by
//!    the exact position vs by the induced features, regret measured on the dataset as it learns.

use crate::actions::{legal_actions, reach, Cand};
use crate::agents::{decide, Bot};
use crate::game::*;
use crate::roster::TeamDef;
use crate::solver::{hkey, Solver};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

pub const NF: usize = 40;
pub const FNAMES: [&str; NF] = [
    "possession",
    "ball_to_my_endzone",
    "ball_to_sideline",
    "my_turns_left",
    "my_rerolls",
    "their_rerolls",
    "reroll_used",
    "blitz_used",
    "handoff_used",
    "pass_used",
    "my_players_to_act",
    "mid_turn",
    "my_nearest_to_ball",
    "their_nearest_to_ball",
    "my_adjacent_to_ball",
    "their_adjacent_to_ball",
    "my_within2_of_ball",
    "their_within2_of_ball",
    "my_carrier_can_act",
    "their_threats_on_ball",
    "my_actors_in_reach_of_ball",
    "my_best_reach_prob",
    "their_carrier_can_score",
    "my_down",
    "their_down",
    "my_cage",
    "their_screen",
    "my_marked",
    "their_marked",
    "carrier_tackle_zones",
    "best_block_dice",
    "my_blitz_options",
    "score_diff",
    "my_nearest_actor_to_ball",
    "ball_progress",
    "ball_y",
    "their_reach_loose_ball",
    "carrier_ma",
    "my_standing",
    "their_standing",
];

/// Raw feature vector of a position from the point of view of team p (normally the side to move).
pub fn raw_features(gs: &GameState, p: usize) -> [u8; NF] {
    let o = 1 - p;
    let mut f = [0u8; NF];
    let bp = gs.ball_pos();
    let carrier = gs.carrier();
    let ctm = carrier.map(|c| gs.players[c].team);
    let standing = |t: usize| gs.players.iter().filter(move |q| q.team == t && q.standing());
    let acting: Vec<usize> = (0..gs.players.len()).filter(|&i| gs.players[i].team == p && gs.activatable(i)).collect();
    let dist_to = |q: Pos| bp.map_or(15, |b| q.dist(b).min(15));
    let c8 = |n: usize| n.min(15) as u8;
    f[0] = match (ctm, gs.ball) {
        (Some(t), _) if t == p => 0,
        (Some(_), _) => 1,
        (None, Ball::Loose(_)) => 2,
        _ => 3,
    };
    if let Some(b) = bp {
        f[1] = (w() - 1 - GameState::progress(p, b)) as u8;
        f[2] = b.y.min(h() - 1 - b.y) as u8;
        f[34] = GameState::progress(p, b) as u8;
        f[35] = b.y as u8;
    }
    let t = gs.turn_in_half as i32;
    let total = 2 * rules().turns as i32;
    f[3] = (if p == gs.active { (total - t + 1) / 2 } else { (total - t) / 2 }).max(0) as u8;
    f[4] = gs.teams[p].rerolls_left.clamp(0, 15) as u8;
    f[5] = gs.teams[o].rerolls_left.clamp(0, 15) as u8;
    let at = &gs.teams[gs.active];
    f[6] = at.reroll_used as u8;
    f[7] = at.blitz_used as u8;
    f[8] = at.handoff_used as u8;
    f[9] = at.pass_used as u8;
    f[10] = c8(acting.len());
    f[11] = gs.players.iter().any(|q| q.team == gs.active && q.activated) as u8;
    let not_carrier = |q: &&Player| Some(q.id) != carrier;
    f[12] = standing(p).map(|q| dist_to(q.pos.unwrap())).min().unwrap_or(15) as u8;
    f[13] = standing(o).map(|q| dist_to(q.pos.unwrap())).min().unwrap_or(15) as u8;
    f[14] = c8(standing(p).filter(not_carrier).filter(|q| dist_to(q.pos.unwrap()) == 1).count());
    f[15] = c8(standing(o).filter(not_carrier).filter(|q| dist_to(q.pos.unwrap()) == 1).count());
    f[16] = c8(standing(p).filter(not_carrier).filter(|q| dist_to(q.pos.unwrap()) <= 2).count());
    f[17] = c8(standing(o).filter(not_carrier).filter(|q| dist_to(q.pos.unwrap()) <= 2).count());
    f[18] = carrier.map_or(0, |c| (gs.players[c].team == p && gs.activatable(c)) as u8);
    f[19] = c8(standing(o).filter(|q| dist_to(q.pos.unwrap()) as i32 <= q.ma + 3).count());
    f[20] = c8(acting.iter().filter(|&&i| dist_to(gs.players[i].pos.unwrap()) as i32 <= gs.players[i].ma + 2).count());
    // Best probability (exact pathfinding) of the key action this activation:
    // score with our carrier / reach a loose ball / get next to their carrier.
    if p == gs.active {
        let mut best = 0.0f32;
        for &i in &acting {
            let r = reach(gs, i);
            for k in 0..NSQ {
                if r.best[k] <= best {
                    continue;
                }
                let q = Pos::from_idx(k);
                let ok = match (ctm, gs.ball) {
                    (Some(tm), _) if tm == p => carrier == Some(i) && GameState::in_endzone(p, q),
                    (Some(_), _) => bp.map_or(false, |b| q.dist(b) == 1),
                    (None, Ball::Loose(b)) => q == b,
                    _ => false,
                };
                if ok {
                    best = r.best[k];
                }
            }
        }
        f[21] = if best <= 0.0 { 0 } else if best < 0.34 { 1 } else if best < 0.67 { 2 } else if best < 0.95 { 3 } else { 4 };
    }
    if let (Some(c), Some(tm)) = (carrier, ctm) {
        let cp = gs.players[c].pos.unwrap();
        if tm == o {
            f[22] = ((w() - 1 - GameState::progress(o, cp)) <= gs.players[c].ma + 2) as u8;
        } else {
            f[25] = c8(standing(p).filter(|q| q.id != c && q.pos.unwrap().dist(cp) == 1).count());
        }
        f[29] = c8(standing(1 - tm).filter(|q| q.pos.unwrap().dist(cp) == 1).count());
        f[37] = gs.players[c].ma as u8;
    }
    let down = |t: usize| gs.players.iter().filter(|q| q.team == t && q.pos.is_some() && !q.standing()).count();
    f[23] = c8(down(p));
    f[24] = c8(down(o));
    if let Some(b) = bp {
        f[26] = c8(standing(o).filter(|q| {
            let qp = q.pos.unwrap();
            GameState::progress(p, qp) > GameState::progress(p, b) && (qp.y - b.y).abs() <= 2
        }).count());
    }
    let adj_any = |q: &Player, t: usize| standing(t).any(|r| r.pos.unwrap().dist(q.pos.unwrap()) == 1);
    f[27] = c8(standing(p).filter(|q| adj_any(q, o)).count());
    f[28] = c8(standing(o).filter(|q| adj_any(q, p)).count());
    let mut bb: i32 = -99;
    for &i in &acting {
        if gs.players[i].status != Status::Standing {
            continue;
        }
        let ip = gs.players[i].pos.unwrap();
        for q in standing(o) {
            if q.pos.unwrap().dist(ip) == 1 {
                let (n, mine) = gs.block_dice(i, ip, q.id);
                bb = bb.max(if mine { n } else { -n });
            }
        }
    }
    f[30] = if bb == -99 { 7 } else { (bb + 3) as u8 };
    if !gs.teams[p].blitz_used {
        f[31] = c8(acting.iter().filter(|&&i| standing(o).any(|q| q.pos.unwrap().dist(gs.players[i].pos.unwrap()) as i32 <= gs.players[i].ma + 3)).count());
    }
    f[32] = ((gs.teams[p].score - gs.teams[o].score).clamp(-2, 2) + 2) as u8;
    f[33] = acting.iter().map(|&i| dist_to(gs.players[i].pos.unwrap())).min().unwrap_or(15) as u8;
    if let Ball::Loose(_) = gs.ball {
        f[36] = c8(standing(o).filter(|q| dist_to(q.pos.unwrap()) as i32 <= q.ma + 2).count());
    }
    f[38] = c8(standing(p).count());
    f[39] = c8(standing(o).count());
    f
}

pub type KeySet = Vec<(usize, u8)>;

pub fn keyset_name(ks: &KeySet) -> String {
    if ks.is_empty() {
        return "(none)".into();
    }
    ks.iter().map(|(f, c)| if *c >= 15 { FNAMES[*f].to_string() } else { format!("{}<={}", FNAMES[*f], c) }).collect::<Vec<_>>().join(", ")
}

pub fn cell_of(feats: &[u8; NF], ks: &KeySet) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (f, cap) in ks {
        h ^= feats[*f].min(*cap) as u64 + ((*f as u64) << 8);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ------------------------------------------------------------------ dataset

pub struct Edge {
    pub p: f32,
    /// index into children, or u32::MAX for a terminal outcome
    pub child: u32,
    pub sign: f32,
    pub term: f32,
}

pub struct DState {
    pub vstar: f32,
    pub q: Vec<f32>,
    pub acts: Vec<Vec<Edge>>,
}

pub struct Dataset {
    pub states: Vec<DState>,
    pub feats: Vec<[u8; NF]>,
    pub cv: Vec<f32>,
    pub ckey: Vec<u128>,
    /// sparse bit planes of each child, from the side to move (for random projections)
    pub planes: Vec<Vec<crate::planes::Feat>>,
    /// score difference of each child for its side to move (the network predicts value - this)
    pub cd: Vec<f32>,
}

fn diff(gs: &GameState, p: usize) -> f32 {
    (gs.teams[p].score - gs.teams[1 - p].score) as f32
}

/// Build a dataset of `n` decision positions from a mix of optimal (with exploration), stock and random play.
pub fn build_dataset(teams: &[TeamDef; 2], solver: &mut Solver, n: usize, seed: u64) -> Dataset {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut ds = Dataset { states: vec![], feats: vec![], cv: vec![], ckey: vec![], planes: vec![], cd: vec![] };
    let mut index: HashMap<u128, u32> = HashMap::new();
    let pb = crate::ui::bar(n as u64, "dataset", "positions");
    let mut g = 0u64;
    while ds.states.len() < n {
        g += 1;
        let (a, b) = if g % 2 == 0 { (&teams[0], &teams[1]) } else { (&teams[1], &teams[0]) };
        let mut gs = GameState::new(a, b, seed.wrapping_add(g * 7919), false);
        // which kind of player drives this game
        let kind = g % 3; // 0 optimal+explore, 1 stock, 2 random
        while !gs.game_over && ds.states.len() < n {
            gs.canonicalize();
            let m = gs.active;
            let cands: Vec<Cand> = legal_actions(&gs);
            if rng.gen_bool(0.5) {
                let mut q = Vec::with_capacity(cands.len());
                let mut acts = Vec::with_capacity(cands.len());
                for c in &cands {
                    let mut edges = vec![];
                    let mut qa = 0.0;
                    for (s, pr) in gs.outcomes(&c.action, solver.eps, 4096) {
                        let pr = pr as f32;
                        if s.game_over {
                            let v = diff(&s, m);
                            qa += pr * v;
                            edges.push(Edge { p: pr, child: u32::MAX, sign: 1.0, term: v });
                        } else {
                            let k = hkey(&s);
                            let idx = match index.get(&k) {
                                Some(i) => *i,
                                None => {
                                    let i = ds.feats.len() as u32;
                                    let c = s.canonical();
                                    ds.feats.push(raw_features(&c, c.active));
                                    ds.cv.push(solver.value(&s));
                                    ds.ckey.push(k);
                                    ds.planes.push(crate::planes::planes(&c, c.active));
                                    ds.cd.push(diff(&s, s.active));
                                    index.insert(k, i);
                                    i
                                }
                            };
                            let sign = if s.active == m { 1.0 } else { -1.0 };
                            qa += pr * sign * ds.cv[idx as usize];
                            edges.push(Edge { p: pr, child: idx, sign, term: 0.0 });
                        }
                    }
                    q.push(qa);
                    acts.push(edges);
                }
                let vstar = q.iter().cloned().fold(f32::MIN, f32::max);
                ds.states.push(DState { vstar, q, acts });
                pb.inc(1);
                pb.set_message(format!("{} distinct child positions", ds.feats.len()));
            }
            let action = match kind {
                0 => {
                    if rng.gen_bool(0.15) {
                        cands[rng.gen_range(0..cands.len())].action.clone()
                    } else {
                        let (c2, q) = solver.q_all(&gs);
                        let i = q.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0;
                        c2[i].action.clone()
                    }
                }
                1 => decide(&Bot::Stock, &gs, &mut rng),
                _ => decide(&Bot::Random, &gs, &mut rng),
            };
            gs.apply(&action);
        }
    }
    crate::ui::finish(&pb, "dataset", "positions");
    ds
}

// ------------------------------------------------------------------ scoring

pub struct Score {
    pub regret: f32,
    pub optimal: f32,
    pub cells: usize,
}

/// Regret of choosing moves from a value source over the dataset's children.
pub fn regret_with<F: Fn(usize) -> f32>(ds: &Dataset, val: F) -> (f32, f32) {
    regret_sub(ds, None, val)
}

/// Regret over all decision states, or only those with index % 2 == part (holdout split).
pub fn regret_sub<F: Fn(usize) -> f32>(ds: &Dataset, part: Option<usize>, val: F) -> (f32, f32) {
    let (mut reg, mut opt, mut n) = (0.0f64, 0usize, 0usize);
    for (si, st) in ds.states.iter().enumerate() {
        if let Some(pt) = part {
            if si % 2 != pt {
                continue;
            }
        }
        n += 1;
        let mut best = (f32::MIN, 0);
        for (a, edges) in st.acts.iter().enumerate() {
            let v: f32 = edges.iter().map(|e| e.p * if e.child == u32::MAX { e.term } else { e.sign * val(e.child as usize) }).sum();
            if v > best.0 {
                best = (v, a);
            }
        }
        let r = st.vstar - st.q[best.1];
        reg += r as f64;
        opt += (r < 1e-4) as usize;
    }
    let n = n.max(1);
    ((reg / n as f64) as f32, opt as f32 / n as f32)
}

/// Score a key: cells get the mean exact value of their positions ("perfect learning" on this key).
pub fn score_keyset(ds: &Dataset, ks: &KeySet) -> Score {
    let cells: Vec<u64> = ds.feats.iter().map(|f| cell_of(f, ks)).collect();
    let mut acc: HashMap<u64, (f64, u32)> = HashMap::new();
    for (i, c) in cells.iter().enumerate() {
        let e = acc.entry(*c).or_insert((0.0, 0));
        e.0 += ds.cv[i] as f64;
        e.1 += 1;
    }
    let mean: Vec<f32> = cells.iter().map(|c| {
        let e = acc[c];
        (e.0 / e.1 as f64) as f32
    }).collect();
    let (regret, optimal) = regret_with(ds, |i| mean[i]);
    Score { regret, optimal, cells: acc.len() }
}

// ------------------------------------------------------------------ search

pub const CAPS: [u8; 4] = [1, 2, 3, 15];

pub fn search(ds: &Dataset, max_feats: usize, beam: usize, target: f32) -> Vec<(KeySet, Score)> {
    let mut beam_sets: Vec<KeySet> = vec![vec![]];
    let mut path = vec![];
    let base = score_keyset(ds, &vec![]);
    println!("  {:>2} features  regret {:.4}  optimal {:>5.1}%  cells {:>7}  {}", 0, base.regret, base.optimal * 100.0, base.cells, "(none)");
    path.push((vec![], base));
    for step in 1..=max_feats {
        let mut cands: Vec<KeySet> = vec![];
        for b in &beam_sets {
            for f in 0..NF {
                if b.iter().any(|(g, _)| *g == f) {
                    continue;
                }
                for cap in CAPS {
                    let mut ks = b.clone();
                    ks.push((f, cap));
                    cands.push(ks);
                }
            }
        }
        let pb = crate::ui::bar(cands.len() as u64, &format!("search {step}"), "keys");
        let mut scored: Vec<(KeySet, Score)> = cands.into_par_iter().map(|ks| {
            let s = score_keyset(ds, &ks);
            pb.inc(1);
            (ks, s)
        }).collect();
        pb.finish_and_clear();
        // primary: regret; tie-break: fewer cells
        scored.sort_by(|a, b| (a.1.regret, a.1.cells).partial_cmp(&(b.1.regret, b.1.cells)).unwrap());
        let mut next: Vec<KeySet> = vec![];
        let mut seen: Vec<Vec<(usize, u8)>> = vec![];
        for (ks, _) in &scored {
            let mut sorted = ks.clone();
            sorted.sort();
            if seen.contains(&sorted) {
                continue;
            }
            seen.push(sorted);
            next.push(ks.clone());
            if next.len() >= beam {
                break;
            }
        }
        let best = scored.into_iter().next().unwrap();
        println!(
            "  {:>2} features  regret {:.4}  optimal {:>5.1}%  cells {:>7}  {}",
            step,
            best.1.regret,
            best.1.optimal * 100.0,
            best.1.cells,
            keyset_name(&best.0)
        );
        let prev = path.last().map(|p: &(KeySet, Score)| p.1.regret).unwrap_or(f32::MAX);
        if best.1.regret >= prev - 1e-6 {
            println!("  (no further gain from any single feature; stopping)");
            break;
        }
        let done = best.1.regret <= target;
        path.push(best);
        beam_sets = next;
        if done {
            break;
        }
    }
    path
}

// ------------------------------------------------------------------ validation by learning

#[derive(Clone)]
pub enum KeyKind {
    Exact,
    Features(KeySet),
}

fn table_keys(gs: &GameState, kk: &KeyKind) -> Vec<u128> {
    let c = gs.canonical();
    let gs: &GameState = &c;
    match kk {
        KeyKind::Exact => vec![hkey(gs)],
        KeyKind::Features(ks) => vec![cell_of(&raw_features(gs, gs.active), ks) as u128],
    }
}

/// Keys of every dataset child under `kk`.
pub fn data_keys(ds: &Dataset, kk: &KeyKind) -> Vec<Vec<u128>> {
    (0..ds.feats.len())
        .map(|i| match kk {
            KeyKind::Exact => vec![ds.ckey[i]],
            KeyKind::Features(ks) => vec![cell_of(&ds.feats[i], ks) as u128],
        })
        .collect()
}

struct Cell {
    va: f32,
    na: u32,
    vb: f32,
    nb: u32,
}

/// Table learning with direct expectimax backups (exact dice) and double estimates, keyed by `kk`.
/// Unseen cells are worth their touchdown difference (no network, no prior). Returns the
/// learning curve: (games, regret, optimal share, cells).
pub fn learn_curve(teams: &[TeamDef; 2], eps: f64, ds: &Dataset, kk: &KeyKind, games: usize, every: usize, explore: f32, seed: u64, pb: &indicatif::ProgressBar) -> Vec<(usize, f32, f32, usize)> {
    let mut table: HashMap<u128, Cell> = HashMap::new();
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut curve = vec![];
    // dataset child keys for evaluation
    let dkeys = data_keys(ds, kk);
    let eval = |table: &HashMap<u128, Cell>| -> (f32, f32) {
        // default for unseen cells: the child's own TD difference is 0 in the mini game until a TD,
        // which ends the game (terminal), so the default is 0. Several tables: average.
        regret_with(ds, |i| {
            let ks = &dkeys[i];
            ks.iter().map(|k| table.get(k).map_or(0.0, |c| {
                let n = c.na + c.nb;
                if n == 0 { 0.0 } else { (c.va * c.na as f32 + c.vb * c.nb as f32) / n as f32 }
            })).sum::<f32>() / ks.len() as f32
        })
    };
    for g in 0..=games {
        if g % every == 0 {
            let (r, o) = eval(&table);
            curve.push((g, r, o, table.len()));
            pb.set_message(format!("regret {r:.4}, optimal {:.1}%, {} cells", o * 100.0, table.len()));
        }
        if g == games {
            break;
        }
        let (a, b) = if g % 2 == 0 { (&teams[0], &teams[1]) } else { (&teams[1], &teams[0]) };
        let mut gs = GameState::new(a, b, seed.wrapping_add(g as u64 * 104_729), false);
        while !gs.game_over {
            gs.canonicalize();
            let m = gs.active;
            let cands = legal_actions(&gs);
            let (mut qa, mut qb) = (Vec::with_capacity(cands.len()), Vec::with_capacity(cands.len()));
            for c in &cands {
                let (mut x, mut y) = (0.0f32, 0.0f32);
                for (s, pr) in gs.outcomes(&c.action, eps, 4096) {
                    let pr = pr as f32;
                    if s.game_over {
                        let v = diff(&s, m);
                        x += pr * v;
                        y += pr * v;
                        continue;
                    }
                    let sign = if s.active == m { 1.0 } else { -1.0 };
                    let d = diff(&s, s.active);
                    let ks = table_keys(&s, kk);
                    let (mut va, mut vb) = (0.0f32, 0.0f32);
                    for k in &ks {
                        let (a, b) = table.get(k).map_or((d, d), |c| (c.va, c.vb));
                        va += a;
                        vb += b;
                    }
                    let (va, vb) = (va / ks.len() as f32, vb / ks.len() as f32);
                    x += pr * sign * va;
                    y += pr * sign * vb;
                }
                qa.push(x);
                qb.push(y);
            }
            let use_a = rng.gen_bool(0.5);
            let (sel, ev) = if use_a { (&qa, &qb) } else { (&qb, &qa) };
            let ai = sel.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0;
            let target = ev[ai];
            let d0 = diff(&gs, m);
            for key in table_keys(&gs, kk) {
                let c = table.entry(key).or_insert(Cell { va: d0, na: 0, vb: d0, nb: 0 });
                if use_a {
                    c.na += 1;
                    c.va += (target - c.va) / (c.na as f32 + 1.0);
                } else {
                    c.nb += 1;
                    c.vb += (target - c.vb) / (c.nb as f32 + 1.0);
                }
            }
            let avg: Vec<f32> = qa.iter().zip(&qb).map(|(x, y)| 0.5 * (x + y)).collect();
            let i = if rng.r#gen::<f32>() < explore {
                rng.gen_range(0..cands.len())
            } else {
                avg.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0
            };
            gs.apply(&cands[i].action);
        }
        pb.inc(1);
    }
    curve
}

pub struct InduceCfg {
    pub states: usize,
    pub max_feats: usize,
    pub beam: usize,
    pub target: f32,
    pub games: usize,
    pub every: usize,
    pub explore: f32,
    pub seed: u64,
    pub out: String,
    /// run the bit-plane value-fit experiment (linear and MLP on the bit planes) instead of the key search
    /// run the learning comparison against the exact solution instead of the key search
    pub rl: Option<crate::rl::RlCfg>,
}

pub fn run(cfg: &InduceCfg, teams: &[TeamDef; 2], mut solver: Solver) {
    std::fs::create_dir_all(&cfg.out).ok();
    let t0 = Instant::now();
    println!("== feature induction: {} vs {} | {}x{}, {} turns | {} solved positions loaded ==", teams[0].name, teams[1].name, rules().w, rules().h, rules().turns, solver.memo.len());
    let sp = crate::ui::counter("solve", "positions");
    solver.progress = Some(sp.clone());
    let ds = build_dataset(teams, &mut solver, cfg.states, cfg.seed);
    sp.finish_and_clear();
    solver.progress = None;
    let nedges: usize = ds.states.iter().map(|s| s.acts.iter().map(|a| a.len()).sum::<usize>()).sum();
    println!("[{:>6.1}s] dataset: {} decision positions, {} actions/position, {} outcome edges, {} distinct child positions", t0.elapsed().as_secs_f32(), ds.states.len(), ds.states.iter().map(|s| s.q.len()).sum::<usize>() / ds.states.len().max(1), nedges, ds.feats.len());

    // branch exp/sets: export the solved positions for offline model comparisons
    // branch exp/sets: score a train-auto run's checkpoints (network alone) against the exact values
    if let Ok(run) = std::env::var("BB_SCORE_RUN") {
        crate::rl::score_run(&ds, &run);
        return;
    }
    if let Ok(dir) = std::env::var("BB_DUMP_DS") {
        crate::cont::dump_ds(&dir, &ds);
        return;
    }
    if let Some(r) = &cfg.rl {
        crate::rl::run(teams, solver.eps, &ds, r, t0);
        return;
    }
    let all: KeySet = (0..NF).map(|f| (f, 15)).collect();
    let s_all = score_keyset(&ds, &all);
    println!("[{:>6.1}s] reference: exact key -> regret 0 by construction; all {NF} features uncapped -> regret {:.4}, optimal {:.1}%, {} cells", t0.elapsed().as_secs_f32(), s_all.regret, s_all.optimal * 100.0, s_all.cells);
    println!("[{:>6.1}s] greedy beam search (beam {}), regret per decision in touchdowns:", t0.elapsed().as_secs_f32(), cfg.beam);
    let path = search(&ds, cfg.max_feats, cfg.beam, cfg.target);
    let mut f = std::fs::File::create(format!("{}/search.csv", cfg.out)).unwrap();
    writeln!(f, "n_features,regret,optimal,cells,features").unwrap();
    for (ks, s) in &path {
        writeln!(f, "{},{:.5},{:.4},{},\"{}\"", ks.len(), s.regret, s.optimal, s.cells, keyset_name(ks)).unwrap();
    }

    if cfg.games == 0 {
        return;
    }
    // Validation: real table learning, exact key vs induced keys of a few sizes.
    let mut variants: Vec<(String, KeyKind)> = vec![("exact position".into(), KeyKind::Exact)];
    {
    let sizes: Vec<usize> = {
        let n = path.len() - 1;
        let mut v = vec![n.min(3), ((n + 3) / 2).min(n), n];
        v.retain(|x| *x > 0);
        v.sort();
        v.dedup();
        v
    };
    for k in sizes {
        variants.push((format!("{k} induced features"), KeyKind::Features(path[k].0.clone())));
    }
    }
    println!("[{:>6.1}s] validation: table learning with direct expectimax backups, {} self-play games each", t0.elapsed().as_secs_f32(), cfg.games);
    let mp = indicatif::MultiProgress::new();
    let eps = solver.eps;
    let curves: Vec<(String, Vec<(usize, f32, f32, usize)>)> = variants
        .par_iter()
        .map(|(name, kk)| {
            let pb = mp.add(crate::ui::bar(cfg.games as u64, name, "games"));
            let c = learn_curve(teams, eps, &ds, kk, cfg.games, cfg.every, cfg.explore, cfg.seed + 17, &pb);
            crate::ui::finish(&pb, name, "games");
            (name.clone(), c)
        })
        .collect();
    let mut f = std::fs::File::create(format!("{}/learning.csv", cfg.out)).unwrap();
    writeln!(f, "key,games,regret,optimal,cells").unwrap();
    println!("\n  learning curves (regret per decision vs the exact solution; lower is better):");
    print!("  {:>8}", "games");
    for (n, _) in &curves {
        print!("  {:>24}", n);
    }
    println!();
    for row in 0..curves[0].1.len() {
        print!("  {:>8}", curves[0].1[row].0);
        for (_, c) in &curves {
            print!("  {:>13.4} ({:>7} c)", c[row].1, c[row].3);
        }
        println!();
    }
    for (n, c) in &curves {
        for (g, r, o, cells) in c {
            writeln!(f, "\"{n}\",{g},{r:.5},{o:.4},{cells}").unwrap();
        }
    }
    println!("\noutputs in {}/ (search.csv, learning.csv)", cfg.out);
}
