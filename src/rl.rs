//! Learning against the optimal solution: five learners play the mini game against themselves,
//! all with exact-dice expectimax backups over one move, and every `--every` games their value
//! function is scored against the exact solution (regret per decision, share of optimal choices,
//! R² of the exact child values) on a fixed set of positions.
//!
//! - `table`: double tables keyed by the exact position; unseen positions are worth 0.
//! - `table+mlp`: the chosen method. Double tables, an MLP on the bit planes as the default for
//!   unseen positions, distilled every `--gen-games` games from the table (and the previous one,
//!   weighted by `--forget`), then a fresh table whose entries start from the MLP.
//! - `table+mlp-auto`: the same method with the forgetting, the generation length and the
//!   exploration set from quantities measured during training (see auto.rs).
//! - `mlp`: no table. Double-DQN style: online network chooses, a frozen target network (synced
//!   every `--sync` games) evaluates; the backup target goes to a replay buffer and the online
//!   network takes one AdamW minibatch step per decision.
//! - `mlp-dist`: as `mlp`, but the network outputs a categorical distribution over the final
//!   touchdown difference {-1, 0, +1}; children's distributions are mixed by dice probability
//!   (flipped for the opponent); cross-entropy loss; actions by expected value.
//! - `mlp-boot`: as `mlp` with `--heads` heads on a shared trunk; each sample trains a random half
//!   of the heads; each game acts greedily with one randomly chosen head (bootstrapped DQN);
//!   evaluated by the mean of the heads.

use crate::actions::{legal_actions, Cand};
use crate::game::*;
use crate::induce::{regret_with, Dataset};
use crate::mlp::{Loss, Mlp};
use crate::planes::planes;
use crate::roster::TeamDef;
use crate::solver::hkey;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

#[derive(Clone)]
pub struct RlCfg {
    pub games: usize,
    pub every: usize,
    pub explore: f32,
    pub h1: usize,
    pub gen_games: usize,
    pub distill_epochs: usize,
    pub forget: f32,
    pub heads: usize,
    pub replay: usize,
    pub batch: usize,
    pub sync: usize,
    pub lr: f32,
    pub wd: f32,
    pub seed: u64,
    /// table+mlp-cont: at most this many tables kept
    pub keep_max: usize,
    /// per-game exploration: game g uses explore_list[g % len] (empty: always `explore`)
    pub explore_list: Vec<f32>,
    /// table+mlp-cont: learner steps per game, batch size, games between publishing the MLP to
    /// the players, games per table, games between layer resets (table+mlp-cont-reset), layer
    pub cont_steps: usize,
    pub cont_batch: usize,
    pub cont_publish: usize,
    pub cont_table: usize,
    pub cont_reset: usize,
    pub cont_reset_layer: String,
    pub learners: Vec<String>,
    pub out: String,
}

/// (games, regret per decision, optimal share, R² of exact child values)
pub(crate) type Curve = Vec<(usize, f32, f32, f32)>;

pub(crate) struct Child {
    pub p: f32,
    pub sign: f32,
    pub term: Option<f32>,
    pub key: u128,
    pub planes: Vec<crate::planes::Feat>,
    /// score difference for the side to move in the child (non-terminal children)
    pub d: f32,
}

fn diff(gs: &GameState, p: usize) -> f32 {
    (gs.teams[p].score - gs.teams[1 - p].score) as f32
}

pub(crate) fn expand(gs: &GameState, eps: f64, need_planes: bool) -> (Vec<Cand>, Vec<Vec<Child>>) {
    let m = gs.active;
    let cands = legal_actions(gs);
    let kids = cands
        .iter()
        .map(|c| {
            gs.outcomes(&c.action, eps, 4096)
                .into_iter()
                .map(|(s, p)| {
                    if s.game_over {
                        Child { p: p as f32, sign: 1.0, term: Some(diff(&s, m)), key: 0, planes: vec![], d: 0.0 }
                    } else {
                        let pl = if need_planes {
                            let c = s.canonical();
                            planes(&c, c.active)
                        } else {
                            vec![]
                        };
                        Child { p: p as f32, sign: if s.active == m { 1.0 } else { -1.0 }, term: None, key: hkey(&s), planes: pl, d: diff(&s, s.active) }
                    }
                })
                .collect()
        })
        .collect();
    (cands, kids)
}

pub(crate) fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0).unwrap_or(0)
}

pub(crate) fn score(ds: &Dataset, v: &[f32]) -> (f32, f32, f32) {
    let (r, o) = regret_with(ds, |i| v[i]);
    let n = v.len().max(1) as f64;
    let mean = ds.cv.iter().map(|x| *x as f64).sum::<f64>() / n;
    let (mut sse, mut sst) = (0.0f64, 0.0f64);
    for i in 0..v.len() {
        sse += ((v[i] - ds.cv[i]) as f64).powi(2);
        sst += (ds.cv[i] as f64 - mean).powi(2);
    }
    (r, o, (1.0 - sse / sst.max(1e-12)) as f32)
}

pub(crate) fn new_game(teams: &[TeamDef; 2], g: usize, seed: u64) -> GameState {
    let (a, b) = if g % 2 == 0 { (&teams[0], &teams[1]) } else { (&teams[1], &teams[0]) };
    GameState::new(a, b, seed.wrapping_add(g as u64 * 104_729), false)
}

pub(crate) fn report(pb: &indicatif::ProgressBar, c: &Curve, extra: String) {
    if let Some((_, r, o, r2)) = c.last() {
        pb.set_message(format!("regret {r:.4}, optimal {:.1}%, R² {r2:.3}{extra}", o * 100.0));
    }
}

// ------------------------------------------------------------------ table learners

struct Cell {
    va: f32,
    na: u32,
    vb: f32,
    nb: u32,
    planes: Box<[crate::planes::Feat]>,
}

impl Cell {
    fn mean(&self) -> f32 {
        let n = self.na + self.nb;
        if n == 0 { 0.5 * (self.va + self.vb) } else { (self.va * self.na as f32 + self.vb * self.nb as f32) / n as f32 }
    }
}

fn learn_table(teams: &[TeamDef; 2], eps: f64, ds: &Dataset, cfg: &RlCfg, with_mlp: bool, pb: &indicatif::ProgressBar) -> Curve {
    let mut rng = SmallRng::seed_from_u64(cfg.seed + 1);
    let mut table: HashMap<u128, Cell> = HashMap::new();
    let mut prev: Option<HashMap<u128, Cell>> = None;
    let mut net = Mlp::new(cfg.h1, 32, 1, cfg.seed + 2);
    let mut fitted = false;
    let mut curve = vec![];
    let mut gens = 0;
    for g in 0..=cfg.games {
        if g % cfg.every == 0 {
            let v: Vec<f32> = (0..ds.feats.len())
                .into_par_iter()
                .map(|i| match table.get(&ds.ckey[i]) {
                    Some(c) => c.mean(),
                    None => if with_mlp && fitted { net.eval(&ds.planes[i])[0] } else { 0.0 },
                })
                .collect();
            let (r, o, r2) = score(ds, &v);
            curve.push((g, r, o, r2));
            report(pb, &curve, format!(", {} cells{}", table.len(), if with_mlp { format!(", {gens} fits") } else { String::new() }));
        }
        if g == cfg.games {
            break;
        }
        let mut gs = new_game(teams, g, cfg.seed);
        while !gs.game_over {
            gs.canonicalize();
            let m = gs.active;
            let (cands, kids) = expand(&gs, eps, with_mlp);
            let def = |pl: &[crate::planes::Feat]| if with_mlp && fitted { net.eval(pl)[0] } else { 0.0 };
            let (mut qa, mut qb) = (vec![0.0f32; cands.len()], vec![0.0f32; cands.len()]);
            for (a, ks) in kids.iter().enumerate() {
                for c in ks {
                    let (x, y) = match c.term {
                        Some(v) => (v, v),
                        None => match table.get(&c.key) {
                            Some(e) => (c.sign * e.va, c.sign * e.vb),
                            None => {
                                let d = c.sign * def(&c.planes);
                                (d, d)
                            }
                        },
                    };
                    qa[a] += c.p * x;
                    qb[a] += c.p * y;
                }
            }
            let use_a = rng.gen_bool(0.5);
            let (sel, ev) = if use_a { (&qa, &qb) } else { (&qb, &qa) };
            let target = ev[argmax(sel)];
            let e = table.entry(hkey(&gs)).or_insert_with(|| {
                let pl = if with_mlp { planes(&gs, m) } else { vec![] };
                let d = diff(&gs, m) + def(&pl);
                Cell { va: d, na: 0, vb: d, nb: 0, planes: pl.into_boxed_slice() }
            });
            if use_a {
                e.na += 1;
                e.va += (target - e.va) / (e.na as f32 + 1.0);
            } else {
                e.nb += 1;
                e.vb += (target - e.vb) / (e.nb as f32 + 1.0);
            }
            let avg: Vec<f32> = qa.iter().zip(&qb).map(|(x, y)| 0.5 * (x + y)).collect();
            let i = if rng.r#gen::<f32>() < cfg.eps_for(g) { rng.gen_range(0..cands.len()) } else { argmax(&avg) };
            gs.apply(&cands[i].action);
        }
        pb.inc(1);
        if with_mlp && (g + 1) % cfg.gen_games == 0 {
            // distillation: this table + the previous one (weighted by the forgetting factor)
            // (bits, [target], [weight]): the cells' values
            let mut data: Vec<(Box<[crate::planes::Feat]>, [f32; 1], [f32; 1])> = vec![];
            for (t, f) in [(Some(&table), 1.0f32), (prev.as_ref(), cfg.forget)] {
                let Some(t) = t else { continue };
                for e in t.values() {
                    let n = e.na + e.nb;
                    if n > 0 && f > 0.0 {
                        data.push((e.planes.clone(), [e.mean()], [(n as f32).min(8.0) * f]));
                    }
                }
            }
            if !data.is_empty() {
                let mut order: Vec<usize> = (0..data.len()).collect();
                for _ in 0..cfg.distill_epochs {
                    order.shuffle(&mut rng);
                    for chunk in order.chunks(cfg.batch.max(1)) {
                        let b: Vec<(&[crate::planes::Feat], &[f32], &[f32])> = chunk.iter().map(|&i| (&data[i].0[..], &data[i].1[..], &data[i].2[..])).collect();
                        net.step(&b, Loss::Mse, cfg.lr, cfg.wd);
                    }
                }
                fitted = true;
                gens += 1;
            }
            prev = Some(std::mem::take(&mut table));
        }
    }
    curve
}

// ------------------------------------------------------------------ network learners

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Direct,
    Dist,
    Boot(usize),
}

const ATOMS: [f32; 3] = [-1.0, 0.0, 1.0];

fn softmax(o: &[f32]) -> [f32; 3] {
    let mx = o.iter().cloned().fold(f32::MIN, f32::max);
    let e = [(o[0] - mx).exp(), (o[1] - mx).exp(), (o[2] - mx).exp()];
    let s = e[0] + e[1] + e[2];
    [e[0] / s, e[1] / s, e[2] / s]
}

fn value_of(kind: Kind, o: &[f32]) -> f32 {
    match kind {
        Kind::Direct => o[0],
        Kind::Dist => {
            let p = softmax(o);
            p[0] * ATOMS[0] + p[1] * ATOMS[1] + p[2] * ATOMS[2]
        }
        Kind::Boot(h) => o.iter().sum::<f32>() / h as f32,
    }
}

fn atom_of(v: f32) -> usize {
    if v < -0.5 { 0 } else if v > 0.5 { 2 } else { 1 }
}

/// Per action: the vector the learner backs up (one value per head, or a 3-atom distribution).
fn backup(kind: Kind, k: usize, kids: &[Vec<Child>], net: &Mlp) -> Vec<Vec<f32>> {
    kids.iter()
        .map(|ks| {
            let mut acc = vec![0.0f32; k];
            for c in ks {
                match (kind, c.term) {
                    (Kind::Dist, Some(v)) => acc[atom_of(v)] += c.p,
                    (Kind::Dist, None) => {
                        let p = softmax(&net.eval(&c.planes));
                        for j in 0..3 {
                            // the opponent's distribution, seen from our side, is reversed
                            let src = if c.sign > 0.0 { j } else { 2 - j };
                            acc[j] += c.p * p[src];
                        }
                    }
                    (_, Some(v)) => acc.iter_mut().for_each(|a| *a += c.p * v),
                    (_, None) => {
                        let o = net.eval(&c.planes);
                        for j in 0..k {
                            acc[j] += c.p * c.sign * o[j];
                        }
                    }
                }
            }
            acc
        })
        .collect()
}

fn learn_net(teams: &[TeamDef; 2], eps: f64, ds: &Dataset, cfg: &RlCfg, kind: Kind, pb: &indicatif::ProgressBar) -> Curve {
    let k = match kind {
        Kind::Direct => 1,
        Kind::Dist => 3,
        Kind::Boot(h) => h,
    };
    let loss = if kind == Kind::Dist { Loss::CrossEntropy } else { Loss::Mse };
    let mut rng = SmallRng::seed_from_u64(cfg.seed + 11);
    let mut net = Mlp::new(cfg.h1, 32, k, cfg.seed + 12);
    let mut tgt = net.frozen();
    let mut replay: Vec<(Box<[crate::planes::Feat]>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(cfg.replay);
    let mut next = 0usize;
    let mut steps = 0usize;
    let mut curve = vec![];
    let ev = |o: &[f32], head: Option<usize>| -> f32 {
        match (kind, head) {
            (Kind::Boot(_), Some(h)) => o[h],
            _ => value_of(kind, o),
        }
    };
    for g in 0..=cfg.games {
        if g % cfg.every == 0 {
            let v: Vec<f32> = (0..ds.feats.len()).into_par_iter().map(|i| value_of(kind, &net.eval(&ds.planes[i]))).collect();
            let (r, o, r2) = score(ds, &v);
            curve.push((g, r, o, r2));
            report(pb, &curve, format!(", {} steps", steps));
        }
        if g == cfg.games {
            break;
        }
        if g % cfg.sync == 0 {
            tgt = net.frozen();
        }
        let head = if let Kind::Boot(h) = kind { Some(rng.gen_range(0..h)) } else { None };
        let mut gs = new_game(teams, g, cfg.seed);
        while !gs.game_over {
            gs.canonicalize();
            let (cands, kids) = expand(&gs, eps, true);
            let on = backup(kind, k, &kids, &net);
            let tg = backup(kind, k, &kids, &tgt);
            // value of each action for choosing: per head (boot) or expected value
            let choose = |b: &Vec<f32>, h: Option<usize>| -> f32 {
                match kind {
                    Kind::Dist => b.iter().zip(ATOMS).map(|(p, a)| p * a).sum(),
                    _ => ev(b, h),
                }
            };
            let (target, mask): (Vec<f32>, Vec<f32>) = match kind {
                Kind::Direct => {
                    let q: Vec<f32> = on.iter().map(|b| b[0]).collect();
                    (vec![tg[argmax(&q)][0]], vec![1.0])
                }
                Kind::Dist => {
                    let q: Vec<f32> = on.iter().map(|b| choose(b, None)).collect();
                    (tg[argmax(&q)].clone(), vec![1.0; 3])
                }
                Kind::Boot(h) => {
                    let t = (0..h).map(|j| {
                        let q: Vec<f32> = on.iter().map(|b| b[j]).collect();
                        tg[argmax(&q)][j]
                    });
                    (t.collect(), (0..h).map(|_| if rng.gen_bool(0.5) { 1.0 } else { 0.0 }).collect())
                }
            };
            let item = (planes(&gs, gs.active).into_boxed_slice(), target, mask);
            if replay.len() < cfg.replay {
                replay.push(item);
            } else {
                replay[next] = item;
                next = (next + 1) % cfg.replay;
            }
            if replay.len() >= cfg.batch {
                let batch: Vec<(&[crate::planes::Feat], &[f32], &[f32])> = (0..cfg.batch)
                    .map(|_| {
                        let r = &replay[rng.gen_range(0..replay.len())];
                        (&*r.0, &r.1[..], &r.2[..])
                    })
                    .collect();
                net.step(&batch, loss, cfg.lr, cfg.wd);
                steps += 1;
            }
            let q: Vec<f32> = on.iter().map(|b| choose(b, head)).collect();
            let eps_act = if head.is_some() { cfg.eps_for(g) * 0.25 } else { cfg.eps_for(g) };
            let i = if rng.r#gen::<f32>() < eps_act { rng.gen_range(0..cands.len()) } else { argmax(&q) };
            gs.apply(&cands[i].action);
        }
        pb.inc(1);
    }
    curve
}

impl RlCfg {
    /// Exploration rate for game `g`.
    pub fn eps_for(&self, g: usize) -> f32 {
        if self.explore_list.is_empty() { self.explore } else { self.explore_list[g % self.explore_list.len()] }
    }
}

// ------------------------------------------------------------------ driver

pub fn run(teams: &[TeamDef; 2], eps: f64, ds: &Dataset, cfg: &RlCfg, t0: Instant) {
    std::fs::create_dir_all(&cfg.out).ok();
    println!(
        "\n[{:>6.1}s] learning vs the exact solution: {} games each, scored every {} on {} decision positions ({} children){}",
        t0.elapsed().as_secs_f32(),
        cfg.games,
        cfg.every,
        ds.states.len(),
        ds.feats.len(),
        if sym_on() { " | --sym" } else { "" }
    );
    println!(
        "  MLP: bit planes -> {} -> 32 -> heads, AdamW lr {} wd {} | table+mlp: fit every {} games, {} epochs, forget {} | nets: batch {}, replay {}, target sync every {} games, {} bootstrap heads",
        cfg.h1, cfg.lr, cfg.wd, cfg.gen_games, cfg.distill_epochs, cfg.forget, cfg.batch, cfg.replay, cfg.sync, cfg.heads
    );
    let mp = indicatif::MultiProgress::new();
    let curves: Vec<(String, Curve, f64)> = cfg
        .learners
        .par_iter()
        .flat_map(|name| {
            let pb = mp.add(crate::ui::bar(cfg.games as u64, name, "games"));
            let t = Instant::now();
            let c = match name.as_str() {
                "table" => learn_table(teams, eps, ds, cfg, false, &pb),
                "table+mlp" => learn_table(teams, eps, ds, cfg, true, &pb),
                "table+mlp-cont" => {
                    let mut c = cfg.clone();
                    c.cont_reset = 0;
                    crate::cont::learn_cont(teams, eps, ds, &c, &pb)
                }
                "table+mlp-cont-reset" => crate::cont::learn_cont(teams, eps, ds, cfg, &pb),
                "mlp" => learn_net(teams, eps, ds, cfg, Kind::Direct, &pb),
                "mlp-dist" => learn_net(teams, eps, ds, cfg, Kind::Dist, &pb),
                "mlp-boot" => learn_net(teams, eps, ds, cfg, Kind::Boot(cfg.heads), &pb),
                other => panic!("unknown learner {other} (table, table+mlp, table+mlp-cont, table+mlp-cont-reset, mlp, mlp-dist, mlp-boot)"),
            };
            crate::ui::finish(&pb, name, "games");
            vec![(name.clone(), c, t.elapsed().as_secs_f64())]
        })
        .collect();

    let mut f = std::fs::File::create(format!("{}/rl.csv", cfg.out)).unwrap();
    writeln!(f, "learner,games,regret,optimal,r2").unwrap();
    for (n, c, _) in &curves {
        for (g, r, o, r2) in c {
            writeln!(f, "\"{n}\",{g},{r:.5},{o:.4},{r2:.4}").unwrap();
        }
    }
    println!("\n  regret per decision vs the exact solution (TD; 0 = optimal), R² of exact child values in brackets:");
    print!("  {:>7}", "games");
    for (n, _, _) in &curves {
        print!("  {:>20}", n);
    }
    println!();
    for row in 0..curves[0].1.len() {
        print!("  {:>7}", curves[0].1[row].0);
        for (_, c, _) in &curves {
            print!("  {:>11.4} ({:>6.3})", c[row].1, c[row].3);
        }
        println!();
    }
    print!("  {:>7}", "time");
    for (_, _, s) in &curves {
        print!("  {:>19.0}s", s);
    }
    println!();
    let series = |idx: usize| -> Vec<(String, Vec<(f64, f64)>)> {
        curves.iter().map(|(n, c, _)| (n.clone(), c.iter().map(|x| (x.0 as f64, if idx == 1 { x.1 as f64 } else { x.3 as f64 })).collect())).collect()
    };
    crate::plot::lines(&format!("{}/rl_regret.pdf", cfg.out), "Regret vs the exact solution while learning (lower is better)", "self-play games", "regret per decision (TD)", &series(1), &[], false, true);
    crate::plot::lines(&format!("{}/rl_r2.pdf", cfg.out), "R² of the exact values while learning (higher is better)", "self-play games", "R²", &series(3), &[], false, false);
    println!("[{:>6.1}s] outputs in {}/ (rl.csv, rl_regret.pdf, rl_r2.pdf)", t0.elapsed().as_secs_f32(), cfg.out);
}

/// Branch exp/sets: score every checkpoint of a train-auto run (RUN/checkpoints/index.csv, plus
/// RUN/learner/latest.net) against the exact solution, the network alone: value = score
/// difference + network. Writes RUN/exact_scores.csv (name, hours, games, regret, optimal, r2).
pub fn score_run(ds: &Dataset, run: &str) {
    use std::io::Write;
    let mut models: Vec<(String, String, String, String)> = vec![];
    if let Ok(t) = std::fs::read_to_string(format!("{run}/checkpoints/index.csv")) {
        for l in t.lines().skip(1) {
            let c: Vec<&str> = l.split(',').collect();
            if c.len() >= 4 {
                models.push((c[0].into(), c[1].into(), c[2].into(), c[3].into()));
            }
        }
    }
    models.push(("latest".into(), "".into(), "".into(), format!("{run}/learner/latest.net")));
    let mut out = std::fs::File::create(format!("{run}/exact_scores.csv")).expect("exact_scores.csv");
    writeln!(out, "name,hours,games,regret,optimal,r2").ok();
    println!("  {:8} {:>7} {:>11} {:>8} {:>8} {:>6}", "model", "hours", "games", "regret", "optimal", "R²");
    for (name, hours, games, path) in models {
        let net = match crate::net::Net::load(&path) {
            Ok(n) => n,
            Err(e) => {
                println!("  {name}: {e}");
                continue;
            }
        };
        let val: Vec<f32> = (0..ds.feats.len()).into_par_iter().map(|i| ds.cd[i] + net.eval(&ds.planes[i])).collect();
        let (r, o, r2) = score(ds, &val);
        println!("  {name:8} {hours:>7} {games:>11} {r:8.4} {:7.1}% {r2:6.3}", 100.0 * o);
        writeln!(out, "{name},{hours},{games},{r},{o},{r2}").ok();
    }
    println!("-> {run}/exact_scores.csv");
}
