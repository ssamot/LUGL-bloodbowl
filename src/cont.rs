//! `table+mlp-cont`: the table + MLP method with a learner that never stops.
//!
//! Actor: plays with the current table (Gaussian entries as in auto.rs) and a published snapshot
//! of the MLP for positions not in the table (and as each new entry's prior).
//! Learner: after every game takes `cont_steps` AdamW minibatch steps on positions sampled from
//! the current table and the kept older tables; targets are the entries' data-only means as they
//! stand at that moment, weighted 1/(var + d² + e²) (d² = how far the snapshot that bootstrapped
//! that table has drifted from the learner, e² = the learner's error on fresh batches, measured
//! before each step).
//! Every `cont_publish` games the actor gets a fresh snapshot; every `cont_table` games the table
//! is rotated into the kept tables (at most `keep_max`) and a fresh one starts from the snapshot;
//! every `cont_reset` games (0 = never) the learner's `cont_reset_layer` is re-initialised, and the
//! players keep the previous snapshot until the learner's error is back to its pre-reset level
//! (at most 10 publish intervals).
//!
//! In the mini game everything runs in one thread, interleaved, so the comparison is about the
//! algorithm; in the full game the learner would run alongside the actors.

use crate::induce::Dataset;
use crate::mlp::{Loss, Mlp};
use crate::planes::planes;
use crate::rl::{argmax, expand, new_game, report, score, Curve, RlCfg};
use crate::roster::TeamDef;
use crate::solver::hkey;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;

struct Cell {
    m: f32,
    sa: f64,
    wa: f64,
    sb: f64,
    wb: f64,
    diff: f32,
    planes: Box<[crate::planes::Feat]>,
}

impl Cell {
    fn half(&self, pp: f64, a: bool) -> f32 {
        let (s, w) = if a { (self.sa, self.wa) } else { (self.sb, self.wb) };
        ((self.m as f64 * pp + s) / (pp + w)) as f32
    }
    fn mean(&self, pp: f64) -> f32 {
        ((self.m as f64 * pp + self.sa + self.sb) / (pp + self.wa + self.wb)) as f32
    }
    fn var(&self, pp: f64) -> f32 {
        (1.0 / (pp + self.wa + self.wb)) as f32
    }
}

struct Tab {
    cells: HashMap<u128, Cell>,
    keys: Vec<u128>,
    /// the snapshot that bootstrapped this table
    snap: Mlp,
    /// its drift from the learner (refreshed at each publish)
    d2: f32,
}

fn v(net: &Mlp, pl: &[crate::planes::Feat]) -> f32 {
    net.eval(pl)[0]
}

fn drift(a: &Mlp, b: &Mlp, probe: &[Box<[crate::planes::Feat]>]) -> f32 {
    let s: f32 = probe.iter().map(|p| { let d = v(a, p) - v(b, p); d * d }).sum();
    s / probe.len().max(1) as f32
}

pub fn learn_cont(teams: &[TeamDef; 2], eps: f64, ds: &Dataset, cfg: &RlCfg, pb: &indicatif::ProgressBar) -> Curve {
    let mut rng = SmallRng::seed_from_u64(cfg.seed + 31);
    let mut learner = Mlp::new(cfg.h1, 32, 1, cfg.seed + 32);
    let mut snap = learner.frozen();
    let mut cur = Tab { cells: HashMap::new(), keys: vec![], snap: snap.frozen(), d2: 0.0 };
    let mut olds: Vec<Tab> = vec![];
    let mut tau2: f64 = 1.0;
    let (mut tau_acc, mut tau_den, mut tau_n) = (0.0f64, 0.0f64, 0usize);
    let mut e2: f32 = 1.0;
    let mut probe: Vec<Box<[crate::planes::Feat]>> = vec![];
    let mut seen = 0usize;
    let mut steps = 0usize;
    let mut last_reset = 0usize;
    let mut e2_before = f32::MAX;
    let mut curve = vec![];
    for g in 0..=cfg.games {
        if g % cfg.every == 0 {
            let pp = 1.0 / tau2;
            let val: Vec<f32> = (0..ds.feats.len())
                .into_par_iter()
                .map(|i| match cur.cells.get(&ds.ckey[i]) {
                    Some(c) => c.mean(pp),
                    None => ds.cd[i] + v(&snap, &ds.planes[i]),
                })
                .collect();
            let (r, o, r2) = score(ds, &val);
            curve.push((g, r, o, r2));
            report(pb, &curve, format!(", {} cells, {} old, {steps} steps, e² {e2:.4}", cur.cells.len(), olds.len()));
        }
        if g == cfg.games {
            break;
        }
        // ---- actor: one game
        let mut gs = new_game(teams, g, cfg.seed);
        while !gs.game_over {
            gs.canonicalize();
            let m = gs.active;
            let pp = 1.0 / tau2;
            let (cands, kids) = expand(&gs, eps, true);
            let n = cands.len();
            let (mut qa, mut qb, mut vu, mut vt) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
            for (a, ks) in kids.iter().enumerate() {
                for c in ks {
                    match c.term {
                        Some(x) => {
                            qa[a] += c.p * x;
                            qb[a] += c.p * x;
                        }
                        None => match cur.cells.get(&c.key) {
                            Some(e) => {
                                qa[a] += c.p * c.sign * e.half(pp, true);
                                qb[a] += c.p * c.sign * e.half(pp, false);
                                vt[a] += c.p * c.p * e.var(pp);
                            }
                            None => {
                                let d = c.sign * (c.d + v(&snap, &c.planes));
                                qa[a] += c.p * d;
                                qb[a] += c.p * d;
                                vu[a] += c.p * c.p;
                            }
                        },
                    }
                }
            }
            let use_a = rng.gen_bool(0.5);
            let (sel, ev) = if use_a { (&qa, &qb) } else { (&qb, &qa) };
            let ai = argmax(sel);
            let target = ev[ai];
            let var_t = (tau2 as f32 * vu[ai] + vt[ai]).max(0.01 * tau2 as f32 + 1e-6);
            let pl = planes(&gs, m);
            let d0 = (gs.teams[m].score - gs.teams[1 - m].score) as f32;
            let prior = d0 + v(&snap, &pl);
            let r = (target - prior) as f64;
            tau_acc += r * r - vt[ai] as f64;
            tau_den += 1.0 + vu[ai] as f64;
            tau_n += 1;
            seen += 1;
            if probe.len() < 500 {
                probe.push(pl.clone().into_boxed_slice());
            } else if rng.gen_range(0..seen) < 500 {
                let j = rng.gen_range(0..500);
                probe[j] = pl.clone().into_boxed_slice();
            }
            let k = hkey(&gs);
            let e = cur.cells.entry(k).or_insert_with(|| {
                cur.keys.push(k);
                Cell { m: prior, sa: 0.0, wa: 0.0, sb: 0.0, wb: 0.0, diff: d0, planes: pl.into_boxed_slice() }
            });
            let w = 1.0 / var_t as f64;
            if use_a {
                e.sa += w * target as f64;
                e.wa += w;
            } else {
                e.sb += w * target as f64;
                e.wb += w;
            }
            let i = if rng.r#gen::<f32>() < cfg.eps_for(g) {
                rng.gen_range(0..n)
            } else {
                let avg: Vec<f32> = qa.iter().zip(&qb).map(|(x, y)| 0.5 * (x + y)).collect();
                argmax(&avg)
            };
            gs.apply(&cands[i].action);
        }
        pb.inc(1);
        if tau_n >= 200 {
            tau2 = (tau_acc / tau_den).max(1e-4);
            // forget slowly: the MLP keeps changing
            tau_acc *= 0.5;
            tau_den *= 0.5;
            tau_n /= 2;
        }
        // ---- learner: a few steps on samples from the live tables
        let total: usize = cur.keys.len() + olds.iter().map(|t| t.keys.len()).sum::<usize>();
        if total > 0 {
            for _ in 0..cfg.cont_steps {
                let mut items: Vec<(Box<[crate::planes::Feat]>, f32, f32)> = Vec::with_capacity(cfg.cont_batch);
                for _ in 0..cfg.cont_batch {
                    let mut r = rng.gen_range(0..total);
                    let t = if r < cur.keys.len() {
                        &cur
                    } else {
                        r -= cur.keys.len();
                        let mut pick = &olds[0];
                        for o in &olds {
                            if r < o.keys.len() {
                                pick = o;
                                break;
                            }
                            r -= o.keys.len();
                        }
                        pick
                    };
                    let c = &t.cells[&t.keys[r]];
                    let w = c.wa + c.wb;
                    if w <= 0.0 {
                        continue;
                    }
                    let mean = ((c.sa + c.sb) / w) as f32;
                    let var = (1.0 / w) as f32;
                    items.push((c.planes.clone(), mean - c.diff, 1.0 / (var + t.d2 + e2).max(1e-6)));
                }
                if items.is_empty() {
                    continue;
                }
                // prequential error: the learner's error on this fresh batch before the step
                let pre: f32 = items.iter().map(|(p, t, _)| { let d = v(&learner, p) - t; d * d }).sum::<f32>() / items.len() as f32;
                e2 = 0.98 * e2 + 0.02 * pre;
                let mw = items.iter().map(|x| x.2).sum::<f32>() / items.len() as f32;
                let tg: Vec<[f32; 1]> = items.iter().map(|x| [x.1]).collect();
                let wt: Vec<[f32; 1]> = items.iter().map(|x| [x.2 / mw]).collect();
                let batch: Vec<(&[crate::planes::Feat], &[f32], &[f32])> = items.iter().enumerate().map(|(i, x)| (&*x.0, &tg[i][..], &wt[i][..])).collect();
                learner.step(&batch, Loss::Mse, cfg.lr, cfg.wd);
                steps += 1;
            }
        }
        let gp = g + 1;
        if cfg.cont_reset > 0 && gp % cfg.cont_reset == 0 {
            learner.reset(&cfg.cont_reset_layer, cfg.seed + gp as u64);
            last_reset = gp;
            e2_before = e2;
        }
        // after a reset the players keep the previous snapshot for at least one publish interval,
        // then until the learner's error is back within 10% of its pre-reset level (at most 10)
        let since = gp - last_reset;
        let recovering = last_reset > 0 && since < 10 * cfg.cont_publish && (since < cfg.cont_publish || e2 > 1.1 * e2_before);
        if gp % cfg.cont_publish == 0 && !recovering {
            snap = learner.frozen();
            for o in olds.iter_mut() {
                o.d2 = drift(&o.snap, &snap, &probe);
            }
            cur.d2 = drift(&cur.snap, &snap, &probe);
        }
        if gp % cfg.cont_table == 0 {
            let old = std::mem::replace(&mut cur, Tab { cells: HashMap::new(), keys: vec![], snap: snap.frozen(), d2: 0.0 });
            olds.push(old);
            while olds.len() > cfg.keep_max {
                olds.remove(0);
            }
        }
    }
    curve
}

pub fn dump_ds(dir: &str, ds: &Dataset) {
    use std::io::Write;
    std::fs::create_dir_all(dir).ok();
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{dir}/children.jsonl")).unwrap());
    for i in 0..ds.cv.len() {
        writeln!(f, "{{\"x\":{:?},\"v\":{},\"d\":{},\"k\":\"{:x}\"}}", &ds.planes[i][..], ds.cv[i], ds.cd[i], ds.ckey[i]).unwrap();
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{dir}/states.jsonl")).unwrap());
    for st in &ds.states {
        let acts: Vec<String> = st
            .acts
            .iter()
            .map(|es| format!("[{}]", es.iter().map(|e| format!("[{},{},{},{}]", e.p, if e.child == u32::MAX { -1 } else { e.child as i64 }, e.sign, e.term)).collect::<Vec<_>>().join(",")))
            .collect();
        writeln!(f, "{{\"vstar\":{},\"q\":{:?},\"acts\":[{}]}}", st.vstar, st.q, acts.join(",")).unwrap();
    }
    eprintln!("dumped {} decisions and {} child positions to {dir}/", ds.states.len(), ds.cv.len());
}
