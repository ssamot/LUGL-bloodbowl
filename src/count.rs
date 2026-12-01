//! Size analysis of the mini game's state space, layer by layer (one layer = one team-turn,
//! including positions part-way through the turn). Exact while a layer fits under the cap,
//! then sampled (upper estimates).

use crate::actions::{all_actions, legal_actions};
use crate::game::*;
use crate::roster::TeamDef;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

fn h64(k: &[u8]) -> u64 {
    let mut a = std::collections::hash_map::DefaultHasher::new();
    k.hash(&mut a);
    a.finish()
}

/// Expand one layer from `starts`: every position of this team-turn and the next layer's starts.
/// Returns (positions in layer, next starts) or None if the layer exceeds `cap`.
fn expand(template: &GameState, starts: &[Box<[u8]>], pruned: bool, eps: f64, cap: usize, pb: &indicatif::ProgressBar) -> Option<(usize, Vec<Box<[u8]>>)> {
    let mut seen: HashSet<u64> = HashSet::new();
    let mut next: HashMap<u64, Box<[u8]>> = HashMap::new();
    let mut stack: Vec<Box<[u8]>> = starts.to_vec();
    while let Some(k) = stack.pop() {
        if !seen.insert(h64(&k)) {
            continue;
        }
        if seen.len() % 10_000 == 0 {
            pb.set_position(seen.len() as u64);
            pb.set_message(format!("{} next-turn starts", next.len()));
        }
        if seen.len() > cap {
            return None;
        }
        let gs = template.from_key(&k);
        let layer = gs.turn_in_half;
        let cands = if pruned { legal_actions(&gs) } else { all_actions(&gs) };
        for c in &cands {
            for (s, _) in gs.outcomes(&c.action, eps, 4096) {
                if s.game_over {
                    continue;
                }
                let ck = s.canon_key();
                if s.turn_in_half == layer {
                    if !seen.contains(&h64(&ck)) {
                        stack.push(ck.into_boxed_slice());
                    }
                } else {
                    next.entry(h64(&ck)).or_insert_with(|| ck.into_boxed_slice());
                }
            }
        }
    }
    Some((seen.len(), next.into_values().collect()))
}

pub fn run(teams: &[TeamDef; 2], pruned: bool, eps: f64, cap: usize, samples: usize) {
    let r = rules();
    println!("== state-space count: {} vs {} | {}x{}, {} turns each | {} actions | dice cut-off {eps} ==", teams[0].name, teams[1].name, r.w, r.h, r.turns, if pruned { "pruned" } else { "all" });
    let template = GameState::new(&teams[0], &teams[1], 0, false);
    let mut starts: Vec<Box<[u8]>> = vec![];
    for seed in 0..64 {
        let k = GameState::new(&teams[0], &teams[1], seed, false).canon_key().into_boxed_slice();
        if !starts.contains(&k) {
            starts.push(k);
        }
    }
    let layers = 2 * r.turns as usize;
    let mut total_exact = 0usize;
    let mut est_start: Option<f64> = None; // estimated number of starts once sampling begins
    let mut rng = SmallRng::seed_from_u64(1);
    let mut total_est = 0.0f64;
    println!("  {:>5}  {:>16}  {:>16}  {}", "layer", "positions", "next starts", "method");
    for t in 0..layers {
        let pb = crate::ui::counter(&format!("layer {t}"), "positions");
        let exact = if est_start.is_none() { expand(&template, &starts, pruned, eps, cap, &pb) } else { None };
        pb.finish_and_clear();
        match exact {
            Some((n, next)) => {
                total_exact += n;
                total_est += n as f64;
                println!("  {:>5}  {:>16}  {:>16}  exact", t, n, next.len());
                starts = next;
            }
            None => {
                // Sample starts; expand each one's turn on its own (ignores overlap between
                // different starts, so the figures are upper estimates).
                let n_starts = est_start.unwrap_or(starts.len() as f64);
                let k = samples.min(starts.len());
                let pb = crate::ui::bar(k as u64, &format!("layer {t} sample"), "starts");
                let (mut sum_n, mut sum_m) = (0.0f64, 0.0f64);
                let mut new_starts: Vec<Box<[u8]>> = vec![];
                for _ in 0..k {
                    let s = starts[rng.gen_range(0..starts.len())].clone();
                    let (n, next) = expand(&template, &[s], pruned, eps, usize::MAX, &indicatif::ProgressBar::hidden()).unwrap();
                    sum_n += n as f64;
                    sum_m += next.len() as f64;
                    if new_starts.len() < 200_000 {
                        new_starts.extend(next.into_iter().take(50));
                    }
                    pb.inc(1);
                }
                pb.finish_and_clear();
                let est_layer = n_starts * sum_n / k as f64;
                let est_next = n_starts * sum_m / k as f64;
                total_est += est_layer;
                println!("  {:>5}  {:>16.3e}  {:>16.3e}  sampled from {k} of ~{:.3e} starts (upper bound: ignores overlap between starts;", t, est_layer, est_next, n_starts);
                println!("  {:>5}  {:>16}  {:>16}  on 2v2 5x3 it was ~10x the exact count, so expect ~{:.1e}-{:.1e})", "", "", "", est_layer / 10.0, est_layer / 5.0);
                est_start = Some(est_next);
                starts = new_starts;
            }
        }
    }
    if total_est > total_exact as f64 {
        println!("  total: ~{:.3e} positions (exact part {}; later layers estimated, upper side)", total_est, total_exact);
    } else {
        println!("  total: {} positions (exact)", total_exact);
    }
    let gb = |n: f64| -> f64 {
        let mut b = 1u64 << 10;
        while (b as f64) * 0.875 < n {
            b <<= 1;
        }
        b as f64 * 17.0 / 1e9
    };
    println!("  solver memory: ~{:.1} GB steady, ~{:.1} GB peak while growing; solution file ~{:.1} GB", gb(total_est), gb(total_est) * 1.5, total_est * 12.0 / 1e9);
    println!("  time at 40,000-60,000 positions/s: {:.0}-{:.0} minutes", total_est / 60_000.0 / 60.0, total_est / 40_000.0 / 60.0);
}
