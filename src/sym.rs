//! Symmetry check: is the game equivariant under the mirror y -> h-1-y?
//!
//! For sampled positions s, compare the transition structure of s with that of mirror(s):
//! every action of s, with its outcome distribution mirrored, must appear as an action of
//! mirror(s) with the same outcome distribution (and vice versa). If that holds everywhere,
//! V*(mirror(s)) = V*(s) exactly, and the two can share one table entry (`--sym`).
//! Run with and without the action pruning, since pruning (a top-N choice of destinations)
//! may break ties in an order that is not mirror-symmetric.

use crate::actions::{all_actions, legal_actions};
use crate::agents::{decide, Bot};
use crate::game::*;
use crate::roster::TeamDef;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

type Dist = Vec<(Vec<u8>, u32)>;

fn dists(g: &GameState, pruned: bool, eps: f64, mirror_out: bool) -> Vec<Dist> {
    let cands = if pruned { legal_actions(g) } else { all_actions(g) };
    let mut out: Vec<Dist> = cands
        .iter()
        .map(|c| {
            let mut acc: std::collections::BTreeMap<Vec<u8>, f64> = Default::default();
            for (o, p) in g.outcomes(&c.action, eps, 4096) {
                let k = o.key();
                *acc.entry(if mirror_out { mirror_key(&k) } else { k }).or_insert(0.0) += p;
            }
            acc.into_iter().map(|(k, p)| (k, (p * 1e5).round() as u32)).collect()
        })
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Returns (positions checked, equivariant, mismatches with differing action counts).
pub fn check(teams: &[TeamDef; 2], pruned: bool, eps: f64, n: usize, seed: u64) -> (usize, usize, usize) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let pb = crate::ui::bar(n as u64, if pruned { "mirror (pruned)" } else { "mirror (all actions)" }, "positions");
    let (mut checked, mut ok, mut count_diff) = (0, 0, 0);
    let mut shown = 0;
    let mut g = 0u64;
    while checked < n {
        g += 1;
        let (a, b) = if g % 2 == 0 { (&teams[0], &teams[1]) } else { (&teams[1], &teams[0]) };
        let mut gs = GameState::new(a, b, seed.wrapping_add(g * 31), false);
        let bot = if g % 2 == 0 { Bot::Stock } else { Bot::Random };
        while !gs.game_over && checked < n {
            if rng.gen_bool(0.3) {
                let s = gs.from_key(&gs.key());
                let m = s.mirrored();
                let ds = dists(&s, pruned, eps, true);
                let dm = dists(&m, pruned, eps, false);
                checked += 1;
                if ds == dm {
                    ok += 1;
                } else {
                    if ds.len() != dm.len() {
                        count_diff += 1;
                    }
                    if shown < 2 {
                        shown += 1;
                        pb.println(format!(
                            "  mismatch: {} distinct actions vs {} for the mirror image; {} of them match",
                            ds.len(),
                            dm.len(),
                            ds.iter().filter(|d| dm.contains(d)).count()
                        ));
                    }
                }
                pb.inc(1);
            }
            let act = decide(&bot, &gs, &mut rng);
            gs.apply(&act);
        }
    }
    crate::ui::finish(&pb, "mirror check", "positions");
    (checked, ok, count_diff)
}

pub fn run(teams: &[TeamDef; 2], eps: f64, n: usize, seed: u64) {
    println!("== mirror symmetry check (y -> {}-1-y), {} positions from stock/random games ==", rules().h, n);
    for pruned in [false, true] {
        let (c, ok, cd) = check(teams, pruned, eps, n, seed);
        println!(
            "  {:<22} {}/{} positions equivariant ({:.2}%), {} with a different number of actions",
            if pruned { "pruned actions:" } else { "all actions:" },
            ok,
            c,
            100.0 * ok as f64 / c.max(1) as f64,
            cd
        );
    }
    println!("  100% means the engine is mirror-equivariant as is. Below 100% with the same number of actions:");
    println!("  the rules are symmetric but the engine's tie-breaks are not (among equally safe paths, among");
    println!("  push squares equally far from the sideline it takes the first in a fixed direction order).");
    println!("  --sym makes every decision in the canonical frame (the smaller of key and mirrored key), which");
    println!("  defines the tie-breaks consistently: the game is then exactly symmetric and positions share keys.");
    let mut rng = SmallRng::seed_from_u64(seed + 1);
    let (mut n0, mut self_sym) = (0usize, 0usize);
    let mut g = 0u64;
    while n0 < n {
        g += 1;
        let mut gs = GameState::new(&teams[g as usize % 2], &teams[1 - g as usize % 2], seed + g, false);
        while !gs.game_over && n0 < n {
            let k = gs.key();
            n0 += 1;
            self_sym += (mirror_key(&k) == k) as usize;
            let act = decide(&Bot::Random, &gs, &mut rng);
            gs.apply(&act);
        }
    }
    println!("  {:.1}% of sampled positions are their own mirror image; for the rest, a table keyed with --sym", 100.0 * self_sym as f64 / n0 as f64);
    println!("  needs one entry where it needed two (whenever both images occur). `make count-2v2 ARGS=--sym` gives the exact count.");
}
