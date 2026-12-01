//! `rel-bench`: speed of the Deep Sets evaluator (src/dsets.rs) in self-play order: for each
//! decision, every dice outcome of every action, decision after decision, so its per-player and
//! per-pair caches see realistic reuse. Random weights (speed does not depend on them).
//!   DS_WIDTHS=64,128  network widths      DS_RADII=-1,2,99  no pairs / pairs within 2 / every pair
//! "from bits" excludes building the bits (timed separately); "from state" is everything.
//! (Attention and other ways of relating players were timed too; see docs/experiments.md.)

use crate::dsets::{decode, Geo, NG};
use crate::planes::Feat;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::time::Instant;

pub fn run(teams: &[crate::roster::TeamDef; 2], decisions: usize, seed: u64) {
    let geo = Geo::current();
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut sets: Vec<Vec<Vec<Feat>>> = vec![];
    let mut states: Vec<Vec<crate::game::GameState>> = vec![];
    let mut parents: Vec<crate::game::GameState> = vec![];
    let (mut g, mut states_seen) = (0, 0usize);
    let t0 = Instant::now();
    let mut n_children = 0usize;
    let mut planes_time = 0.0f64;
    while sets.len() < decisions {
        let mut gs = crate::rl::new_game(teams, g, seed);
        g += 1;
        while !gs.game_over && sets.len() < decisions {
            gs.canonicalize();
            let cands = crate::actions::legal_actions(&gs);
            if cands.is_empty() {
                break;
            }
            states_seen += 1;
            if states_seen % 3 == 0 {
                let mut kids = vec![];
                let mut kst = vec![];
                for c in &cands {
                    for (s, _) in gs.outcomes(&c.action, 1e-3, 512) {
                        if s.game_over {
                            continue;
                        }
                        let mut s = s;
                        s.canonicalize();
                        let t = Instant::now();
                        let pl = crate::planes::planes(&s, s.active);
                        planes_time += t.elapsed().as_secs_f64();
                        kids.push(pl);
                        kst.push(s);
                    }
                }
                n_children += kids.len();
                sets.push(kids);
                states.push(kst);
                parents.push(gs.clone());
            }
            let a = rng.gen_range(0..cands.len());
            gs.apply(&cands[a].action);
        }
    }
    println!(
        "{} decisions, {} child positions ({:.0} per decision), generated in {:.1}s; building the input bits: {:.2} µs per position",
        sets.len(),
        n_children,
        n_children as f64 / sets.len() as f64,
        t0.elapsed().as_secs_f64(),
        1e6 * planes_time / n_children as f64
    );
    {
        let t = Instant::now();
        let (mut xs, mut rel, mut gg) = (vec![], vec![], [0.0f32; NG]);
        for kids in &sets {
            for f in kids {
                xs.clear();
                rel.clear();
                decode(&geo, f, &mut xs, &mut rel, &mut gg);
            }
        }
        let decode_us = 1e6 * t.elapsed().as_secs_f64() / n_children as f64;
        let t2 = Instant::now();
        let (mut ks, mut g2) = (vec![], [0.0f32; NG]);
        for kids in &states {
            for g in kids {
                crate::dsets::state_keys(g, g.active, &mut ks, &mut g2);
            }
        }
        let players_us = 1e6 * t2.elapsed().as_secs_f64() / n_children as f64;
        // how much a child shares with its decision position, and how many pairs there are
        let (mut npairs, mut same, mut tot, mut persp) = (0usize, 0usize, 0usize, 0usize);
        let mut pk = vec![];
        for (kids, par) in states.iter().zip(&parents) {
            for g in kids {
                crate::dsets::state_keys(par, g.active, &mut pk, &mut g2);
                crate::dsets::state_keys(g, g.active, &mut ks, &mut g2);
                persp += (g.active == par.active) as usize;
                tot += ks.len();
                same += ks.iter().filter(|k| pk.contains(k)).count();
                for a in &ks {
                    for b in &ks {
                        let ((x0, y0), (x1, y1)) = (a.xy(), b.xy());
                        let c = (x1 - x0).abs().max((y1 - y0).abs());
                        npairs += (c > 0 && c <= crate::dsets::PAIR_R) as usize;
                    }
                }
            }
        }
        let nk = n_children as f64;
        println!("  {:.1} players and {:.1} ordered pairs within {} squares per position; {:.0}% of child players are unchanged from the decision position, {:.0}% of children keep the side to move", tot as f64 / nk, npairs as f64 / nk, crate::dsets::PAIR_R, 100.0 * same as f64 / tot as f64, 100.0 * persp as f64 / nk);
        println!("  {:12} {:>12.2}", "decode bits", decode_us);
        println!("  {:12} {:>12} {:>14.2}", "players", "", players_us);
        println!("  {:12} {:>12} {:>14}", "model", "µs from bits", "µs from state");
        let widths: Vec<usize> = std::env::var("DS_WIDTHS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![64]);
        let radii: Vec<i32> = std::env::var("DS_RADII").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![-1, 2]);
        for (w, pr) in widths.iter().flat_map(|w| radii.iter().map(move |r| (*w, *r))) {
            let net = if pr < 0 { crate::dsets::DSets::new(w, 7) } else { crate::dsets::DSets::new_pairs(w, std::env::var("DS_PWIDTH").ok().and_then(|v| v.parse().ok()).unwrap_or(32), pr, 7) };
            let t = Instant::now();
            let mut s = 0.0;
            for kids in &sets {
                for f in kids {
                    s += net.eval(f);
                }
            }
            let from_bits = 1e6 * t.elapsed().as_secs_f64() / n_children as f64;
            let net = net.frozen(); // fresh caches
            let t = Instant::now();
            let mut s2 = 0.0;
            for kids in &states {
                for g in kids {
                    s2 += net.eval_state(g, g.active);
                }
            }
            let from_state = 1e6 * t.elapsed().as_secs_f64() / n_children as f64;
            println!(
                "  {:12} {:>12.2} {:>14.2}   ({}) ({s:.1} / {s2:.1})",
                format!("dsets{w}{}", if pr < 0 { String::new() } else { format!("+p{pr}") }),
                from_bits,
                from_state,
                net.describe()
            );
        }
    }
}
