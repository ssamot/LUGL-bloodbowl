//! Mirror-symmetry checks (y -> h-1-y). One sequential test, because `--sym` is a process-wide switch.
use blood_bowl_rl::actions::all_actions;
use blood_bowl_rl::agents::{decide, Bot};
use blood_bowl_rl::game::*;
use blood_bowl_rl::induce::raw_features;
use blood_bowl_rl::planes::{mirror_planes, planes};
use blood_bowl_rl::roster::{load_races, load_rules_file, load_team, TeamDef};
use blood_bowl_rl::solver::{hkey, Solver};
use rand::SeedableRng;
use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::Ordering;

fn teams() -> [TeamDef; 2] {
    set_rules(Rules::mini(7, 4, 2));
    let races = load_races(Path::new("data/mini")).unwrap();
    let rules = load_rules_file(Path::new("data/mini/rules.toml"));
    let t = |p: &str| load_team(Path::new(p), &races, &rules).0.unwrap();
    [t("data/mini/teams/home.toml"), t("data/mini/teams/away.toml")]
}

/// Positions from random and stock games.
fn positions(tm: &[TeamDef; 2], n: usize) -> Vec<GameState> {
    let mut rng = rand::rngs::SmallRng::seed_from_u64(11);
    let mut out = vec![];
    let mut g = 0u64;
    while out.len() < n {
        g += 1;
        let mut gs = GameState::new(&tm[(g % 2) as usize], &tm[1 - (g % 2) as usize], g, false);
        let bot = if g % 2 == 0 { Bot::Stock } else { Bot::Random };
        while !gs.game_over && out.len() < n {
            out.push(gs.from_key(&gs.key()));
            let a = decide(&bot, &gs, &mut rng);
            gs.apply(&a);
        }
    }
    out
}

fn solve_both(tm: &[TeamDef; 2]) -> (Vec<f32>, usize) {
    let mut s = Solver::new(0.001);
    let mut vals = vec![];
    let mut seen = vec![];
    for seed in 0..64u64 {
        let gs = GameState::new(&tm[0], &tm[1], seed, false);
        if seen.contains(&gs.active) {
            continue;
        }
        seen.push(gs.active);
        vals.push(s.value(&gs));
        if seen.len() == 2 {
            break;
        }
    }
    (vals, s.memo.len())
}

#[test]
fn mirror_symmetry() {
    let tm = teams();
    let ps = positions(&tm, 3000);

    // 1. keys: the mirror is an involution, matches the mirrored state, and both images share
    //    one canonical key / solver hash only when --sym is on.
    SYM.store(false, Ordering::Relaxed);
    let mut differ = 0;
    for s in &ps {
        let k = s.key();
        let m = s.mirrored();
        assert_eq!(mirror_key(&mirror_key(&k)), k, "mirror is not an involution");
        assert_eq!(m.key(), mirror_key(&k), "mirrored state does not have the mirrored key");
        differ += (m.key() != k) as usize;
    }
    assert!(differ > ps.len() * 9 / 10, "almost every position should differ from its mirror image");
    let off: HashSet<u128> = ps.iter().flat_map(|s| [hkey(s), hkey(&s.mirrored())]).collect();
    SYM.store(true, Ordering::Relaxed);
    for s in &ps {
        let m = s.mirrored();
        assert_eq!(s.canon_key(), m.canon_key(), "a position and its mirror image must share the canonical key");
        assert_eq!(hkey(s), hkey(&m));
        let c = s.canonical();
        assert_eq!(c.key(), s.canon_key(), "canonical state must carry the canonical key");
        let mut t = s.clone();
        t.canonicalize();
        assert_eq!(t.key(), s.canon_key(), "canonicalize must land on the representative");
    }
    let on: HashSet<u128> = ps.iter().flat_map(|s| [hkey(s), hkey(&s.mirrored())]).collect();
    assert!(on.len() * 2 <= off.len() + 2, "with --sym, both images of each position must collapse into one table entry ({} vs {})", on.len(), off.len());
    println!("table keys for {} positions and their mirror images: {} without --sym, {} with", ps.len(), off.len(), on.len());

    // 2. network inputs: mirroring the bit planes = bit planes of the mirrored position, both sides.
    for s in &ps {
        let m = s.mirrored();
        for p in 0..2 {
            assert_eq!(mirror_planes(&planes(s, p)), planes(&m, p), "plane mirroring does not commute");
        }
    }

    // 3. relational features: invariant under the mirror except ball_y (index 35), which flips.
    for s in &ps {
        let m = s.mirrored();
        let (a, b) = (raw_features(s, s.active), raw_features(&m, m.active));
        for j in 0..a.len() {
            if j == 35 {
                continue;
            }
            assert_eq!(a[j], b[j], "relational feature {} is not mirror-invariant", blood_bowl_rl::induce::FNAMES[j]);
        }
    }

    // 4. the rules are symmetric up to tie-breaks: s and its mirror always have the same number
    //    of actions (all actions). Which of two equal paths/push squares is taken may differ; --sym
    //    fixes that by deciding in the canonical frame.
    for s in ps.iter().take(500) {
        assert_eq!(all_actions(s).len(), all_actions(&s.mirrored()).len(), "mirror image has a different number of actions");
    }

    // 5. solver: with --sym the 1v1 needs fewer positions and the values move only by the
    //    tie-break convention (all actions).
    SYM.store(false, Ordering::Relaxed);
    let (v0, n0) = solve_both(&tm);
    SYM.store(true, Ordering::Relaxed);
    let (v1, n1) = solve_both(&tm);
    println!("1v1 7x4 solve: {n0} positions, values {v0:?} | --sym: {n1} positions, values {v1:?}");
    assert!((n1 as f64) < 0.75 * n0 as f64, "--sym should save at least 25% of positions");
    for (a, b) in v0.iter().zip(&v1) {
        assert!((a - b).abs() < 0.01, "values moved by more than the tie-break convention: {a} vs {b}");
    }

    // 6. symmetric solution: the value of the mirror image is the value of the position.
    let mut s = Solver::new(0.001);
    for p in ps.iter().filter(|p| !p.game_over).take(200) {
        let (a, b) = (s.value(p), s.value(&p.mirrored()));
        assert_eq!(a, b);
    }
    SYM.store(false, Ordering::Relaxed);
}
