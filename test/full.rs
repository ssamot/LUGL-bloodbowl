//! Full-game tests (BB2016, the botbowl ruleset): engine invariants, encoding and the value network.
use blood_bowl_rl::actions::{all_actions, legal_actions};
use blood_bowl_rl::agents::{decide, play_game, Bot};
use blood_bowl_rl::game::*;
use blood_bowl_rl::net::Net;
use blood_bowl_rl::planes::{nin, planes};
use blood_bowl_rl::roster::{load_races, load_rules_file, load_team, TeamDef};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use std::path::Path;

fn teams() -> [TeamDef; 2] {
    set_rules(Rules::bb2016());
    let races = load_races(Path::new("data/bb2016")).unwrap();
    let rules = load_rules_file(Path::new("data/bb2016/rules.toml"));
    let t = |p: &str| load_team(Path::new(p), &races, &rules).0.unwrap();
    [t("data/bb2016/teams/human.toml"), t("data/bb2016/teams/human.toml")]
}

/// Positions from a few stock-vs-random games.
fn positions(n: usize) -> Vec<GameState> {
    let tm = teams();
    let mut out = vec![];
    let mut rng = SmallRng::seed_from_u64(3);
    let mut seed = 0;
    while out.len() < n {
        seed += 1;
        let mut gs = GameState::new(&tm[0], &tm[1], seed, false);
        let mut k = 0;
        while !gs.game_over && out.len() < n {
            if k % 7 == 0 {
                out.push(gs.clone());
            }
            k += 1;
            let bot = if gs.active == 0 { Bot::Stock } else { Bot::Random };
            let a = decide(&bot, &gs, &mut rng);
            gs.apply(&a);
        }
    }
    out
}

#[test]
fn outcome_probabilities_sum_to_one() {
    for gs in positions(40) {
        for c in legal_actions(&gs) {
            let o = gs.outcomes(&c.action, 0.01, 512);
            let s: f64 = o.iter().map(|x| x.1).sum();
            assert!((s - 1.0).abs() < 1e-6, "sum {s}");
            assert!(o.iter().all(|x| x.1 > 0.0));
        }
    }
}

#[test]
fn all_actions_superset_of_legal_actions() {
    for gs in positions(15) {
        let all = all_actions(&gs);
        for c in legal_actions(&gs) {
            if let Action::Move { pid, path } = &c.action {
                let dest = path.last().unwrap();
                assert!(all.iter().any(|a| matches!(&a.action, Action::Move { pid: p, path: q } if p == pid && q.last() == Some(dest))));
            }
        }
    }
}

#[test]
fn games_finish_and_stock_beats_random() {
    let tm = teams();
    let mut wins = 0;
    for s in 0..10 {
        let o = play_game(&tm[0], &tm[1], [&Bot::Stock, &Bot::Random], s, false);
        assert!(o.score[0] >= 0 && o.score[1] >= 0);
        wins += (o.score[0] > o.score[1]) as i32;
    }
    assert!(wins >= 7, "stock won only {wins}/10");
}

#[test]
fn keys_identify_positions() {
    let ps = positions(30);
    for p in &ps {
        assert_eq!(p.key(), p.clone().key());
    }
    let mut keys: Vec<Vec<u8>> = ps.iter().map(|p| p.key()).collect();
    keys.sort();
    keys.dedup();
    assert!(keys.len() > 20, "too many identical keys");
}

#[test]
fn planes_are_sorted_unique_and_in_range() {
    for gs in positions(30) {
        for p in 0..2 {
            let f = planes(&gs, p);
            assert!(f.windows(2).all(|w| w[0] < w[1]));
            assert!(f.iter().all(|&i| (i as usize) < nin()));
            assert!(f.len() > 50);
        }
    }
}

#[test]
fn untrained_network_roundtrips_as_checkpoint_zero() {
    let path = std::env::temp_dir().join("bb_test_untrained.net");
    Net::untrained().save(path.to_str().unwrap()).unwrap();
    let back = Net::load(path.to_str().unwrap()).unwrap();
    assert!(!back.trained());
    assert_eq!(back.eval(&planes(&positions(1)[0], 0)), 0.0);
}

#[test]
fn other_files_are_refused_with_a_reason() {
    let path = std::env::temp_dir().join("bb_test_old.net");
    std::fs::write(&path, b"BBOTHER\0rest").unwrap();
    let e = Net::load(path.to_str().unwrap()).err().unwrap();
    assert!(e.contains("not a model file"), "{e}");
}

#[test]
fn deep_sets_cache_gives_the_uncached_value_on_real_positions() {
    for (dp, pr) in [(0, 2), (32, 2), (32, 99)] {
        let net = Net::random(32, dp, pr, 3);
        let ds = net.ds.as_ref().unwrap();
        for g in positions(40) {
            let f = planes(&g, g.active);
            let v = ds.eval_nocache(&f);
            assert!((net.eval(&f) - v).abs() < 1e-4, "dp {dp} pr {pr}");
            assert!((net.eval(&f) - v).abs() < 1e-4, "second call (cache), dp {dp} pr {pr}");
        }
    }
}

#[test]
fn deep_sets_players_from_the_state_match_the_decoded_bits() {
    let mut n = 0;
    for g in positions(60) {
        n += blood_bowl_rl::dsets::check_state_keys(&g, 6).unwrap();
    }
    assert!(n > 500);
    let net = Net::random(32, 32, 2, 9);
    let ds = net.ds.as_ref().unwrap();
    for g in positions(30) {
        for p in 0..2 {
            assert_eq!(ds.eval_state(&g, p), ds.eval(&planes(&g, p)));
        }
    }
}
