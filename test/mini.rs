//! Mini-game tests: exact solver, saved solutions and induction features.
use blood_bowl_rl::game::*;
use blood_bowl_rl::induce::raw_features;
use blood_bowl_rl::roster::{load_races, load_rules_file, load_team, TeamDef};
use blood_bowl_rl::solver::{config_tag, Solver};
use std::path::Path;

fn teams() -> [TeamDef; 2] {
    set_rules(Rules::mini(7, 4, 2));
    let races = load_races(Path::new("data/mini")).unwrap();
    let rules = load_rules_file(Path::new("data/mini/rules.toml"));
    let t = |p: &str| load_team(Path::new(p), &races, &rules).0.unwrap();
    [t("data/mini/teams/home.toml"), t("data/mini/teams/away.toml")]
}

#[test]
fn exact_values_of_the_default_1v1_mini_game() {
    let tm = teams();
    let mut s = Solver::new(0.001);
    let mut seen = vec![];
    for seed in 0..64u64 {
        let gs = GameState::new(&tm[0], &tm[1], seed, false);
        if seen.iter().any(|(a, _)| *a == gs.active) {
            continue;
        }
        let v = s.value(&gs);
        assert!((-1.0..=1.0).contains(&v));
        seen.push((gs.active, v));
        if seen.len() == 2 {
            break;
        }
    }
    // regression values for 7x4, 2 turns, Human Blitzer vs Orc Blitzer, every legal action, eps 0.001
    let home = seen.iter().find(|x| x.0 == 0).unwrap().1;
    let away = seen.iter().find(|x| x.0 == 1).unwrap().1;
    assert!((home - 0.2831).abs() < 2e-3, "home-first value {home}");
    assert!((away - 0.2674).abs() < 2e-3, "away-first value {away}");

    // save / load with settings check
    let path = std::env::temp_dir().join("bb_test_solution.bin");
    let p = path.to_str().unwrap();
    s.save(p, &config_tag(&tm)).unwrap();
    let back = Solver::load(p, 0.001, false, &config_tag(&tm)).unwrap();
    assert_eq!(back.memo.len(), s.memo.len());
    assert!(Solver::load(p, 0.01, false, &config_tag(&tm)).is_err(), "mismatched eps must be refused");
}

#[test]
fn induction_features_are_deterministic() {
    let tm = teams();
    let gs = GameState::new(&tm[0], &tm[1], 1, false);
    assert_eq!(raw_features(&gs, 0), raw_features(&gs.clone(), 0));
    assert_eq!(raw_features(&gs, 0)[0], 2, "ball starts loose");
}

#[test]
fn deep_sets_players_from_the_state_match_the_decoded_bits() {
    let tm = teams();
    let mut n = 0;
    for seed in 0..20 {
        let mut gs = GameState::new(&tm[0], &tm[1], seed, false);
        let mut k = 0;
        while !gs.game_over && k < 12 {
            n += blood_bowl_rl::dsets::check_state_keys(&gs, 8).unwrap();
            let c = blood_bowl_rl::actions::legal_actions(&gs);
            gs.apply(&c[(seed as usize + k) % c.len()].action);
            k += 1;
        }
    }
    assert!(n > 200);
}
