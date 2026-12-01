//! BB2025 rules tests.
use blood_bowl_rl::actions::legal_actions;
use blood_bowl_rl::agents::{decide, Bot};
use blood_bowl_rl::game::*;
use blood_bowl_rl::roster::{load_races, load_rules_file, load_team, TeamDef};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use std::path::Path;

fn teams() -> [TeamDef; 2] {
    set_rules(Rules::bb2025());
    let races = load_races(Path::new("data/bb2025")).unwrap();
    let rules = load_rules_file(Path::new("data/bb2025/rules.toml"));
    let t = |p: &str| load_team(Path::new(p), &races, &rules).0.unwrap();
    [t("data/bb2025/teams/human.toml"), t("data/bb2025/teams/human.toml")]
}

fn positions(n: usize) -> Vec<GameState> {
    let tm = teams();
    let mut out = vec![];
    let mut rng = SmallRng::seed_from_u64(5);
    let mut seed = 0;
    while out.len() < n {
        seed += 1;
        let mut gs = GameState::new(&tm[0], &tm[1], seed, false);
        let mut k = 0;
        while !gs.game_over && out.len() < n {
            if k % 5 == 0 {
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
    for gs in positions(60) {
        for c in legal_actions(&gs) {
            let o = gs.outcomes(&c.action, 0.01, 512);
            let s: f64 = o.iter().map(|x| x.1).sum();
            assert!((s - 1.0).abs() < 1e-6, "sum {s} for {:?}", c.action);
        }
    }
}

#[test]
fn team_captain_has_pro_and_blitzers_tackle() {
    let tm = teams();
    let gs = GameState::new(&tm[0], &tm[1], 1, false);
    let pro: Vec<_> = gs.players.iter().filter(|p| p.team == 0 && p.has(skill::PRO)).collect();
    assert_eq!(pro.len(), 1);
    assert_eq!(pro[0].position, "Thrower");
    assert!(gs.players.iter().filter(|p| p.position == "Blitzer").all(|p| p.has(skill::BLOCK) && p.has(skill::TACKLE)));
}

#[test]
fn team_rerolls_have_no_limit_per_turn() {
    let tm = teams();
    let mut gs = GameState::new(&tm[0], &tm[1], 2, false);
    let a = gs.active;
    gs.teams[a].reroll_used = true;
    assert!(gs.can_team_reroll(a), "BB2025: a second team re-roll in the same turn");
}

#[test]
fn setups_are_legal() {
    let tm = teams();
    for seed in 0..200 {
        let gs = GameState::new(&tm[0], &tm[1], seed, false);
        let kicker = 1 - gs.active;
        let los = if kicker == 0 { 12 } else { 13 };
        let on: Vec<Pos> = gs.players.iter().filter(|p| p.team == kicker && p.pos.is_some()).map(|p| p.pos.unwrap()).collect();
        assert!(on.len() <= 11);
        let centre_los = on.iter().filter(|q| q.x == los && (4..=10).contains(&q.y)).count();
        // (a kick-off event such as Dodgy Snack can remove a player after the set-up)
        assert!(centre_los >= 3 || on.len() < 11, "seed {seed}: {centre_los} on the line");
        assert!(on.iter().filter(|q| q.y <= 3).count() <= 2, "seed {seed}: wide zone");
        assert!(on.iter().filter(|q| q.y >= 11).count() <= 2, "seed {seed}: wide zone");
        assert!(on.iter().all(|q| if kicker == 0 { q.x <= 12 } else { q.x >= 13 }), "seed {seed}: own half");
    }
}

#[test]
fn stalling_carrier_with_a_free_path_is_detected() {
    // find a position where the active team holds the ball, then clear the pitch around a path
    let tm = teams();
    for gs0 in positions(400) {
        if let Ball::Held(c) = gs0.ball {
            if gs0.players[c].team != gs0.active || !gs0.players[c].standing() {
                continue;
            }
            let mut gs = gs0.clone();
            let team = gs.players[c].team;
            // remove every opponent: the carrier can then walk in if the end zone is within MA
            let opp: Vec<usize> = gs.players.iter().filter(|p| p.team != team && p.pos.is_some()).map(|p| p.id).collect();
            for o in opp {
                gs.players[o].pos = None;
                gs.players[o].status = Status::Reserve;
            }
            gs.grid.iter_mut().for_each(|g| *g = -1);
            for p in gs.players.clone() {
                if let Some(q) = p.pos {
                    gs.grid[q.idx()] = p.id as i16;
                }
            }
            let x = GameState::target_x(team);
            let dist = (gs.players[c].pos.unwrap().x - x).abs();
            if dist <= gs.players[c].ma && dist > 0 {
                assert!(gs.can_score_free(c), "carrier {dist} from the end zone with MA {}", gs.players[c].ma);
                return;
            }
        }
    }
    let _ = tm;
}

#[test]
fn stock_beats_random() {
    let tm = teams();
    let mut rng = SmallRng::seed_from_u64(9);
    let (mut w, mut l) = (0, 0);
    for seed in 0..10 {
        let mut gs = GameState::new(&tm[0], &tm[1], 100 + seed, false);
        while !gs.game_over {
            let bot = if gs.active == 0 { Bot::Stock } else { Bot::Random };
            let a = decide(&bot, &gs, &mut rng);
            gs.apply(&a);
        }
        if gs.teams[0].score > gs.teams[1].score {
            w += 1;
        } else if gs.teams[0].score < gs.teams[1].score {
            l += 1;
        }
    }
    assert!(w >= 8 && l == 0, "stock vs random {w}-{l}");
}

#[test]
fn passes_can_be_intercepted() {
    let mut seen = 0;
    for gs in positions(1500) {
        for c in legal_actions(&gs) {
            if let Action::Pass { pid, .. } = c.action {
                let team = gs.players[pid].team;
                for (s, p) in gs.outcomes(&c.action, 0.0001, 4096) {
                    if let Ball::Held(h) = s.ball {
                        if s.players[h].team != team && p > 0.0 {
                            seen += 1;
                        }
                    }
                }
            }
        }
        if seen > 0 {
            break;
        }
    }
    assert!(seen > 0, "no interception among the outcomes of any pass");
}

/// Every roster in data/bb2025/teams loads, and a random pairing plays to the end.
fn all_teams() -> Vec<TeamDef> {
    set_rules(Rules::bb2025());
    let races = load_races(Path::new("data/bb2025")).unwrap();
    let rules = load_rules_file(Path::new("data/bb2025/rules.toml"));
    let mut v: Vec<_> = std::fs::read_dir("data/bb2025/teams").unwrap().map(|e| e.unwrap().path()).collect();
    v.sort();
    v.iter().map(|p| {
        let (d, rep) = load_team(p, &races, &rules);
        assert!(rep.errors.is_empty(), "{}: {:?}", p.display(), rep.errors);
        d.unwrap()
    }).collect()
}

#[test]
fn all_31_teams_load_and_play() {
    let pool = all_teams();
    assert_eq!(pool.len(), 31);
    let mut rng = SmallRng::seed_from_u64(3);
    for (k, i) in [(0usize, 30usize), (5, 17), (11, 25)].iter().enumerate() {
        let mut gs = GameState::new(&pool[i.0], &pool[i.1], k as u64, false);
        let mut n = 0;
        while !gs.game_over {
            let a = decide(&Bot::Stock, &gs, &mut rng);
            gs.apply(&a);
            n += 1;
            assert!(n < 20000, "game does not end");
        }
    }
}

#[test]
fn input_is_skills_not_teams() {
    use blood_bowl_rl::planes::{nin, planes};
    let pool = all_teams();
    assert_eq!(nin(), 274 * 390 + 56);
    // every skill of every roster has a plane; bits stay inside the input
    for t in &pool {
        for p in &t.players {
            assert_eq!(p.skills >> skill::NAMES.len(), 0);
        }
    }
    let gs = GameState::new(&pool[3], &pool[20], 9, false);
    assert!(planes(&gs, 0).iter().all(|&b| (b as usize) < nin()));
    assert!(planes(&gs, 1).iter().all(|&b| (b as usize) < nin()));
}

#[test]
fn table_keys_tell_teams_apart() {
    let pool = all_teams();
    // same positions (both default set-ups unplaced), different teams: different keys
    let a = GameState::new(&pool[1], &pool[2], 1, false).key();
    let b = GameState::new(&pool[1], &pool[4], 1, false).key();
    assert_ne!(a, b);
    // the mirror image keeps the tail (weather, team tags) intact
    let gs = GameState::new(&pool[1], &pool[2], 1, false);
    let k = gs.key();
    let m = mirror_key(&k);
    assert_eq!(k[k.len() - 8..], m[m.len() - 8..]);
    assert_eq!(mirror_key(&m), k);
}

/// Every team, random pairings, stock and random bots: games end, nothing panics, and the exact
/// outcome enumeration of random actions sums to 1 (with the special actions in play).
#[test]
fn all_teams_smoke_and_exact_outcomes() {
    use blood_bowl_rl::actions::legal_actions;
    use rand::Rng;
    let pool = all_teams();
    let mut rng = SmallRng::seed_from_u64(11);
    let mut kinds = std::collections::BTreeMap::new();
    for g in 0..40u64 {
        let (a, b) = (rng.gen_range(0..pool.len()), rng.gen_range(0..pool.len()));
        let mut gs = GameState::new(&pool[a], &pool[b], g, false);
        let bots = [Bot::Stock, if g % 2 == 0 { Bot::Random } else { Bot::Stock }];
        let mut n = 0;
        while !gs.game_over {
            let act = if rng.gen_range(0..4) == 0 {
                let c = legal_actions(&gs);
                c[rng.gen_range(0..c.len())].action.clone()
            } else {
                decide(&bots[gs.active], &gs, &mut rng)
            };
            let k = format!("{act:?}").split([' ', '{']).next().unwrap().to_string();
            *kinds.entry(k).or_insert(0) += 1;
            if n % 7 == 0 {
                let outs = gs.outcomes(&act, 0.001, 4000);
                let tot: f64 = outs.iter().map(|o| o.1).sum();
                assert!((tot - 1.0).abs() < 1e-6, "{act:?}: {tot}");
            }
            gs.apply(&act);
            n += 1;
            assert!(n < 6000, "game does not end");
            // conditions and the grid agree
            for p in &gs.players {
                if let Some(q) = p.pos {
                    assert_eq!(gs.at(q), Some(p.id), "grid mismatch for {}", p.name);
                }
            }
        }
    }
    eprintln!("{kinds:?}");
    for k in ["Foul", "Special", "Throw", "Chain"] {
        assert!(kinds.get(k).copied().unwrap_or(0) > 0, "no {k} actions were played");
    }
}

#[test]
fn deep_sets_players_from_the_state_match_the_decoded_bits() {
    teams();
    let races = load_races(Path::new("data/bb2025")).unwrap();
    let rules = load_rules_file(Path::new("data/bb2025/rules.toml"));
    let t = |p: &str| load_team(Path::new(p), &races, &rules).0.unwrap();
    let names: Vec<String> = std::fs::read_dir("data/bb2025/teams").unwrap().filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().to_string()).filter(|p| p.ends_with(".toml")).collect();
    let mut rng = SmallRng::seed_from_u64(3);
    let mut n = 0;
    for (k, pair) in names.chunks(2).enumerate() {
        let tm = [t(&pair[0]), t(pair.get(1).unwrap_or(&names[0]))];
        let mut gs = GameState::new(&tm[0], &tm[1], k as u64, false);
        let mut i = 0;
        while !gs.game_over && i < 120 {
            if i % 7 == 0 {
                n += blood_bowl_rl::dsets::check_state_keys(&gs, 4).unwrap_or_else(|e| panic!("{}: {e}", pair[0]));
            }
            i += 1;
            let bot = if gs.active == 0 { Bot::Stock } else { Bot::Random };
            let a = decide(&bot, &gs, &mut rng);
            gs.apply(&a);
        }
    }
    assert!(n > 500);
}

/// Every dice outcome of every legal action, along stock-vs-random games of every team: the
/// engine must not panic (self-play expands exactly these).
#[test]
fn every_outcome_of_every_action_runs_for_every_team() {
    teams();
    let races = load_races(Path::new("data/bb2025")).unwrap();
    let rules = load_rules_file(Path::new("data/bb2025/rules.toml"));
    let t = |p: &str| load_team(Path::new(p), &races, &rules).0.unwrap();
    let mut names: Vec<String> = std::fs::read_dir("data/bb2025/teams").unwrap().filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().to_string()).filter(|p| p.ends_with(".toml")).collect();
    names.sort();
    let games: usize = std::env::var("BB_FUZZ_GAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let mut rng = SmallRng::seed_from_u64(11);
    for k in 0..games {
        let (a, b) = (&names[k % names.len()], &names[(k * 7 + 3 + k / names.len()) % names.len()]);
        let tm = [t(a), t(b)];
        let mut gs = GameState::new(&tm[0], &tm[1], 100 + k as u64, false);
        let mut i = 0;
        while !gs.game_over {
            if i % 3 == 0 {
                for c in blood_bowl_rl::actions::legal_actions(&gs) {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gs.outcomes(&c.action, 0.01, 512)));
                    assert!(r.is_ok(), "{a} vs {b}, game {k}, decision {i}: {:?} panics", c.action);
                    for (s, _) in r.unwrap() {
                        // a held ball is held by a player on the pitch; listing the next actions must work
                        if let blood_bowl_rl::game::Ball::Held(h) = s.ball {
                            assert!(s.players[h].pos.is_some(), "{a} vs {b}, game {k}, decision {i}: after {:?} the ball is held by player {h} ({}), who is off the pitch", c.action, s.players[h].position);
                        }
                        if !s.game_over && i % 27 == 0 {
                            let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| blood_bowl_rl::actions::legal_actions(&s).len()));
                            assert!(r2.is_ok(), "{a} vs {b}, game {k}, decision {i}: no actions can be listed after {:?}", c.action);
                        }
                    }
                }
            }
            i += 1;
            let bot = if (gs.active + k) % 2 == 0 { Bot::Stock } else { Bot::Random };
            let act = decide(&bot, &gs, &mut rng);
            gs.apply(&act);
        }
    }
}
