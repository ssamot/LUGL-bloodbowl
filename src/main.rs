use blood_bowl_rl::*;

use agents::{play_game, Bot};
use learn::{AgentCfg, Init};
use roster::{load_races, load_rules_file, load_team, TeamDef};
use std::collections::HashMap;
use std::path::Path;

const USAGE: &str = "\
blood_bowl_rl: Blood Bowl with a self-taught agent
(tabular double value learning + exact-dice expectimax + a Deep Sets value network)

TRAINING
  train-auto [--ruleset bb2016|bb2025] [--out DIR] [--threads N] [--python P]
             self-play with a continuous JAX learner (gpu/learner.py, GPU if JAX has one)
             network: [--arch dspairs|dsets] (default dspairs: Deep Sets + pair terms) [--width 64]
             [--pair-radius 2] (99 = every pair) [--pair-width 32] [--lr 1e-3] [--wd 0.01] [--learn-batch 4096]
             [--learn-buffer 2000000] [--publish-secs 20] [--init-model F.net]
             self-play: [--explore X | --explore-list 0.2,0.1,0.05,0.001,0] [--cont-table 2000]
             [--cont-old-ratio 0.5] [--keep-max 32] [--chunk N] [--games N] [--max-minutes M] [--seed S]
             [--target-depth 1|2] [--target-width 4] [--target-minp 0.05]  targets one decision deeper
             evaluation: [--eval-every 500] [--eval-games 40] vs stock and random;
             [--ckpt-every-min 60] [--ckpt-games 40] [--ckpt-threads 4] [--ckpt-recent 6]
             [--ckpt-older 4]: hourly checkpoints <out>/checkpoints/ck_NNN.net, Elo in the background
             BB2016: every new checkpoint plays [--bbbot-games 100] games against [--bbbot-opps
             scripted,drefsante] (Drefsante when ext/drefsante has it) inside botbowl, in [--bbbot-procs 4] background processes (bridge/watch.py), and one
             game is recorded as a GIF -> <out>/bbbot/
             BB2025: self-play uses every team in data/bb2025/teams (--team-pool DIR|none); every
             [--team-elo-every-h 12] hours a team round robin ([--team-games 10] per pair) and the
             all-teams strength against stock and the previous round's network runs in a
             background process on [--team-threads N/8] threads -> <out>/teams/
             background jobs run at low priority (nice); self-play never waits for them
  team-elo   --ruleset bb2025 --model F.net [--games 10] [--out DIR] [--label L] [--team-pool DIR]
             every team against every other, the network playing both sides -> DIR/teams/L/
             and its all-teams strength: against the stock bot and [--versus OLDER.net], over every
             pair of teams with the bots swapping teams ([--versus-games 2] per pair) -> versus.csv

PLAYING
  play       [--home-bot B] [--away-bot B] [--games N] [--seed S]
  watch      [--home-bot B] [--away-bot B] [--seed S]       one game, as text
  diag       --bot B [--opp stock] [--games 100] [--team-pool DIR]   how a bot plays: actions chosen,
             turns ended early, turnovers, touchdowns (all team pairings with --team-pool)
  film       [--home-bot B] [--away-bot B] [--seed S] [--out F.json]   one game as frames;
             python3 bridge/gif.py --film F.json --out F.gif draws it
  tournament --bots B1,B2,... [--games N] [--seed S]         Elo leaderboard
  serve      --ruleset bb2016 [--bot B]  botbowl bridge: one JSON position per line in, one activation out

MINI GAMES (--mini; solved exactly, for research)
  solve      [--pruned] [--save FILE] [--reserve-m N] [--limit-m X] [--check model.net [--games N]]
  symcheck   [--positions N]          is the game mirror-symmetric (y -> h-1-y)? then use --sym
  count      [--pruned] [--cap-m X] [--samples N]   state space per team-turn (exact, then sampled)
  induce     [--solution FILE] [--pruned] [--states N] [--max-feats N] [--beam N] [--games N]
             table features that match the exact solution;
             [--rl [--learners table,table+mlp,table+mlp-cont,mlp,mlp-dist,mlp-boot]]: learners
             scored against the solution; [--planes]: value fits on the input bits.
             BB_SCORE_RUN=<train-auto out dir> scores a run's checkpoints against the solution

TOOLS
  validate   <team.toml>...
  bench-selfplay [--games 10] [--model F.net]   single-thread self-play speed and a checksum
  rel-bench  [--decisions N]          Deep Sets evaluator speed (DS_WIDTHS, DS_RADII)
  ds-check   [--out DIR] [--model DIR/model.net]   Rust vs JAX agreement (scripts/ds_check.py)
  planes-figure [--seed S] [--moves N] [--out F]   one position's input bits as JSON (scripts/bitplanes.py)

COMMON OPTIONS
  --mini                 mini game (1 half, first touchdown wins, no injuries, no kick-off)
  --w N --h N --turns N  mini pitch size and turns per team (default 7x4, 2 turns)
  --home F --away F      rosters (defaults: data/<ruleset>/teams/human.toml both, or data/mini/teams/*)
  --sym                  positions and their mirror images share one key
  --threads N            worker threads (default: all cores)
  --eps X                drop dice outcomes below this probability (default 0.01, mini 0.001)
  --all-actions          search every legal action in the full game (always on in mini)

BOTS: random | stock | agent:path/to/model.net
RULESETS: --ruleset bb2016 (default; botbowl) | bb2025 (real Blood Bowl, 31 teams); data in data/<ruleset>/
";

fn parse_flags(args: &[String]) -> (Vec<String>, HashMap<String, String>) {
    let mut pos = vec![];
    let mut flags = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            let next = args.get(i + 1);
            if next.map_or(true, |n| n.starts_with("--")) {
                flags.insert(k.to_string(), "true".into());
                i += 1;
            } else {
                flags.insert(k.to_string(), next.unwrap().clone());
                i += 2;
            }
        } else {
            pos.push(args[i].clone());
            i += 1;
        }
    }
    (pos, flags)
}

fn get<T: std::str::FromStr>(f: &HashMap<String, String>, k: &str, d: T) -> T {
    f.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}

/// Each edition has its own data: races, teams, formations and league rules.
fn data_dir(mini: bool) -> &'static Path {
    Path::new(if mini {
        "data/mini"
    } else if game::rules().bb2025 {
        "data/bb2025"
    } else {
        "data/bb2016"
    })
}

/// Every roster in `dir` (`*.toml`, sorted by file name).
fn load_pool(dir: &str, mini: bool) -> Vec<TeamDef> {
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap_or_else(|e| die(&format!("{dir}: {e}"))).filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect();
    paths.sort();
    paths.iter().map(|p| load_or_die(&p.to_string_lossy(), mini)).collect()
}

fn load_or_die(path: &str, mini: bool) -> TeamDef {
    let data = data_dir(mini);
    let races = load_races(data).unwrap_or_else(|e| die(&e));
    let rules = load_rules_file(&data.join("rules.toml"));
    let (def, rep) = load_team(Path::new(path), &races, &rules);
    // Skills without an effect yet are listed by `validate`; only other warnings are shown here.
    for w in rep.warnings.iter().filter(|w| !w.contains("not simulated yet")) {
        eprintln!("warning [{path}]: {w}");
    }
    if !rep.errors.is_empty() {
        for e in &rep.errors {
            eprintln!("error [{path}]: {e}");
        }
        die("team is not valid (run `validate` for details)");
    }
    def.unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "help" || args[0] == "--help" {
        print!("{USAGE}");
        return;
    }
    let cmd = args[0].as_str();
    let (pos, f) = parse_flags(&args[1..]);
    let mini = f.contains_key("mini");
    if mini {
        game::set_rules(game::Rules::mini(get(&f, "w", 7), get(&f, "h", 4), get(&f, "turns", 2)));
    } else {
        match f.get("ruleset").map(|r| r.as_str()).unwrap_or("bb2016") {
            "bb2016" => game::set_rules(game::Rules::bb2016()),
            "bb2025" => game::set_rules(game::Rules::bb2025()),
            r => die(&format!("unknown --ruleset '{r}' (bb2016 or bb2025; --mini for the research games)")),
        }
    }
    if f.contains_key("key-v1") {
        game::KEY_V1.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if f.contains_key("sym") {
        game::SYM.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(t) = f.get("threads").and_then(|t| t.parse::<usize>().ok()) {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global().ok();
    }
    let (dh, da) = if mini {
        ("data/mini/teams/home.toml", "data/mini/teams/away.toml")
    } else if game::rules().bb2025 {
        ("data/bb2025/teams/human.toml", "data/bb2025/teams/human.toml")
    } else {
        ("data/bb2016/teams/human.toml", "data/bb2016/teams/human.toml")
    };
    let home_p = f.get("home").cloned().unwrap_or(dh.into());
    let away_p = f.get("away").cloned().unwrap_or(da.into());
    let acfg = AgentCfg {
        eps: get(&f, "eps", if mini { 0.001 } else { 0.01 }),
        all_actions: f.contains_key("all-actions"),
        init: match f.get("init").map(|s| s.as_str()) {
            Some("phi") => Init::Phi,
            Some("zero") => Init::Zero,
            _ => if mini { Init::Zero } else { Init::Phi },
        },
    };
    let bot = |k: &str, d: &str| Bot::parse(f.get(k).map(|s| s.as_str()).unwrap_or(d), &acfg).unwrap_or_else(|e| die(&e));
    match cmd {
        "validate" => validate(&pos, mini),
        "solve" => {
            if !mini {
                die("solve needs --mini (the full game is far too large to solve exactly)");
            }
            let teams = [load_or_die(&home_p, mini), load_or_die(&away_p, mini)];
            let t0 = std::time::Instant::now();
            let mut s = solver::Solver::new(acfg.eps);
            s.pruned = f.contains_key("pruned");
            s.reserve(get(&f, "reserve-m", 0usize) * 1_000_000);
            if let Some(l) = f.get("limit-m").and_then(|v| v.parse::<f64>().ok()) {
                s.limit = (l * 1e6) as usize;
            }
            let sp = ui::counter("solve", "positions");
            s.progress = Some(sp.clone());
            let mut seen = vec![];
            for seed in 0..64u64 {
                let gs = game::GameState::new(&teams[0], &teams[1], seed, false);
                if seen.contains(&gs.active) {
                    continue;
                }
                seen.push(gs.active);
                let v = s.value(&gs);
                println!("exact value, {} to move first: {:+.4} touchdowns (for the side to move)", teams[gs.active].name, v);
                if seen.len() == 2 {
                    break;
                }
            }
            sp.finish_and_clear();
            println!("positions by team-turn: {:?}", s.per_turn);
            println!("{}{}", s.rate.line(s.memo.len(), "positions"), if s.memo.len() >= s.limit { " (stopped at --limit-m; values are partial)" } else { " solved" });
            let _ = t0;
            if let Some(path) = f.get("save") {
                if let Some(dir) = Path::new(path).parent() {
                    std::fs::create_dir_all(dir).ok();
                }
                s.save(path, &solver::config_tag(&teams)).unwrap_or_else(|e| die(&format!("{path}: {e}")));
                println!("solution saved to {path}");
            }
            if let Some(path) = f.get("check") {
                let agent = learn::Agent::load(path, acfg).unwrap_or_else(|e| die(&e));
                let mut stats = (0.0f32, 0usize, 0usize);
                let ng = get(&f, "games", 20usize);
                let pb = ui::bar(ng as u64, "check", "games");
                for g in 0..ng {
                    pb.inc(1);
                    let mut gs = game::GameState::new(&teams[g % 2], &teams[1 - g % 2], 1000 + g as u64, false);
                    while !gs.game_over {
                        let (cands, q) = s.q_all(&gs);
                        let a = agent.choose(&gs);
                        let i = cands.iter().position(|c| c.action == a).unwrap_or(0);
                        let best = q.iter().cloned().fold(f32::MIN, f32::max);
                        stats.0 += best - q[i];
                        stats.1 += (best - q[i] < 1e-4) as usize;
                        stats.2 += 1;
                        gs.apply(&a);
                    }
                }
                ui::finish(&pb, "check", "games");
                let n = stats.2.max(1) as f32;
                println!("{path}: mean regret {:.4} TD per decision, optimal choice {:.1}% of {} decisions", stats.0 / n, 100.0 * stats.1 as f32 / n, stats.2);
            }
        }
        "symcheck" => {
            let teams = [load_or_die(&home_p, mini), load_or_die(&away_p, mini)];
            sym::run(&teams, acfg.eps, get(&f, "positions", 2000), get(&f, "seed", 3));
        }
        "count" => {
            if !mini {
                die("count needs --mini");
            }
            let teams = [load_or_die(&home_p, mini), load_or_die(&away_p, mini)];
            count::run(&teams, f.contains_key("pruned"), acfg.eps, (get(&f, "cap-m", 20.0f64) * 1e6) as usize, get(&f, "samples", 300usize));
        }
        "induce" => {
            if !mini {
                die("induce needs --mini");
            }
            let teams = [load_or_die(&home_p, mini), load_or_die(&away_p, mini)];
            let pruned = f.contains_key("pruned");
            let solver = match f.get("solution") {
                Some(p) => solver::Solver::load(p, acfg.eps, pruned, &solver::config_tag(&teams)).unwrap_or_else(|e| die(&e)),
                None => {
                    let mut s = solver::Solver::new(acfg.eps);
                    s.pruned = pruned;
                    s
                }
            };
            let cfg = induce::InduceCfg {
                states: get(&f, "states", 3000),
                max_feats: get(&f, "max-feats", 10),
                beam: get(&f, "beam", 4),
                target: get(&f, "target", 0.0002),
                games: get(&f, "games", 4000),
                every: get(&f, "every", 500),
                explore: get(&f, "explore", 0.1),
                seed: get(&f, "seed", 5),
                out: f.get("out").cloned().unwrap_or("outputs/induce".into()),
                rl: if f.contains_key("rl") {
                    Some(rl::RlCfg {
                        games: get(&f, "games", 4000),
                        every: get(&f, "every", 250),
                        explore: get(&f, "explore", 0.1),
                        h1: get(&f, "h1", 128),
                        gen_games: get(&f, "gen-games", 250),
                        distill_epochs: get(&f, "distill-epochs", 20),
                        forget: get(&f, "forget", 0.5),
                        heads: get(&f, "heads", 5),
                        replay: get(&f, "replay", 50000),
                        batch: get(&f, "batch", 64),
                        sync: get(&f, "sync", 25),
                        lr: get(&f, "lr", 1e-3),
                        wd: get(&f, "wd", 0.01),
                        seed: get(&f, "seed", 5),
                        keep_max: get(&f, "keep-max", 16),
                        explore_list: f.get("explore-list").map(|l| l.split(',').filter_map(|x| x.trim().parse::<f32>().ok()).collect()).unwrap_or_default(),
                        cont_steps: get(&f, "cont-steps", 4),
                        cont_batch: get(&f, "cont-batch", 256),
                        cont_publish: get(&f, "cont-publish", 50),
                        cont_table: get(&f, "cont-table", 500),
                        cont_reset: get(&f, "cont-reset", 2000),
                        cont_reset_layer: f.get("cont-reset-layer").cloned().unwrap_or("head".into()),
                        learners: f.get("learners").cloned().unwrap_or("table,table+mlp,mlp,mlp-dist,mlp-boot".into()).split(',').map(|s| s.trim().to_string()).collect(),
                        out: f.get("out").cloned().unwrap_or("outputs/rl".into()),
                    })
                } else {
                    None
                },
            };
            induce::run(&cfg, &teams, solver);
        }
        "planes-figure" => {
            // a real position (stock vs stock, --moves actions in) and its input bits, as JSON
            let teams = [load_or_die(&home_p, mini), load_or_die(&away_p, mini)];
            let mut gs = game::GameState::new(&teams[0], &teams[1], get(&f, "seed", 3u64), false);
            let mut rng = <rand::rngs::SmallRng as rand::SeedableRng>::seed_from_u64(1);
            for _ in 0..get(&f, "moves", 40usize) {
                if gs.game_over {
                    break;
                }
                let a = agents::decide(&Bot::Stock, &gs, &mut rng);
                gs.apply(&a);
            }
            let me = gs.active;
            let bits = planes::planes(&gs, me);
            let (pn, gn) = planes::plane_names();
            let flip = me == 1;
            let players: Vec<_> = gs
                .players
                .iter()
                .filter(|p| p.pos.is_some())
                .map(|p| {
                    let q = p.pos.unwrap();
                    let x = if flip { game::w() - 1 - q.x } else { q.x };
                    serde_json::json!({"x": x, "y": q.y, "mine": p.team == me, "position": p.position, "status": format!("{:?}", p.status), "ball": gs.ball == game::Ball::Held(p.id)})
                })
                .collect();
            let ball = match gs.ball {
                game::Ball::Loose(q) => serde_json::json!({"x": if flip { game::w() - 1 - q.x } else { q.x }, "y": q.y}),
                _ => serde_json::Value::Null,
            };
            let out = f.get("out").cloned().unwrap_or("docs/bitplanes.json".into());
            let v = serde_json::json!({"nsq": game::NSQ, "w": 26, "h": 15, "planes": pn, "globals": gn, "bits": bits,
                "players": players, "ball_loose": ball, "ruleset": if game::rules().bb2025 { "BB2025" } else { "BB2016" },
                "score": [gs.teams[me].score, gs.teams[1 - me].score], "turn": gs.team_turn(), "half": gs.half});
            std::fs::write(&out, serde_json::to_string(&v).unwrap()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            println!("{} bits set of {} -> {out}", bits.len(), planes::nin());
        }
        "team-elo" => {
            let Some(model) = f.get("model") else { die("team-elo needs --model F.net") };
            let pool = load_pool(f.get("team-pool").map(|s| s.as_str()).unwrap_or("data/bb2025/teams"), mini);
            let games: usize = get(&f, "games", 10);
            let out = f.get("out").cloned().unwrap_or("outputs/team_elo".into());
            let label = f.get("label").cloned().unwrap_or("manual".into());
            let dir = format!("{out}/teams/{label}");
            let npairs = pool.len() * (pool.len() - 1) / 2;
            // all-teams strength: against the stock bot and (--versus F.net) an earlier network
            let vg: usize = get(&f, "versus-games", 2);
            let prev = f.get("versus").cloned();
            let n = npairs * (games + vg * (1 + prev.is_some() as usize));
            let pb = ui::bar(n as u64, "team-elo", "games");
            if vg > 0 {
                std::fs::remove_file(format!("{dir}/versus.csv")).ok();
                let seed: u64 = get(&f, "seed", 1);
                let mut line = vec![];
                let stock = agents::Bot::Stock;
                match teams::versus(&pool, model, &stock, "stock", acfg, vg, &dir, seed + 11, Some(&pb)) {
                    Ok((s, n)) => line.push(format!("vs stock {s:.3} ({n} games)")),
                    Err(e) => die(&e),
                }
                if let Some(pm) = &prev {
                    match learn::Agent::load(pm, acfg) {
                        Ok(a) => {
                            let ob = agents::Bot::Agent(std::sync::Arc::new(a));
                            match teams::versus(&pool, model, &ob, &format!("prev:{pm}"), acfg, vg, &dir, seed + 23, Some(&pb)) {
                                Ok((s, n)) => line.push(format!("vs the previous network {s:.3} ({n} games)")),
                                Err(e) => die(&e),
                            }
                        }
                        Err(e) => eprintln!("warning: --versus {pm}: {e}"),
                    }
                }
                println!("all teams: {}", line.join(", "));
            }
            match teams::tournament(&pool, model, acfg, games, &dir, get(&f, "seed", 1), Some(&pb)) {
                Ok(m) => {
                    pb.finish_and_clear();
                    println!("{m}");
                }
                Err(e) => die(&e),
            }
            teams::plot(&out);
            println!("charts: {out}/teams/elo_teams.pdf");
        }
        // speed of the Deep Sets evaluator in self-play order (random weights; DS_WIDTHS, DS_RADII)
        "rel-bench" => {
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            blood_bowl_rl::relbench::run(&[h, a], get(&f, "decisions", 200), get(&f, "seed", 1));
        }
        // Rust <-> JAX check of the Deep Sets model (scripts/ds_check.py)
        "ds-check" => {
            let dir = f.get("out").cloned().unwrap_or("outputs/ds_check".into());
            std::fs::create_dir_all(&dir).ok();
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            match f.get("model") {
                None => {
                    let pos = blood_bowl_rl::dsets::check_positions(&[h.clone(), a.clone()], get(&f, "n", 300), get(&f, "seed", 1));
                    let g = blood_bowl_rl::dsets::Geo::current();
                    let js = serde_json::json!({"geo": [g.w, g.h, g.side, g.o_tz, g.o_fl, g.np], "nmax": planes::max_on_pitch(&h) + planes::max_on_pitch(&a), "nin": planes::nin(), "bits": pos});
                    std::fs::write(format!("{dir}/bits.json"), js.to_string()).unwrap_or_else(|e| die(&e.to_string()));
                    println!("{} positions -> {dir}/bits.json", pos.len());
                }
                Some(m) => {
                    let net = net::Net::load(m).unwrap_or_else(|e| die(&e));
                    let bits: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/bits.json")).unwrap()).unwrap();
                    let pred: Vec<f64> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/pred.json")).unwrap()).unwrap();
                    let mut worst = 0.0f64;
                    for (i, b) in bits["bits"].as_array().unwrap().iter().enumerate() {
                        let fv: Vec<planes::Feat> = b.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as planes::Feat).collect();
                        let v = net.eval(&fv) as f64;
                        let v2 = net.eval(&fv) as f64; // second call: from the per-player cache
                        worst = worst.max((v - pred[i]).abs()).max((v2 - pred[i]).abs());
                    }
                    println!("{}: {} positions, largest |Rust - JAX| = {worst:.2e}", net.describe(), pred.len());
                    if worst > 1e-4 {
                        die("Rust and JAX disagree");
                    }
                }
            }
        }
        "bench-selfplay" => {
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            train_auto::bench(&[h, a], get(&f, "games", 10), get(&f, "seed", 1), f.get("model").map(|s| s.as_str()), train_auto::TargetCfg {
                depth: get(&f, "target-depth", 1usize).max(1),
                width: get(&f, "target-width", 4usize).max(1),
                min_p: get(&f, "target-minp", 0.05f64),
            });
        }
        "train-auto" => {
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            let threads = rayon::current_num_threads();
            let python = f.get("python").cloned().unwrap_or_else(learner::default_python);
            let out_dir = f.get("out").cloned().unwrap_or(format!("outputs/{}", if game::rules().bb2025 { "bb2025" } else { "bb2016" }));
            // BB2025 trains on all the teams (--team-pool DIR, or --team-pool none); BB2016 on the two given
            let pool: Vec<TeamDef> = match f.get("team-pool").map(|s| s.as_str()) {
                Some("none") => vec![],
                Some(d) => load_pool(d, mini),
                None if game::rules().bb2025 => load_pool("data/bb2025/teams", mini),
                None => vec![],
            };
            // the most players two teams can have on the pitch together (any pair from the pool)
            let nmax = if pool.is_empty() {
                planes::max_on_pitch(&h) + planes::max_on_pitch(&a)
            } else {
                2 * pool.iter().map(planes::max_on_pitch).max().unwrap_or(11)
            };
            let arch = f.get("arch").cloned().unwrap_or("dspairs".into());
            if arch != "dsets" && arch != "dspairs" {
                die("--arch: dsets or dspairs");
            }
            let cont = learner::LearnerCfg {
                python: python.clone(),
                script: "gpu/learner.py".into(),
                dir: format!("{out_dir}/learner"),
                batch: get(&f, "learn-batch", 4096),
                buffer: get(&f, "learn-buffer", 2_000_000),
                publish_secs: get(&f, "publish-secs", 20.0),
                arch,
                width: get(&f, "width", 64),
                nmax,
                pair_radius: get(&f, "pair-radius", blood_bowl_rl::dsets::PAIR_R),
                pair_width: get(&f, "pair-width", 32),
                lr: get(&f, "lr", 1e-3),
                wd: get(&f, "wd", 0.01),
                seed: get(&f, "seed", 1),
            };
            let cfg = train_auto::AutoCfg {
                cont,
                cont_table: get(&f, "cont-table", 2000),
                cont_old_ratio: get(&f, "cont-old-ratio", 0.5),
                mem_gb: get(&f, "mem-gb", 100.0),
                games: get(&f, "games", 200_000_000),
                chunk: get(&f, "chunk", (threads * 16).max(32)),
                keep_max: get(&f, "keep-max", 32),
                explore: get(&f, "explore", 0.1),
                explore_list: f.get("explore-list").map(|l| l.split(',').filter_map(|x| x.trim().parse::<f32>().ok()).collect()).unwrap_or_default(),
                eps: acfg.eps,
                eval_every: get(&f, "eval-every", 500),
                eval_games: get(&f, "eval-games", 40),
                out: out_dir.clone(),
                seed: get(&f, "seed", 1),
                init_model: f.get("init-model").cloned(),
                overwrite: f.contains_key("overwrite"),
                // BB2025 trains on all the teams (--team-pool DIR, or --team-pool none); BB2016 on the two given
                pool: pool.clone(),
                team_elo_every_h: get(&f, "team-elo-every-h", 12.0),
                team_games: get(&f, "team-games", 10),
                team_threads: get(&f, "team-threads", (threads / 8).max(2)),
                team_pool_dir: f.get("team-pool").cloned().unwrap_or("data/bb2025/teams".into()),
                bbbot_games: get(&f, "bbbot-games", 100),
                bbbot_procs: get(&f, "bbbot-procs", 4),
                bbbot_opps: f.get("bbbot-opps").cloned().unwrap_or_else(|| {
                    let d = std::path::Path::new("ext/drefsante");
                    let jar = std::fs::read_dir(d).map(|r| r.flatten().any(|e| e.path().extension().is_some_and(|x| x == "jar"))).unwrap_or(false);
                    if jar && d.join("drefsante_bot.py").exists() { "scripted,drefsante".into() } else { "scripted".into() }
                }),
                max_minutes: get(&f, "max-minutes", 0.0f64),
                archive_frac: get(&f, "archive-frac", 0.0f64),
                archive_every_s: get(&f, "archive-every-s", 30.0f64),
                archive_keep: get(&f, "archive-keep", 8usize),
                target: train_auto::TargetCfg {
                    depth: get(&f, "target-depth", 1usize).max(1),
                    width: get(&f, "target-width", 4usize).max(1),
                    min_p: get(&f, "target-minp", 0.05f64),
                },
                ckpt: blood_bowl_rl::ckpt::CkptCfg {
                    every: std::time::Duration::from_secs_f64(get(&f, "ckpt-every-min", 60.0f64) * 60.0),
                    games: get(&f, "ckpt-games", 40usize),
                    threads: get(&f, "ckpt-threads", 4usize),
                    recent: get(&f, "ckpt-recent", 6usize),
                    older: get(&f, "ckpt-older", 4usize),
                },
            };
            train_auto::run(&[h, a], &cfg);
        }
        "serve" => {
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            serve::run(&[h, a], &bot("bot", "stock"));
        }
        "play" => {
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            let (hb, ab) = (bot("home-bot", "stock"), bot("away-bot", "random"));
            let n = get(&f, "games", 20usize);
            let seed = get(&f, "seed", 1u64);
            let t = std::time::Instant::now();
            use rayon::prelude::*;
            let pb = ui::bar(n as u64, "play", "games");
            let res: Vec<_> = (0..n)
                .into_par_iter()
                .map(|g| {
                    let o = play_game(&h, &a, [&hb, &ab], seed + g as u64, false);
                    pb.inc(1);
                    o
                })
                .collect();
            ui::finish(&pb, "play", "games");
            let (mut w, mut d, mut l, mut tf, mut ta) = (0, 0, 0, 0, 0);
            for o in &res {
                tf += o.score[0];
                ta += o.score[1];
                match o.score[0].cmp(&o.score[1]) {
                    std::cmp::Ordering::Greater => w += 1,
                    std::cmp::Ordering::Equal => d += 1,
                    _ => l += 1,
                }
            }
            println!("{} ({}) vs {} ({}), {n} games: home W/D/L {w}/{d}/{l}, touchdowns {tf}-{ta}, {:.1} games/s", h.name, hb.name(), a.name, ab.name(), n as f64 / t.elapsed().as_secs_f64());
        }
        "diag" => {
            // how a bot plays: decisions, kinds of action, early turn ends, turnovers, touchdowns
            let bt = bot("bot", "stock");
            let op = bot("opp", "stock");
            let games: usize = get(&f, "games", 100);
            let pairs: Vec<(TeamDef, TeamDef)> = match f.get("team-pool").map(|s| s.as_str()) {
                Some(d) => {
                    let pool = load_pool(d, mini);
                    let n = pool.len();
                    (0..n * n).filter(|k| k / n != k % n).map(|k| (pool[(k * 7 + 3) % n].clone(), pool[(k * 13 + 5) % n].clone())).filter(|(a, b)| a.race != b.race).collect()
                }
                None => vec![(load_or_die(&home_p, mini), load_or_die(&away_p, mini))],
            };
            let t0 = std::time::Instant::now();
            let d = agents::diagnose(&pairs, [&bt, &op], games, get(&f, "seed", 1u64));
            let g = d.games.max(1) as f64;
            let dec = d.decisions.max(1) as f64;
            println!("{} vs {}: {} games ({}) in {:.0}s", bt.name(), op.name(), d.games, if pairs.len() > 1 { format!("{} team pairings", pairs.len()) } else { format!("{} vs {}", pairs[0].0.race, pairs[0].1.race) }, t0.elapsed().as_secs_f64());
            println!("  score {:.3}  (W/D/L {}/{}/{}), touchdowns {:.2} - {:.2} per game",
                (d.wins as f64 + 0.5 * d.draws as f64) / g, d.wins, d.draws, d.games - d.wins - d.draws, d.td_for as f64 / g, d.td_against as f64 / g);
            println!("  per game: {:.1} decisions, {:.1} team turns, {:.2} activations per turn, {:.1} turnovers",
                dec / g, d.team_turns as f64 / g, (d.decisions - d.kinds.get("EndTurn").copied().unwrap_or(0)) as f64 / d.team_turns.max(1) as f64, d.turnovers as f64 / g);
            println!("  turns ended while a standing player could still act: {:.0}% of turns", 100.0 * d.early_end as f64 / d.team_turns.max(1) as f64);
            let mut kinds: Vec<_> = d.kinds.iter().collect();
            kinds.sort_by(|a, b| b.1.cmp(a.1));
            for (k, side) in ["home", "away"].iter().enumerate() {
                let v = &d.vals[k];
                if v.len() > 10 {
                    let n = v.len() as f64;
                    let (mx, my) = (v.iter().map(|p| p.0 as f64).sum::<f64>() / n, v.iter().map(|p| p.1 as f64).sum::<f64>() / n);
                    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
                    for (x, y) in v {
                        let (a, b) = (*x as f64 - mx, *y as f64 - my);
                        sxy += a * b;
                        sxx += a * a;
                        syy += b * b;
                    }
                    let mse = v.iter().map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / n;
                    println!("  network value as {side}: mean {mx:+.3} (actual {my:+.3}), correlation with the rest of the game {:+.2}, error {mse:.3}, {} positions",
                        sxy / (sxx * syy).sqrt().max(1e-12), v.len());
                }
            }
            println!("  actions: {}", kinds.iter().map(|(k, v)| format!("{k} {:.0}%", 100.0 * **v as f64 / dec)).collect::<Vec<_>>().join(", "));
        }
        "film" => {
            // one game as frames for bridge/gif.py --film (GIF of a game in our engine, any ruleset)
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            let (hb, ab) = (bot("home-bot", "stock"), bot("away-bot", "stock"));
            let (js, sc) = agents::film_game(&h, &a, [&hb, &ab], get(&f, "seed", 7u64));
            let out = f.get("out").cloned().unwrap_or("outputs/film.json".into());
            std::fs::write(&out, js.to_string()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
            println!("{} {} - {} {} -> {out}", h.race, sc[0], sc[1], a.race);
        }
        "watch" => {
            let (h, a) = (load_or_die(&home_p, mini), load_or_die(&away_p, mini));
            let (hb, ab) = (bot("home-bot", "stock"), bot("away-bot", "stock"));
            let o = play_game(&h, &a, [&hb, &ab], get(&f, "seed", 7u64), true);
            for line in &o.log {
                println!("{line}");
            }
            println!("Final: {} {} - {} {}", h.name, o.score[0], o.score[1], a.name);
        }
        "tournament" => {
            let teams = [load_or_die(&home_p, mini), load_or_die(&away_p, mini)];
            let names: Vec<String> = f.get("bots").cloned().unwrap_or("random,stock".into()).split(',').map(|s| s.to_string()).collect();
            let bots: Vec<Bot> = names.iter().map(|n| Bot::parse(n, &acfg).unwrap_or_else(|e| die(&e))).collect();
            let games = get(&f, "games", 40usize);
            let pairs = bots.len() * (bots.len().saturating_sub(1)) / 2;
            let pb = ui::bar((pairs * games) as u64, "tournament", "games");
            let mut e = elo::Elo::new(16.0);
            for n in &names {
                e.add(n, 1000.0, n == "random");
            }
            for i in 0..bots.len() {
                for j in i + 1..bots.len() {
                    let r = learn::match_up(&bots[i], &bots[j], &teams, games, get(&f, "seed", 1000u64) + (i * 31 + j) as u64, Some(&pb));
                    let s: f64 = r.iter().map(|x| x.0).sum();
                    pb.println(format!("{:<28} vs {:<28} score {:.1}/{games}", names[i], names[j], s));
                    for x in &r {
                        e.update(&names[i], &names[j], x.0);
                    }
                }
            }
            ui::finish(&pb, "tournament", "games");
            println!("\nElo leaderboard:");
            for (i, (n, r, g)) in e.leaderboard().iter().enumerate() {
                println!("  {:>2}. {:<28} {:>6.0} ({g} games)", i + 1, n, r);
            }
        }
        _ => print!("{USAGE}"),
    }
}

fn validate(files: &[String], mini: bool) {
    if files.is_empty() {
        die("usage: validate <team.toml>...");
    }
    let data = data_dir(mini);
    let races = load_races(data).unwrap_or_else(|e| die(&e));
    let rules = load_rules_file(&data.join("rules.toml"));
    let mut ok_all = true;
    for file in files {
        let (def, rep) = load_team(Path::new(file), &races, &rules);
        let ok = rep.errors.is_empty();
        ok_all &= ok;
        println!("{} {}", if ok { "VALID  " } else { "INVALID" }, file);
        if let Some(d) = &def {
            println!("  {} ({}) - {} players, {} rerolls, team value {}k", d.name, d.race, d.players.len(), d.rerolls, d.value / 1000);
        }
        for e in &rep.errors {
            println!("  error: {e}");
        }
        for w in &rep.warnings {
            println!("  warning: {w}");
        }
    }
    if !ok_all {
        std::process::exit(1);
    }
}
