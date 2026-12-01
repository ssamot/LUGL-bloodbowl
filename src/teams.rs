//! BB2025 team ranking: every team against every other with one network playing both sides.
//!
//! Self-play mixes all the teams (`train-auto --team-pool`), and the network sees players only
//! through their stats and skills, so one network plays all of them. A tournament plays each
//! unordered pair of teams `games` times (home and away alternate) on all cores and writes one
//! row per game to `<dir>/matches.csv`. `scripts/plot_elo.py` fits Elo ratings to them and draws
//! `elo_teams.pdf` (the ranking, and how it moves between tournaments). Rust saves the data,
//! Python draws, so the charts can change without re-running anything.

use crate::agents::{play_game, Bot};
use crate::learn::{Agent, AgentCfg};
use crate::roster::TeamDef;
use rayon::prelude::*;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

/// Play the round robin with the network at `model`; returns a one-line summary.
pub fn tournament(pool: &[TeamDef], model: &str, acfg: AgentCfg, games: usize, dir: &str, seed: u64, pb: Option<&indicatif::ProgressBar>) -> Result<String, String> {
    let agent = Agent::load(model, acfg).map_err(|e| format!("{model}: {e}"))?;
    let bot = Bot::Agent(Arc::new(agent));
    std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
    let n = pool.len();
    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
    let jobs: Vec<(usize, usize, usize)> = pairs.iter().flat_map(|&(i, j)| (0..games).map(move |g| (i, j, g))).collect();
    let t = Instant::now();
    let rows: Vec<(usize, usize, i32, i32, u64)> = jobs
        .par_iter()
        .map(|&(i, j, g)| {
            let (h, a) = if g % 2 == 0 { (i, j) } else { (j, i) };
            let s = seed.wrapping_add(((i * 131 + j) * 1009 + g) as u64 * 7919);
            let o = play_game(&pool[h], &pool[a], [&bot, &bot], s, false);
            if let Some(p) = pb {
                p.inc(1);
            }
            (h, a, o.score[0], o.score[1], s)
        })
        .collect();
    let path = format!("{dir}/matches.csv");
    let mut f = std::fs::File::create(&path).map_err(|e| format!("{path}: {e}"))?;
    writeln!(f, "home,away,home_td,away_td,seed").ok();
    for (h, a, x, y, s) in &rows {
        writeln!(f, "{},{},{x},{y},{s}", pool[*h].race, pool[*a].race).ok();
    }
    std::fs::write(format!("{dir}/model.txt"), format!("{model}\n")).ok();
    // a quick score table for the log line (the Elo fit and the chart are in scripts/plot_elo.py)
    let mut pts = vec![(0.0f64, 0usize); n];
    for (h, a, x, y, _) in &rows {
        let r = if x > y { 1.0 } else if x == y { 0.5 } else { 0.0 };
        pts[*h].0 += r;
        pts[*h].1 += 1;
        pts[*a].0 += 1.0 - r;
        pts[*a].1 += 1;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| (pts[*b].0 / pts[*b].1.max(1) as f64).partial_cmp(&(pts[*a].0 / pts[*a].1.max(1) as f64)).unwrap());
    let top: Vec<String> = order.iter().take(5).map(|&i| format!("{} {:.2}", pool[i].race, pts[i].0 / pts[i].1.max(1) as f64)).collect();
    let tds: i64 = rows.iter().map(|r| (r.2 + r.3) as i64).sum();
    // two games to watch: the top two teams against each other, and the biggest upset (the
    // decisive game whose loser scored best overall relative to its winner); replayed with
    // the same seed (games are deterministic) and drawn as GIFs by bridge/gif.py
    let rate = |i: usize| pts[i].0 / pts[i].1.max(1) as f64;
    let mut picks: Vec<(&str, (usize, usize, i32, i32, u64))> = vec![];
    if n >= 2 {
        let (a, b) = (order[0], order[1]);
        if let Some(r) = rows.iter().find(|r| (r.0 == a && r.1 == b) || (r.0 == b && r.1 == a)) {
            picks.push(("top_match", *r));
        }
    }
    if let Some(r) = rows.iter().filter(|r| r.2 != r.3).max_by(|x, y| {
        let up = |r: &&(usize, usize, i32, i32, u64)| {
            let (w, l) = if r.2 > r.3 { (r.0, r.1) } else { (r.1, r.0) };
            rate(l) - rate(w)
        };
        up(x).partial_cmp(&up(y)).unwrap()
    }) {
        picks.push(("upset", *r));
    }
    let mut films = vec![];
    for (name, (h, a, x, y, sd)) in picks {
        let (js, sc) = crate::agents::film_game(&pool[h], &pool[a], [&bot, &bot], sd);
        let jp = format!("{dir}/{name}.json");
        std::fs::write(&jp, js.to_string()).ok();
        if sc != [x, y] {
            eprintln!("warning: {name} replayed as {}-{}, played as {x}-{y}", sc[0], sc[1]);
        }
        let gif = format!("{dir}/{name}.gif");
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bridge/gif.py");
        let ok = std::process::Command::new(crate::plot::python()).arg(&script).args(["--film", &jp, "--out", &gif, "--scale", "0.8"]).output().map(|o| o.status.success()).unwrap_or(false);
        films.push(format!("{name} {} {x}-{y} {}{}", pool[h].race, pool[a].race, if ok { "" } else { " (no GIF: needs Pillow)" }));
    }
    Ok(format!(
        "{} games ({} pairs x {games}) in {:.0}s, {:.2} TD/game; top: {}; games drawn: {} -> {path}",
        rows.len(),
        pairs.len(),
        t.elapsed().as_secs_f64(),
        tds as f64 / rows.len().max(1) as f64,
        top.join(", "),
        films.join(", ")
    ))
}

/// All-teams strength of `model` against another bot (the stock bot, or an earlier network): for
/// every pair of teams, `games` games in which the two bots swap teams and ends, so team strength
/// cancels. Appends a row to `<dir>/versus.csv` and returns (score, games).
pub fn versus(pool: &[TeamDef], model: &str, opp: &Bot, opp_name: &str, acfg: AgentCfg, games: usize, dir: &str, seed: u64, pb: Option<&indicatif::ProgressBar>) -> Result<(f64, usize), String> {
    let me = Bot::Agent(Arc::new(Agent::load(model, acfg).map_err(|e| format!("{model}: {e}"))?));
    std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
    let n = pool.len();
    let jobs: Vec<(usize, usize, usize)> = (0..n).flat_map(|i| (i + 1..n).flat_map(move |j| (0..games).map(move |g| (i, j, g)))).collect();
    // g cycles through: who has team i (me / opponent) x which team is at home
    let rows: Vec<(i32, i32)> = jobs
        .par_iter()
        .map(|&(i, j, g)| {
            let mine_i = g % 2 == 0;
            let i_home = (g / 2) % 2 == 0;
            let (h, a) = if i_home { (i, j) } else { (j, i) };
            let me_home = mine_i == i_home;
            let bots: [&Bot; 2] = if me_home { [&me, opp] } else { [opp, &me] };
            let s = seed.wrapping_add(((i * 131 + j) * 1009 + g) as u64 * 104_729);
            let o = play_game(&pool[h], &pool[a], bots, s, false);
            if let Some(p) = pb {
                p.inc(1);
            }
            if me_home { (o.score[0], o.score[1]) } else { (o.score[1], o.score[0]) }
        })
        .collect();
    let (mut w, mut d, mut l, mut tf, mut ta) = (0, 0, 0, 0i64, 0i64);
    for (x, y) in &rows {
        tf += *x as i64;
        ta += *y as i64;
        if x > y {
            w += 1
        } else if x == y {
            d += 1
        } else {
            l += 1
        }
    }
    let path = format!("{dir}/versus.csv");
    let new = !std::path::Path::new(&path).exists();
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).map_err(|e| format!("{path}: {e}"))?;
    if new {
        writeln!(f, "opp,games,wins,draws,losses,td_for,td_against").ok();
    }
    writeln!(f, "{opp_name},{},{w},{d},{l},{tf},{ta}", rows.len()).ok();
    Ok(((w as f64 + 0.5 * d as f64) / rows.len().max(1) as f64, rows.len()))
}

/// Redraw the run's Elo charts (checkpoints and teams) from its CSV files.
pub fn plot(run_dir: &str) {
    if let Err(e) = crate::plot::script("plot_elo.py", &[run_dir]) {
        eprintln!("warning: {e}");
    }
}
