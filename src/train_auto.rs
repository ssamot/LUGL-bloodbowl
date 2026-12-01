//! `train-auto`: training for the full game (any ruleset, e.g. `--ruleset bb2016`): self-play with
//! exact-dice expectimax over tables of double estimates, and a value network (Deep Sets, with or
//! without pair terms) trained continuously by the JAX learner (gpu/learner.py).
//! - games are played in parallel chunks; each game keeps its own table of *increments*
//!   (sums of precision-weighted targets), which add up exactly when merged after the chunk;
//! - every chunk streams the positions it updated (plus a sample of older tables) to the learner,
//!   and the learner's published networks are picked up as they come;
//! - progress is measured by games against the stock and random bots, and hourly checkpoints.
//!
//! Each table entry is a Gaussian estimate: prior = the network's value at creation (variance
//! τ²), data = backup targets t with variance var_t = Σ p² v over the outcome positions (v = 0 for
//! a finished game, the entry's posterior variance if in the table, τ² if valued by the network).
//! Samples are weighted 1/(var + d² + e²) (d² staleness of the network that bootstrapped an old
//! table, e² the learner's error).

use crate::actions::legal_actions;
use crate::agents::{play_game, Bot};
use crate::game::*;
use crate::learn::{Agent, AgentCfg, Init};
use crate::net::Net;
use crate::ui::paint;
use crate::planes::planes;
use crate::roster::TeamDef;
use crate::solver::hkey;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

pub struct AutoCfg {
    pub games: usize,
    pub chunk: usize,
    pub keep_max: usize,
    pub explore: f32,
    /// per-game exploration: game g uses explore_list[g % len] (empty: always `explore`)
    pub explore_list: Vec<f32>,
    pub eps: f64,
    pub eval_every: usize,
    pub eval_games: usize,
    pub out: String,
    pub seed: u64,
    pub init_model: Option<String>,
    pub overwrite: bool,
    pub ckpt: crate::ckpt::CkptCfg,
    /// memory budget for kept tables (GB, estimated)
    pub mem_gb: f64,
    /// the continuous learner; games per table, share of old-table samples sent
    pub cont: crate::learner::LearnerCfg,
    pub cont_table: usize,
    pub cont_old_ratio: f32,
    /// Self-play teams: each game draws a random pair (empty: the two given teams). Evaluation
    /// and checkpoints always use the two given teams.
    pub pool: Vec<TeamDef>,
    /// Every this many hours of training (paused time excluded), stop everything else and play
    /// the team round robin (`teams::tournament`); 0 = never.
    pub team_elo_every_h: f64,
    /// Games per pair of teams in that tournament.
    pub team_games: usize,
    /// BB2025 team round robins run in a background process with this many threads
    pub team_threads: usize,
    /// the team folder (`--team-pool`), passed on to the background round robin
    pub team_pool_dir: String,
    /// BB2016: games per checkpoint against botbowl's scripted bot (bridge/watch.py, in the
    /// background; 0 = off), in this many botbowl processes
    pub bbbot_games: usize,
    pub bbbot_procs: usize,
    /// opponents inside botbowl: scripted, drefsante (comma-separated)
    pub bbbot_opps: String,
    /// Search depth of self-play's choices and targets (`--target-depth`).
    pub target: TargetCfg,
    /// experiment: share of games in which one side is played by an archived earlier network
    pub archive_frac: f64,
    pub archive_every_s: f64,
    pub archive_keep: usize,
    /// stop cleanly after this many minutes of training (0: no limit; `--max-minutes`)
    pub max_minutes: f64,
}

#[derive(Clone)]
struct Cell {
    m: f32,
    sa: f64,
    wa: f64,
    na: u32,
    sb: f64,
    wb: f64,
    nb: u32,
    diff: f32,
    planes: Box<[crate::planes::Feat]>,
}

impl Cell {
    fn add(&mut self, o: &Cell) {
        self.sa += o.sa;
        self.wa += o.wa;
        self.na += o.na;
        self.sb += o.sb;
        self.wb += o.wb;
        self.nb += o.nb;
    }
}

type Tab = crate::solver::KeyMap<Cell>;

/// Combined view of an entry: shared table + this game's increments.
fn view(cur: &Tab, local: &Tab, k: &u128) -> Option<(f32, f64, f64, f64, f64)> {
    let a = cur.get(k);
    let b = local.get(k);
    if a.is_none() && b.is_none() {
        return None;
    }
    let m = a.or(b).unwrap().m;
    let (mut sa, mut wa, mut sb, mut wb) = (0.0, 0.0, 0.0, 0.0);
    for c in [a, b].into_iter().flatten() {
        sa += c.sa;
        wa += c.wa;
        sb += c.sb;
        wb += c.wb;
    }
    Some((m, sa, wa, sb, wb))
}

#[derive(Default)]
struct GenStats {
    res_sum: f64,
    res_sq: f64,
    res_n: usize,
    tau_acc: f64,
    tau_den: f64,
    probe: Vec<Box<[crate::planes::Feat]>>,
    var_t: Vec<f32>,
}

impl GenStats {
    fn merge(&mut self, o: GenStats, rng: &mut SmallRng) {
        self.res_sum += o.res_sum;
        self.res_sq += o.res_sq;
        self.res_n += o.res_n;
        self.tau_acc += o.tau_acc;
        self.tau_den += o.tau_den;
        for p in o.probe {
            if self.probe.len() < 2000 {
                self.probe.push(p);
            } else {
                let j = rng.gen_range(0..self.probe.len());
                self.probe[j] = p;
            }
        }
        self.var_t.extend(o.var_t.into_iter().take(50));
    }
}

fn say(pb: &indicatif::ProgressBar, line: String) {
    if crate::ui::is_tty() {
        pb.println(line);
    } else {
        println!("{line}");
    }
}

fn diff(gs: &GameState, p: usize) -> f32 {
    (gs.teams[p].score - gs.teams[1 - p].score) as f32
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0).unwrap_or(0)
}

/// Values of positions reached in a self-play game: the table's double estimates where it has
/// the position, otherwise the network (memoised: the net is fixed during a game).
struct Leaves<'a> {
    net: &'a Net,
    cur: &'a Tab,
    pp: f64,
    memo: crate::solver::KeyMap<f32>,
}

impl Leaves<'_> {
    /// (estimate A, estimate B, table-variance part, network part) of outcome `s` for team `m`.
    fn val(&mut self, local: &Tab, s: &GameState, m: usize) -> (f32, f32, f32, f32) {
        if s.game_over {
            let v = diff(s, m);
            return (v, v, 0.0, 0.0);
        }
        let sign = if s.active == m { 1.0 } else { -1.0 };
        let hk = hkey(s);
        match view(self.cur, local, &hk) {
            Some((pm, sa, wa, sb, wb)) => {
                let pp = self.pp;
                let ha = ((pm as f64 * pp + sa) / (pp + wa)) as f32;
                let hb = ((pm as f64 * pp + sb) / (pp + wb)) as f32;
                (sign * ha, sign * hb, (1.0 / (pp + wa + wb)) as f32, 0.0)
            }
            None => {
                let q = s.active;
                let r = if let Some(&r) = self.memo.get(&hk) {
                    r
                } else if self.net.trained() {
                    let r = self.net.eval_state(s, q);
                    self.memo.insert(hk, r);
                    r
                } else {
                    0.0
                };
                let d = sign * (diff(s, q) + r);
                (d, d, 0.0, 1.0)
            }
        }
    }

    /// One-ply double-estimate Q of every candidate at `gs` (for its side to move).
    #[allow(clippy::type_complexity)]
    fn q_one(&mut self, local: &Tab, gs: &GameState, cands: &[crate::actions::Cand], eps: f64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let m = gs.active;
        let n = cands.len();
        let (mut qa, mut qb, mut vu, mut vt) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        for (ai, c) in cands.iter().enumerate() {
            for (s, p) in gs.outcomes(&c.action, eps, 512) {
                let p = p as f32;
                let (a, b, t, u) = self.val(local, &s, m);
                qa[ai] += p * a;
                qb[ai] += p * b;
                vt[ai] += p * p * t;
                vu[ai] += p * p * u;
            }
        }
        (qa, qb, vu, vt)
    }
}

/// How deep self-play looks when choosing and when making its targets (`--target-depth`).
#[derive(Clone, Copy, Debug)]
pub struct TargetCfg {
    /// 1: the value of an action is the expectation of the next positions' values (as before);
    /// 2: each likely next position is valued by its best next action (one more decision deep).
    pub depth: usize,
    /// Only the best `width` actions (by the one-ply value) are searched deeper; the choice and
    /// the target are made among them.
    pub width: usize,
    /// Dice outcomes less likely than this keep their one-ply value.
    pub min_p: f64,
}

impl Default for TargetCfg {
    fn default() -> Self {
        TargetCfg { depth: 1, width: 4, min_p: 0.05 }
    }
}

/// One self-play game: reads `cur`, writes increments to the returned table.
#[allow(clippy::too_many_arguments)]
fn play_one(teams: &[TeamDef; 2], pool: &[TeamDef], net: &Net, cur: &Tab, tau2: f64, eps: f64, seed: u64, explore: f32, tc: TargetCfg, opp: Option<&Net>) -> (Tab, GenStats, [i32; 2]) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let (a, b) = if pool.len() >= 2 {
        // a random pair of the pool (the same team twice is allowed: mirror matches happen too)
        let mut r = SmallRng::seed_from_u64(seed ^ 0x7EA4_5EED_0000_0001);
        (&pool[r.gen_range(0..pool.len())], &pool[r.gen_range(0..pool.len())])
    } else if seed % 2 == 0 {
        (&teams[0], &teams[1])
    } else {
        (&teams[1], &teams[0])
    };
    let mut gs = GameState::new(a, b, seed, false);
    let mut local: Tab = Tab::default();
    let mut st = GenStats::default();
    let pp = 1.0 / tau2;
    let mut lv = Leaves { net, cur, pp, memo: Default::default() };
    // experiment (--archive-frac): one side's moves are chosen by an earlier network, greedily,
    // with no table; the positions are still learned from as usual
    let empty = Tab::default();
    let opp_side = (seed >> 1) as usize & 1;
    let mut olv = opp.map(|o| Leaves { net: o, cur: &empty, pp, memo: Default::default() });
    while !gs.game_over {
        gs.canonicalize();
        let m = gs.active;
        let pl = planes(&gs, m);
        let cands = legal_actions(&gs);
        let n = cands.len();
        let (mut qa, mut qb, vu, vt) = lv.q_one(&local, &gs, &cands, eps);
        if tc.depth >= 2 && n > 1 {
            // one decision deeper for the best few: each likely outcome is worth its best next action
            let avg: Vec<f32> = qa.iter().zip(&qb).map(|(x, y)| 0.5 * (x + y)).collect();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|x, y| avg[*y].partial_cmp(&avg[*x]).unwrap());
            let top: Vec<usize> = order.into_iter().take(tc.width.max(1)).collect();
            for i in 0..n {
                if !top.contains(&i) {
                    // out of the running: never chosen, never the target
                    qa[i] = f32::MIN;
                    qb[i] = f32::MIN;
                }
            }
            for &ai in &top {
                let (mut da, mut db) = (0.0f32, 0.0f32);
                for (s, p) in gs.outcomes(&cands[ai].action, eps, 512) {
                    let (a1, b1, _, _) = lv.val(&local, &s, m);
                    if s.game_over || p < tc.min_p {
                        da += p as f32 * a1;
                        db += p as f32 * b1;
                        continue;
                    }
                    let c2 = legal_actions(&s);
                    let (qa2, qb2, _, _) = lv.q_one(&local, &s, &c2, eps);
                    let avg2: Vec<f32> = qa2.iter().zip(&qb2).map(|(x, y)| 0.5 * (x + y)).collect();
                    let k = argmax(&avg2);
                    let sign = if s.active == m { 1.0 } else { -1.0 };
                    da += p as f32 * sign * qa2[k];
                    db += p as f32 * sign * qb2[k];
                }
                qa[ai] = da;
                qb[ai] = db;
            }
        }
        let use_a = rng.gen_bool(0.5);
        let (sel, ev) = if use_a { (&qa, &qb) } else { (&qb, &qa) };
        let ai = argmax(sel);
        let target = ev[ai];
        let floor = 0.01 * tau2 as f32 + 1e-6;
        let var_t = (tau2 as f32 * vu[ai] + vt[ai]).max(floor);
        let d0 = diff(&gs, m);
        let prior = d0 + net.eval(&pl);
        if st.probe.len() < 20 && rng.gen_bool(0.1) {
            st.probe.push(pl.clone().into_boxed_slice());
        }
        if st.var_t.len() < 50 {
            st.var_t.push(var_t);
        }
        let k = hkey(&gs);
        let m0 = cur.get(&k).map(|c| c.m).unwrap_or(prior);
        let rec = Rec { key: k, m0, pl, d0, prior, target, var_t, vt: vt[ai], vu: vu[ai], use_a };
        let i = if let Some(o) = olv.as_mut().filter(|_| m == opp_side) {
            let (oa, ob, _, _) = o.q_one(&empty, &gs, &cands, eps);
            let avg: Vec<f32> = oa.iter().zip(&ob).map(|(x, y)| 0.5 * (x + y)).collect();
            argmax(&avg)
        } else if rng.r#gen::<f32>() < explore {
            rng.gen_range(0..n)
        } else {
            let avg: Vec<f32> = qa.iter().zip(&qb).map(|(x, y)| 0.5 * (x + y)).collect();
            argmax(&avg)
        };
        apply_rec(&mut local, &rec, rec.target, &mut st);
        gs.apply(&cands[i].action);
    }
    (local, st, [gs.teams[0].score, gs.teams[1].score])
}

/// One decision's update.
struct Rec {
    key: u128,
    m0: f32,
    pl: Vec<crate::planes::Feat>,
    d0: f32,
    prior: f32,
    target: f32,
    var_t: f32,
    vt: f32,
    vu: f32,
    use_a: bool,
}

fn apply_rec(local: &mut Tab, r: &Rec, target: f32, st: &mut GenStats) {
    let res = (target - r.prior) as f64;
    st.res_sum += res * res;
    st.res_sq += res * res * res * res;
    st.res_n += 1;
    st.tau_acc += res * res - r.vt as f64;
    st.tau_den += 1.0 + r.vu as f64;
    let e = local.entry(r.key).or_insert_with(|| Cell { m: r.m0, sa: 0.0, wa: 0.0, na: 0, sb: 0.0, wb: 0.0, nb: 0, diff: r.d0, planes: r.pl.clone().into_boxed_slice() });
    let w = 1.0 / r.var_t as f64;
    if r.use_a {
        e.sa += w * target as f64;
        e.wa += w;
        e.na += 1;
    } else {
        e.sb += w * target as f64;
        e.wb += w;
        e.nb += 1;
    }
}

struct Old {
    table: Tab,
    net: Net,
    bytes: f64,
    /// staleness: mean squared change of the bootstrapping MLP vs the current one
    d2: f32,
}

fn drift_between(a: &Net, b: &Net, probe: &[Box<[crate::planes::Feat]>]) -> f32 {
    if probe.is_empty() {
        return 0.0;
    }
    let s: f32 = probe.par_iter().map(|p| {
        let (x, y) = (a.eval(p), b.eval(p));
        (x - y) * (x - y)
    }).sum();
    s / probe.len() as f32
}

/// Rough memory of a table: key, cell, bit planes and hash-map overhead.
fn tab_bytes(t: &Tab) -> f64 {
    t.values().map(|c| 120.0 + 2.0 * c.planes.len() as f64).sum::<f64>() * 1.3
}

/// The current table becomes a kept old table (bootstrapped by `net_used`); a new one starts.
fn rotate(olds: &mut Vec<Old>, table: &mut Tab, net_used: Net, generation: &mut usize) {
    let t = std::mem::take(table);
    let bytes = tab_bytes(&t);
    olds.push(Old { table: t, net: net_used, bytes, d2: 0.0 });
    *generation += 1;
}

/// Drop the oldest kept tables while over the memory budget or the table count.
fn enforce_memory(olds: &mut Vec<Old>, table: &Tab, mem_gb: f64, keep_max: usize) {
    let cur = tab_bytes(table);
    while !olds.is_empty() && (olds.iter().map(|o| o.bytes).sum::<f64>() + cur > mem_gb * 1e9 || olds.len() + 1 > keep_max) {
        olds.remove(0);
    }
}

/// Win share (draw = half) and touchdown difference per game of `a` against `b`.
fn evaluate(teams: &[TeamDef; 2], a: &Bot, b: &Bot, games: usize, seed: u64) -> (f32, f32) {
    let res: Vec<(f32, f32)> = (0..games)
        .into_par_iter()
        .map(|g| {
            let (bots, flip) = if g % 2 == 0 { ([a, b], false) } else { ([b, a], true) };
            let out = play_game(&teams[0], &teams[1], bots, seed + g as u64, false);
            let (mine, theirs) = if flip { (out.score[1], out.score[0]) } else { (out.score[0], out.score[1]) };
            let w = if mine > theirs { 1.0 } else if mine == theirs { 0.5 } else { 0.0 };
            (w, (mine - theirs) as f32)
        })
        .collect();
    let n = res.len().max(1) as f32;
    (res.iter().map(|x| x.0).sum::<f32>() / n, res.iter().map(|x| x.1).sum::<f32>() / n)
}

pub fn run(teams: &[TeamDef; 2], cfg: &AutoCfg) {
    // never overwrite an earlier run (its latest.net would be replaced at the first swap)
    let prev = format!("{}/progress.csv", cfg.out);
    if !cfg.overwrite && std::fs::metadata(&prev).is_ok_and(|m| m.len() > 200) {
        eprintln!("{} already holds a run ({prev}). Pick another --out, move it away, or add --overwrite.", cfg.out);
        std::process::exit(2);
    }
    std::fs::create_dir_all(&cfg.out).ok();
    std::fs::create_dir_all("models").ok();
    let run_name = std::path::Path::new(&cfg.out).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or("run".into());
    let mut net = match &cfg.init_model {
        Some(p) => Net::load(p).unwrap_or_else(|e| panic!("{e}")),
        None => Net::untrained(),
    };
    let mut rng = SmallRng::seed_from_u64(cfg.seed + 1);
    let mut table: Tab = Tab::default();
    let mut olds: Vec<Old> = vec![];
    let mut tau2: f64 = 1.0;
    let mut gst = GenStats::default();
    let mut generation = 0usize;
    let mut games_in_gen = 0usize;
    let mut games = 0usize;
    let mut tds = 0i64;
    let t0 = Instant::now();
    let mut prog = std::fs::File::create(format!("{}/progress.csv", cfg.out)).unwrap();
    writeln!(prog, "games,seconds,generation,table,old_tables,tau2,win_vs_stock,td_vs_stock,win_vs_random,td_vs_random").ok();
    let acfg = AgentCfg { eps: cfg.eps, all_actions: false, init: Init::Zero };
    let pb = crate::ui::bar(cfg.games as u64, "train-auto", "games");
    let mut next_eval = 0usize;
    // training clock for the team tournaments: time spent in them does not count
    let paused = std::time::Duration::ZERO;
    let mut archive: Vec<Net> = vec![];
    let mut last_arch = Instant::now();
    let mut team_job: Option<std::process::Child> = None;
    let mut last_team_label = String::new();
    let mut prev_team_model: Option<String> = None;
    std::fs::remove_file(format!("{}/finished", cfg.out)).ok();
    let _bbbot = bbbot_watch(cfg, &pb);
    let mut next_team_h = cfg.team_elo_every_h;
    if !cfg.pool.is_empty() {
        println!("{} self-play draws its teams from {} rosters: {}", paint("1;35", "▶ teams"), cfg.pool.len(), cfg.pool.iter().map(|t| t.race.as_str()).collect::<Vec<_>>().join(", "));
    }
    // hourly checkpoints, rated by a background tournament (the only copies of old networks)
    let pbc = pb.clone();
    let mut ckpt = crate::ckpt::Checkpointer::start(&cfg.out, teams, acfg, cfg.ckpt.clone(), move |l| say(&pbc, l));
    let ck_say = |pb: &indicatif::ProgressBar, r: Result<String, String>| match r {
        Ok(m) => say(pb, format!("{} {m}", paint("1;34", "✦ CKPT"))),
        Err(e) => say(pb, paint("1;31", &format!("✗ checkpoint not saved: {e}"))),
    };
    ck_say(&pb, ckpt.save(&net, 0));
    let mut swaps = 0usize;
    let mut last_restart = Instant::now() - std::time::Duration::from_secs(3600);
    let mut cont = Some(crate::learner::Learner::start(&cfg.cont, &net).unwrap_or_else(|e| panic!("cannot start the continuous learner: {e}")));
    println!(
        "{} {} games, chunks of {}, tables of {} games, {}, AdamW lr {} wd {}, ε {}, continuous JAX learner on {}, memory budget {} GB",
        paint("1;35", "▶ train-auto"), cfg.games, cfg.chunk, cfg.cont_table, model_desc(cfg), cfg.cont.lr, cfg.cont.wd,
        if cfg.explore_list.is_empty() { format!("{}", cfg.explore) } else { format!("{:?} by game", cfg.explore_list) },
        cont.as_ref().map(|c| c.device.clone()).unwrap_or_default(), cfg.mem_gb
    );
    loop {
        // ---- evaluation
        if games >= next_eval {
            let me = Bot::Agent(Arc::new(Agent { model: net.clone(), cfg: acfg, search: Default::default() }));
            let (ws, ts) = evaluate(teams, &me, &Bot::Stock, cfg.eval_games, cfg.seed * 7919 + games as u64);
            let (wr, tr) = evaluate(teams, &me, &Bot::Random, cfg.eval_games / 2, cfg.seed * 104_729 + games as u64);
            let col = |w: f32| if w >= 0.5 { "1;32" } else if w >= 0.25 { "1;33" } else { "1;31" };
            let line = format!(
                "{} [{:>7.0}s] {:>7} games | gen {:>3} | swaps {:>3} | table {:>8} (+{} old) | τ² {:.4} | vs stock {} ({:+.2} TD) | vs random {} ({:+.2} TD)",
                paint("1;36", "◆ EVAL"), t0.elapsed().as_secs_f32(), games, generation, swaps, table.len(), olds.len(), tau2,
                paint(col(ws), &format!("{ws:.2}")), ts, paint(col(wr), &format!("{wr:.2}")), tr
            );
            say(&pb, line);
            writeln!(prog, "{},{:.0},{},{},{},{:.5},{:.4},{:.3},{:.4},{:.3}", games, t0.elapsed().as_secs_f32(), generation, table.len(), olds.len(), tau2, ws, ts, wr, tr).ok();
            prog.flush().ok();
            next_eval += cfg.eval_every;
        }
        if ckpt.due() {
            ck_say(&pb, ckpt.save(&net, games));
        }
        // ---- a background team round robin that has finished: its result line
        if team_job.as_mut().is_some_and(|c| c.try_wait().ok().flatten().is_some()) {
            team_job = None;
            let log = std::fs::read_to_string(format!("{}/teams/{}.log", cfg.out, last_team_label)).unwrap_or_default();
            let line = log.lines().filter(|l| l.contains("games (") || l.starts_with("all teams:")).collect::<Vec<_>>().join(" | ");
            let line = if line.is_empty() { "finished without a result: see the log".to_string() } else { line };
            say(&pb, format!("{} {last_team_label}: {line}", paint("1;35", "♜ TEAMS")));
        }
        // ---- team round robin every `team_elo_every_h` hours of training, in the background
        let train_h = (t0.elapsed() - paused).as_secs_f64() / 3600.0;
        if cfg.team_elo_every_h > 0.0 && cfg.pool.len() >= 2 && train_h >= next_team_h {
            let label = format!("{}h", format!("{:.2}", next_team_h).trim_end_matches('0').trim_end_matches('.'));
            if team_job.as_mut().is_some_and(|c| c.try_wait().ok().flatten().is_none()) {
                say(&pb, format!("{} {label}: the previous round robin is still running; skipping this one", paint("1;35", "♜ TEAMS")));
            } else {
                team_job = team_round(cfg, &net, &label, &mut prev_team_model, &pb);
                last_team_label = label;
            }
            next_team_h += cfg.team_elo_every_h;
        }
        if games >= cfg.games {
            break;
        }
        if cfg.max_minutes > 0.0 && (t0.elapsed() - paused).as_secs_f64() >= cfg.max_minutes * 60.0 {
            say(&pb, format!("{} after {:.1} minutes of training (--max-minutes), {games} games", paint("1;33", "■ STOP"), cfg.max_minutes));
            break;
        }
        // ---- experiment: an archive of earlier networks, one added every --archive-every-s
        if cfg.archive_frac > 0.0 && net.trained() && last_arch.elapsed().as_secs_f64() >= cfg.archive_every_s {
            last_arch = Instant::now();
            archive.push(net.clone());
            if archive.len() > cfg.archive_keep {
                // thin out: drop a random middle one, so old and recent networks both stay
                let k = 1 + (games % (archive.len() - 2).max(1));
                archive.remove(k.min(archive.len() - 2));
            }
        }
        // ---- play a chunk in parallel
        let n = cfg.chunk.min(cfg.games - games);
        let seed0 = cfg.seed * 1_000_003 + games as u64;
        let results: Vec<(Tab, GenStats, [i32; 2])> = (0..n)
            .into_par_iter()
            .map(|i| {
                let gi = games + i;
                let eps = if cfg.explore_list.is_empty() { cfg.explore } else { cfg.explore_list[gi % cfg.explore_list.len()] };
                let sd = seed0 + i as u64;
                let pick = (sd.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / (1u64 << 24) as f64;
                let opp = if !archive.is_empty() && pick < cfg.archive_frac { Some(&archive[(sd as usize / 7) % archive.len()]) } else { None };
                let r = play_one(teams, &cfg.pool, &net, &table, tau2, cfg.eps, sd, eps, cfg.target, opp);
                pb.inc(1);
                r
            })
            .collect();
        let mut touched: Vec<u128> = vec![];
        for (local, st, score) in results {
            tds += (score[0] + score[1]) as i64;
            for (k, c) in local {
                touched.push(k);
                match table.get_mut(&k) {
                    Some(e) => e.add(&c),
                    None => {
                        table.insert(k, c);
                    }
                }
            }
            gst.merge(st, &mut rng);
        }
        games += n;
        games_in_gen += n;
        if gst.res_n >= 30 {
            tau2 = (gst.tau_acc / gst.tau_den).max(1e-4);
        }
        pb.set_message(format!(
            "gen {generation} · table {} · τ² {:.4} · {:.2} TD/game",
            table.len(), tau2, tds as f64 / games as f64
        ));
        // ---- continuous learner: stream this chunk's updated positions, pick up published nets
        // (a learner that died is restarted from the current network, so training never stops)
        if let Some(why) = cont.as_mut().and_then(|cl| cl.died()) {
            pb.println(format!("{} the learner exited ({why}); restarting it from the current network", paint("1;31", "✖ LEARNER")));
            cont = None;
        }
        if cont.is_none() && last_restart.elapsed().as_secs() >= 60 {
            last_restart = Instant::now();
            cont = crate::learner::Learner::start(&cfg.cont, &net).map_err(|e| pb.println(format!("{} cannot restart the learner ({e}); trying again in a minute", paint("1;31", "✖ LEARNER")))).ok();
        }
        if let Some(cl) = cont.as_mut() {
            let e2 = cl.e2.max(1e-4);
            let mut msg: Vec<(&[crate::planes::Feat], f32, f32)> = Vec::with_capacity(touched.len() * 2);
            for k in &touched {
                if let Some(c) = table.get(k) {
                    let w = c.wa + c.wb;
                    if w > 0.0 {
                        msg.push((&c.planes, ((c.sa + c.sb) / w) as f32 - c.diff, 1.0 / ((1.0 / w) as f32 + e2)));
                    }
                }
            }
            // plus a sample of the kept older tables, so the learner does not forget them
            let n_old = (msg.len() as f32 * cfg.cont_old_ratio) as usize;
            let old_total: usize = olds.iter().map(|o| o.table.len()).sum();
            if n_old > 0 && old_total > 0 {
                for o in &olds {
                    let share = (n_old * o.table.len()) / old_total.max(1);
                    if share == 0 {
                        continue;
                    }
                    let step = (o.table.len() / share).max(1);
                    let skip = rng.gen_range(0..step);
                    for c in o.table.values().skip(skip).step_by(step).take(share) {
                        let w = c.wa + c.wb;
                        if w > 0.0 {
                            msg.push((&c.planes, ((c.sa + c.sb) / w) as f32 - c.diff, 1.0 / ((1.0 / w) as f32 + o.d2 + e2)));
                        }
                    }
                }
            }
            // --sym: also send the mirror image of every position
            let mirrored: Vec<(Vec<crate::planes::Feat>, f32, f32)> = if crate::game::sym_on() {
                msg.iter().map(|x| (crate::planes::mirror_planes(x.0), x.1, x.2)).collect()
            } else {
                vec![]
            };
            for m in &mirrored {
                msg.push((&m.0, m.1, m.2));
            }
            if !msg.is_empty() {
                let mw = msg.iter().map(|x| x.2 as f64).sum::<f64>() / msg.len() as f64;
                let bytes = crate::learner::encode(&msg, mw as f32);
                cl.send(bytes);
            }
            if let Some((new_net, st)) = cl.poll() {
                let prev = std::mem::replace(&mut net, new_net);
                for o in olds.iter_mut() {
                    o.d2 = drift_between(&o.net, &net, &gst.probe);
                }
                swaps += 1;
                for p in [format!("{}/latest.net", cfg.out), format!("models/{run_name}.net")] {
                    if let Err(e) = net.save(&p) {
                        say(&pb, paint("1;31", &format!("✗ could not save {p}: {e}")));
                    }
                }
                let _ = prev;
                say(&pb, format!(
                    "{} {} publish #{} from the learner on {}: {} steps ({:.1}/s), {} samples received, buffer {}, error {} {}",
                    paint("1;35", "⟳ SWAP"), paint("1;36", &format!("@ {games} games")),
                    st.publish, st.device, st.steps, st.steps_per_sec, st.received, st.buffer,
                    paint("1;32", &format!("{:.4}", st.e2)),
                    if cl.dropped > 0 { paint("1;33", &format!("({} batches dropped: learner busy)", cl.dropped)) } else { String::new() }
                ));
            }
            if games_in_gen >= cfg.cont_table {
                rotate(&mut olds, &mut table, net.clone(), &mut generation);
                if let Some(o) = olds.last_mut() {
                    o.d2 = 0.0;
                }
                enforce_memory(&mut olds, &table, cfg.mem_gb, cfg.keep_max);
                games_in_gen = 0;
                gst = GenStats::default();
            }
        }
    }
    if let Some(cl) = cont.take() {
        say(&pb, format!("{} stopping the learner", paint("1;34", "⇢")));
        if let Some(n) = cl.finish() {
            net = n;
            net.save(&format!("{}/latest.net", cfg.out)).ok();
            net.save(&format!("models/{run_name}.net")).ok();
            say(&pb, format!("{} final weights from the learner", paint("1;35", "⟳ SWAP")));
        }
    }
    let _ = (&net, swaps);
    ck_say(&pb, ckpt.save(&net, games));
    say(&pb, format!("{} waiting for the checkpoint tournament", paint("1;34", "⇢")));
    ckpt.finish();
    std::fs::write(format!("{}/finished", cfg.out), "").ok();
    if team_job.as_mut().is_some_and(|c| c.try_wait().ok().flatten().is_none()) {
        say(&pb, format!("{} a team round robin is still running in the background ({}/teams/)", paint("1;35", "♜ TEAMS"), cfg.out));
    }
    crate::ui::finish(&pb, "train-auto", "games");
    println!("outputs in {}/ (progress.csv, latest.net, checkpoints/: ck_NNN.net, matches.csv, index.csv, elo_progress.pdf; teams/: one folder per team round robin, elo_teams.pdf); latest model also in models/{run_name}.net", cfg.out);
}

/// Run a command at low priority (`nice -n 10` where there is one), so training keeps its cores.
fn niced(prog: &str, args: &[String], log: &str) -> std::io::Result<std::process::Child> {
    let out = std::fs::OpenOptions::new().create(true).append(true).open(log)?;
    let err = out.try_clone()?;
    let has_nice = std::process::Command::new("nice").arg("true").status().is_ok_and(|s| s.success());
    let mut c = if has_nice {
        let mut c = std::process::Command::new("nice");
        c.args(["-n", "10", prog]);
        c
    } else {
        std::process::Command::new(prog)
    };
    c.args(args).stdout(out).stderr(err).spawn()
}

/// Save the network as `<out>/teams/net_<label>.net` and start the team round robin on it in a
/// background process (`team-elo`, `--team-threads` threads, low priority): self-play goes on.
fn team_round(cfg: &AutoCfg, net: &Net, label: &str, prev: &mut Option<String>, pb: &indicatif::ProgressBar) -> Option<std::process::Child> {
    let dir = format!("{}/teams", cfg.out);
    std::fs::create_dir_all(&dir).ok();
    let model = format!("{dir}/net_{label}.net");
    if let Err(e) = net.save(&model) {
        say(pb, paint("1;31", &format!("✗ team round robin: {model}: {e}")));
        return None;
    }
    // (after a rebuild during the run, Linux reports the old binary's path as "... (deleted)")
    let exe = std::env::current_exe().map(|p| p.to_string_lossy().trim_end_matches(" (deleted)").to_string()).unwrap_or("target/release/blood_bowl_rl".into());
    let args: Vec<String> = ["team-elo", "--ruleset", "bb2025", "--model", &model, "--games", &cfg.team_games.to_string(), "--out", &cfg.out, "--label", label, "--threads", &cfg.team_threads.to_string(), "--team-pool", &cfg.team_pool_dir, "--seed", &(cfg.seed * 31 + 7).to_string(), "--eps", &cfg.eps.to_string()]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut args = args;
    if let Some(p) = prev.as_ref() {
        args.extend(["--versus".to_string(), p.clone()]);
    }
    *prev = Some(model.clone());
    let log = format!("{dir}/{label}.log");
    match niced(&exe, &args, &log) {
        Ok(c) => {
            say(pb, format!("{} {label} of training: team round robin started in the background ({} threads; {log}); training goes on", paint("1;35", "♜ TEAMS"), cfg.team_threads));
            Some(c)
        }
        Err(e) => {
            say(pb, paint("1;31", &format!("✗ cannot start the team round robin: {e}")));
            None
        }
    }
}

/// BB2016: start bridge/watch.py, which plays each new checkpoint against botbowl's scripted bot
/// inside botbowl and records a game, in the background (needs `make botbowl`).
fn bbbot_watch(cfg: &AutoCfg, pb: &indicatif::ProgressBar) -> Option<std::process::Child> {
    if cfg.bbbot_games == 0 || crate::game::rules().bb2025 || crate::game::rules().mini {
        return None;
    }
    let bb = std::env::var("BOTBOWL_DIR").unwrap_or("ext/botbowl".into());
    if !std::path::Path::new(&bb).join("botbowl").exists() {
        say(pb, format!("{} no botbowl in {bb} (make botbowl): no evaluation against botbowl's scripted bot", paint("1;33", "▷ BBBOT")));
        return None;
    }
    let dir = format!("{}/bbbot", cfg.out);
    std::fs::create_dir_all(&dir).ok();
    let args: Vec<String> = ["bridge/watch.py", &cfg.out, "--games", &cfg.bbbot_games.to_string(), "--procs", &cfg.bbbot_procs.to_string(), "--opp", &cfg.bbbot_opps].iter().map(|s| s.to_string()).collect();
    let log = format!("{dir}/watch.log");
    match niced(&cfg.cont.python, &args, &log) {
        Ok(c) => {
            say(pb, format!("{} every new checkpoint plays {} games against each of {} inside botbowl, in the background ({} processes; {log})", paint("1;36", "▷ BBBOT"), cfg.bbbot_games, cfg.bbbot_opps, cfg.bbbot_procs));
            Some(c)
        }
        Err(e) => {
            say(pb, paint("1;31", &format!("✗ cannot start bridge/watch.py: {e}")));
            None
        }
    }
}

/// The value function being trained, for the start-up line.
fn model_desc(cfg: &AutoCfg) -> String {
    let c = &cfg.cont;
    let w = if c.width == 0 { 64 } else { c.width };
    let din = crate::dsets::Geo::current().din();
    if c.arch == "dspairs" {
        let pr = if c.pair_radius >= 26 { "between every two players".to_string() } else { format!("within {} squares", c.pair_radius) };
        format!("Deep Sets + pair terms: up to {} players x {din} inputs -> phi {w}; pairs {pr} -> psi {}; own/opponent sum and max of both -> rho {w} -> {w} -> 1", c.nmax, c.pair_width)
    } else {
        format!("Deep Sets: up to {} players x {din} inputs -> phi {w} -> own/opponent sum and max -> rho {w} -> {w} -> 1", c.nmax)
    }
}

/// `bench-selfplay`: single-threaded self-play speed and a checksum of everything a game
/// produces (scores, table keys, targets, weights), to check that optimisations change nothing.
/// Without `model`: a random Deep Sets + pairs network (width 64, pairs within 2 squares).
/// Reference (BB2016 --sym, 10 games, seed 1): checksum d0f2b84c875e7fa78c52d1d6d20af03a ca9f8165b56eb702 24.561358
pub fn bench(teams: &[TeamDef; 2], games: usize, seed: u64, model: Option<&str>, tc: TargetCfg) {
    let net = match model {
        Some(p) => Net::load(p).unwrap_or_else(|e| panic!("{e}")),
        None => Net::random(64, 32, crate::dsets::PAIR_R, seed),
    };
    let cur: Tab = Tab::default();
    let t0 = Instant::now();
    let (mut decisions, mut ck, mut tds, mut pk) = (0usize, 0u128, 0i64, 0u64);
    let mut tsum = 0.0f64;
    for g in 0..games {
        let (local, _, sc) = play_one(teams, &[], &net, &cur, 1.0, 0.01, seed + g as u64, 0.1, tc, None);
        let mut keys: Vec<_> = local.iter().collect();
        keys.sort_by_key(|x| *x.0);
        for (k, c) in keys {
            decisions += (c.na + c.nb) as usize;
            ck = ck.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(*k);
            for &b in c.planes.iter() {
                pk = pk.wrapping_mul(1_000_003).wrapping_add(b as u64);
            }
            tsum += c.sa + c.sb + 1e-3 * (c.wa + c.wb);
        }
        tds += (sc[0] + sc[1]) as i64;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("{games} games, {decisions} decisions, {tds} TDs in {dt:.2}s: {:.3} games/s, {:.0} decisions/s (1 thread)", games as f64 / dt, decisions as f64 / dt);
    println!("checksum {:032x} {:016x} {:.6}", ck, pk, tsum);
}

