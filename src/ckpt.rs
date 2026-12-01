//! Hourly checkpoints with a background Elo tournament.
//!
//! Every `every` (default one hour) of training, the current network is copied to
//! `<out>/checkpoints/ck_NNN.net`. A background thread with its own few cores then plays it
//! against our stock and random bots and earlier checkpoints, keeps every result
//! (`matches.csv`; `index.csv` gives each checkpoint's training time), fits Elo ratings to all
//! results at once (Bradley-Terry, draws count half, stock anchored at 1000) for the log line and
//! `elo.csv`, and has `scripts/plot_elo.py` redraw `elo_progress.pdf` from the CSV files. This is
//! the only mechanism that keeps old networks.

use crate::agents::Bot;
use crate::learn::{match_up, Agent, AgentCfg};
use crate::net::Net;
use crate::roster::TeamDef;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct CkptCfg {
    pub every: Duration,
    pub games: usize,
    pub threads: usize,
    /// Most recent earlier checkpoints each new one plays.
    pub recent: usize,
    /// Older checkpoints (spread evenly) each new one also plays.
    pub older: usize,
}

struct Entry {
    name: String,
    path: Option<String>, // None: a fixed bot (stock, random)
    hours: f64,
    games: usize,
}

enum Msg {
    New(Entry),
    Stop,
}

pub struct Checkpointer {
    dir: String,
    cfg: CkptCfg,
    tx: Sender<Msg>,
    handle: Option<std::thread::JoinHandle<()>>,
    last: Instant,
    start: Instant,
    n: usize,
    last_games: Option<usize>,
    paused: Arc<AtomicBool>,
    idle: Arc<AtomicBool>,
    pause_t: Option<Instant>,
}

/// Shared pause switch between the trainer and the tournament thread.
#[derive(Clone)]
struct Gate {
    paused: Arc<AtomicBool>,
    idle: Arc<AtomicBool>,
}

impl Gate {
    /// Run `f` when not paused, marking the thread busy meanwhile.
    fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        while self.paused.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(200));
        }
        self.idle.store(false, Ordering::SeqCst);
        // paused between the check and the store: give way again
        if self.paused.load(Ordering::SeqCst) {
            self.idle.store(true, Ordering::SeqCst);
            return self.run(f);
        }
        let r = f();
        self.idle.store(true, Ordering::SeqCst);
        r
    }
}

impl Checkpointer {
    pub fn start(out: &str, teams: &[TeamDef; 2], acfg: AgentCfg, cfg: CkptCfg, log: impl Fn(String) + Send + 'static) -> Self {
        let dir = format!("{out}/checkpoints");
        std::fs::create_dir_all(&dir).ok();
        let (tx, rx) = channel();
        let teams = teams.clone();
        let (d, c) = (dir.clone(), cfg.clone());
        let (paused, idle) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(true)));
        let gate = Gate { paused: paused.clone(), idle: idle.clone() };
        let handle = std::thread::Builder::new().name("checkpoints".into()).spawn(move || worker(d, teams, acfg, c, rx, gate, log)).expect("checkpoint thread");
        Checkpointer { dir, cfg, tx, handle: Some(handle), last: Instant::now(), start: Instant::now(), n: 0, last_games: None, paused, idle, pause_t: None }
    }

    /// Stop the tournament (waits for the match in progress) and the checkpoint clock.
    pub fn pause(&mut self) {
        self.paused.store(true, Ordering::SeqCst);
        while !self.idle.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(100));
        }
        self.pause_t = Some(Instant::now());
    }

    /// Restart after `pause`; the paused time does not count as training time.
    pub fn resume(&mut self) {
        if let Some(t) = self.pause_t.take() {
            let d = t.elapsed();
            self.last += d;
            self.start += d;
        }
        self.paused.store(false, Ordering::SeqCst);
    }

    pub fn due(&self) -> bool {
        self.last.elapsed() >= self.cfg.every
    }

    /// Copy `net` as the next checkpoint and queue it for the tournament.
    pub fn save(&mut self, net: &Net, games: usize) -> Result<String, String> {
        if self.last_games == Some(games) {
            self.last = Instant::now();
            return Ok(format!("no new games since ck_{:03}; not saved again", self.n - 1));
        }
        self.last_games = Some(games);
        let path = format!("{}/ck_{:03}.net", self.dir, self.n);
        net.save(&path).map_err(|e| format!("{path}: {e}"))?;
        let hours = self.start.elapsed().as_secs_f64() / 3600.0;
        let name = format!("ck_{:03}", self.n);
        let ix = format!("{}/index.csv", self.dir);
        let new = !std::path::Path::new(&ix).exists();
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&ix) {
            if new {
                writeln!(f, "name,hours,training_games,path").ok();
            }
            writeln!(f, "{name},{hours:.4},{games},{path}").ok();
        }
        self.tx.send(Msg::New(Entry { name: name.clone(), path: Some(path.clone()), hours, games })).ok();
        self.n += 1;
        self.last = Instant::now();
        Ok(format!("{name} ({hours:.2} h, {games} games) -> {path}"))
    }

    /// Wait for the tournament to finish the queued checkpoints.
    pub fn finish(mut self) {
        self.tx.send(Msg::Stop).ok();
        if let Some(h) = self.handle.take() {
            h.join().ok();
        }
    }
}

fn worker(dir: String, teams: [TeamDef; 2], acfg: AgentCfg, cfg: CkptCfg, rx: Receiver<Msg>, gate: Gate, log: impl Fn(String)) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(cfg.threads.max(1)).thread_name(|i| format!("ckpt-{i}")).build().expect("checkpoint pool");
    let mut players = vec![
        Entry { name: "stock".into(), path: None, hours: f64::NAN, games: 0 },
        Entry { name: "random".into(), path: None, hours: f64::NAN, games: 0 },
    ];
    // results[i][j] = (score of i against j, games)
    let mut res: Vec<Vec<(f64, f64)>> = vec![vec![(0.0, 0.0); 2]; 2];
    let mut matches = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/matches.csv")).expect("matches.csv");
    writeln!(matches, "a,b,games,wins_a,draws,losses_a,td_a,td_b").ok();
    // stock vs random once, so the two anchors are connected from the start
    let t = Instant::now();
    let r = gate.run(|| pool.install(|| match_up(&Bot::Stock, &Bot::Random, &teams, cfg.games, 77, None)));
    record(&mut res, &mut matches, &players, 0, 1, &r);
    log(format!("{} stock vs random: {:.1}/{} ({:.0}s)", crate::ui::paint("1;34", "♛ ELO"), r.iter().map(|x| x.0).sum::<f64>(), r.len(), t.elapsed().as_secs_f64()));
    while let Ok(msg) = rx.recv() {
        let e = match msg {
            Msg::New(e) => e,
            Msg::Stop => break,
        };
        let t = Instant::now();
        let me = players.len();
        players.push(e);
        for row in res.iter_mut() {
            row.push((0.0, 0.0));
        }
        res.push(vec![(0.0, 0.0); players.len()]);
        let bot = |i: usize| -> Option<Bot> {
            match players[i].path.as_deref() {
                None => Some(if players[i].name == "random" { Bot::Random } else { Bot::Stock }),
                Some(p) => Agent::load(p, acfg).ok().map(|a| Bot::Agent(Arc::new(a))),
            }
        };
        let Some(mine) = bot(me) else {
            log(format!("{} cannot load {}", crate::ui::paint("1;31", "✗ ELO"), players[me].name));
            continue;
        };
        for j in opponents(me, &cfg) {
            let Some(other) = bot(j) else { continue };
            let seed = 1000 + (me * 131 + j) as u64;
            let r = gate.run(|| pool.install(|| match_up(&mine, &other, &teams, cfg.games, seed, None)));
            record(&mut res, &mut matches, &players, me, j, &r);
        }
        let (elo, se) = fit(&res, 0);
        write_outputs(&dir, &players, &res, &elo, &se);
        let best = (2..players.len()).max_by(|a, b| elo[*a].partial_cmp(&elo[*b]).unwrap()).unwrap_or(me);
        log(format!(
            "{} {} ({:.1} h): {:.0} ± {:.0} | stock 1000, random {:.0} | best {} {:.0} | {} games in {:.0}s -> {dir}/elo_progress.pdf",
            crate::ui::paint("1;34", "♛ ELO"),
            players[me].name,
            players[me].hours,
            elo[me],
            se[me],
            elo[1],
            players[best].name,
            elo[best],
            opponents(me, &cfg).len() * cfg.games,
            t.elapsed().as_secs_f64()
        ));
    }
}

/// Opponents of checkpoint `me`: stock, random, the `recent` previous checkpoints and up to
/// `older` earlier ones spread evenly.
fn opponents(me: usize, cfg: &CkptCfg) -> Vec<usize> {
    let mut v = vec![0, 1];
    let first = 2;
    let prev: Vec<usize> = (first..me).collect();
    let k = prev.len().saturating_sub(cfg.recent);
    v.extend(&prev[k..]);
    let old = &prev[..k];
    if !old.is_empty() && cfg.older > 0 {
        let m = cfg.older.min(old.len());
        for i in 0..m {
            v.push(old[i * old.len() / m]);
        }
    }
    v.sort();
    v.dedup();
    v
}

fn record(res: &mut [Vec<(f64, f64)>], f: &mut std::fs::File, p: &[Entry], i: usize, j: usize, r: &[(f64, i32, i32)]) {
    let s: f64 = r.iter().map(|x| x.0).sum();
    let n = r.len() as f64;
    res[i][j].0 += s;
    res[i][j].1 += n;
    res[j][i].0 += n - s;
    res[j][i].1 += n;
    let w = r.iter().filter(|x| x.0 == 1.0).count();
    let d = r.iter().filter(|x| x.0 == 0.5).count();
    let (ta, tb) = r.iter().fold((0, 0), |a, x| (a.0 + x.1, a.1 + x.2));
    writeln!(f, "{},{},{},{},{},{},{},{}", p[i].name, p[j].name, r.len(), w, d, r.len() - w - d, ta, tb).ok();
    f.flush().ok();
}

/// Bradley-Terry ratings fitted to all results at once (a draw counts half), with one virtual
/// draw of each player against the anchor (keeps ratings finite for 0% or 100% records).
/// Returns Elo (anchor = 1000) and standard errors from the Fisher information.
pub fn fit(res: &[Vec<(f64, f64)>], anchor: usize) -> (Vec<f64>, Vec<f64>) {
    let n = res.len();
    let mut w = res.to_vec();
    for i in 0..n {
        if i != anchor {
            w[i][anchor].0 += 0.5;
            w[i][anchor].1 += 1.0;
            w[anchor][i].0 += 0.5;
            w[anchor][i].1 += 1.0;
        }
    }
    let mut g = vec![1.0f64; n];
    for _ in 0..5000 {
        let mut ng = g.clone();
        let mut delta = 0.0f64;
        for i in 0..n {
            let wins: f64 = (0..n).map(|j| w[i][j].0).sum();
            let den: f64 = (0..n).filter(|&j| j != i && w[i][j].1 > 0.0).map(|j| w[i][j].1 / (g[i] + g[j])).sum();
            if den > 0.0 && wins > 0.0 {
                ng[i] = wins / den;
            }
        }
        let a = ng[anchor];
        for i in 0..n {
            ng[i] /= a;
            delta = delta.max((ng[i].ln() - g[i].ln()).abs());
        }
        g = ng;
        if delta < 1e-10 {
            break;
        }
    }
    let k = 400.0 / std::f64::consts::LN_10;
    let elo: Vec<f64> = g.iter().map(|x| 1000.0 + k * x.ln()).collect();
    // Fisher information in log-strength units, anchor removed
    let idx: Vec<usize> = (0..n).filter(|&i| i != anchor).collect();
    let m = idx.len();
    let mut h = vec![vec![0.0f64; m]; m];
    for (a, &i) in idx.iter().enumerate() {
        for j in 0..n {
            if j == i || w[i][j].1 == 0.0 {
                continue;
            }
            let p = g[i] / (g[i] + g[j]);
            let v = w[i][j].1 * p * (1.0 - p);
            h[a][a] += v;
            if let Some(b) = idx.iter().position(|&x| x == j) {
                h[a][b] -= v;
            }
        }
    }
    let inv = invert(h);
    let mut se = vec![0.0; n];
    for (a, &i) in idx.iter().enumerate() {
        se[i] = k * inv.as_ref().map(|v| v[a][a].max(0.0).sqrt()).unwrap_or(f64::NAN);
    }
    (elo, se)
}

fn invert(mut a: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut inv: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for c in 0..n {
        let p = (c..n).max_by(|x, y| a[*x][c].abs().partial_cmp(&a[*y][c].abs()).unwrap())?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for j in 0..n {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for r in 0..n {
            if r != c {
                let f = a[r][c];
                if f != 0.0 {
                    for j in 0..n {
                        a[r][j] -= f * a[c][j];
                        inv[r][j] -= f * inv[c][j];
                    }
                }
            }
        }
    }
    Some(inv)
}

fn write_outputs(dir: &str, p: &[Entry], res: &[Vec<(f64, f64)>], elo: &[f64], se: &[f64]) {
    if let Ok(mut f) = std::fs::File::create(format!("{dir}/elo.csv")) {
        writeln!(f, "name,hours,training_games,elo,se,games_played,score").ok();
        for i in 0..p.len() {
            let (s, n) = res[i].iter().fold((0.0, 0.0), |a, x| (a.0 + x.0, a.1 + x.1));
            let h = if p[i].hours.is_nan() { String::new() } else { format!("{:.3}", p[i].hours) };
            writeln!(f, "{},{},{},{:.1},{:.1},{},{:.3}", p[i].name, h, p[i].games, elo[i], se[i], n, if n > 0.0 { s / n } else { 0.0 }).ok();
        }
    }
    // the chart is drawn by Python from matches.csv / index.csv (re-run it to change the plot)
    let run = std::path::Path::new(dir).parent().map(|p| p.to_string_lossy().to_string()).unwrap_or(".".into());
    if let Err(e) = crate::plot::script("plot_elo.py", &[&run]) {
        eprintln!("warning: {e}");
    }
}
