//! The continuous JAX learner (gpu/learner.py) as seen from train-auto: start it, stream samples
//! to it (a background thread writes them to its stdin; if it falls behind, batches are dropped
//! rather than stalling play), and pick up the weights it publishes.

use crate::net::Net;
use crate::planes::nin;
use serde::Deserialize;
use std::io::{BufRead, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::thread::JoinHandle;

/// The project's Python (.venv if there is one).
pub fn default_python() -> String {
    if std::path::Path::new(".venv/bin/python").exists() { ".venv/bin/python".into() } else { "python3".into() }
}

#[derive(Clone)]
pub struct LearnerCfg {
    pub python: String,
    pub script: String,
    pub dir: String,
    pub batch: usize,
    pub buffer: usize,
    pub publish_secs: f32,
    /// dsets or dspairs (gpu/learner.py --arch; src/dsets.rs)
    pub arch: String,
    pub width: usize,
    /// dsets: most players on the pitch at once (both teams)
    pub nmax: usize,
    /// dspairs: pair radius (99 = every pair)
    pub pair_radius: i32,
    /// dspairs: width of the pair network psi
    pub pair_width: usize,
    pub lr: f32,
    pub wd: f32,
    pub seed: u64,
}

#[derive(Deserialize, Default, Clone)]
pub struct Status {
    pub publish: u64,
    pub steps: u64,
    pub received: u64,
    pub buffer: u64,
    pub e2: f32,
    pub resets: u64,
    pub device: String,
    pub steps_per_sec: f32,
    #[serde(default)]
    pub r#final: bool,
}

pub struct Learner {
    child: Child,
    tx: Option<SyncSender<Vec<u8>>>,
    sender: Option<JoinHandle<()>>,
    dir: String,
    last: u64,
    pub e2: f32,
    pub dropped: u64,
    pub device: String,
}

/// One stdin message: b"BBBAT02\0", n, total bits, offsets, bits (u32), targets, weights / mean_w.
pub fn encode(items: &[(&[crate::planes::Feat], f32, f32)], mean_w: f32) -> Vec<u8> {
    let nb: usize = items.iter().map(|x| x.0.len()).sum();
    let mut b = Vec::with_capacity(24 + 8 * (items.len() + 1) + 4 * nb + 8 * items.len());
    b.extend_from_slice(b"BBBAT02\0");
    b.extend_from_slice(&(items.len() as u64).to_le_bytes());
    b.extend_from_slice(&(nb as u64).to_le_bytes());
    let mut o = 0u64;
    b.extend_from_slice(&o.to_le_bytes());
    for x in items {
        o += x.0.len() as u64;
        b.extend_from_slice(&o.to_le_bytes());
    }
    for x in items {
        for v in x.0 {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    for x in items {
        b.extend_from_slice(&x.1.to_le_bytes());
    }
    let mw = mean_w.max(1e-12);
    for x in items {
        b.extend_from_slice(&(x.2 / mw).to_le_bytes());
    }
    b
}

impl Learner {
    pub fn start(cfg: &LearnerCfg, init: &Net) -> Result<Learner, String> {
        std::fs::create_dir_all(&cfg.dir).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(format!("{}/status.json", cfg.dir));
        let mut cmd = Command::new(&cfg.python);
        cmd.arg(&cfg.script).args(["--out-dir", &cfg.dir]);
        let g = crate::dsets::Geo::current();
        cmd.args(["--arch", &cfg.arch, "--width", &cfg.width.to_string(), "--nin", &nin().to_string()])
            .args(["--geo", &format!("{},{},{},{},{},{}", g.w, g.h, g.side, g.o_tz, g.o_fl, g.np), "--nmax", &cfg.nmax.to_string(), "--pair-radius", &cfg.pair_radius.to_string(), "--pair-width", &cfg.pair_width.to_string()]);
        // a start model (--init / resume) continues training
        if init.trained() {
            let p = format!("{}/init.net", cfg.dir);
            init.save(&p)?;
            cmd.args(["--init", &p]);
        }
        cmd.args(["--batch", &cfg.batch.to_string(), "--buffer", &cfg.buffer.to_string(), "--kmax", if crate::game::rules().bb2025 { "1024" } else { "512" }])
            .args(["--publish-secs", &cfg.publish_secs.to_string(), "--lr", &cfg.lr.to_string(), "--wd", &cfg.wd.to_string()])
            .args(["--seed", &cfg.seed.to_string()]);
        let err = std::fs::File::create(format!("{}/learner.err", cfg.dir)).map_err(|e| e.to_string())?;
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(err).spawn().map_err(|e| format!("cannot run {}: {e} (make setup creates the Python environment; or --python P)", cfg.python))?;
        // first line: {"learner": "started", "device": ...}
        let mut out = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        out.read_line(&mut line).map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            let msg = std::fs::read_to_string(format!("{}/learner.err", cfg.dir)).unwrap_or_default();
            return Err(format!("the learner did not start: {}", msg.lines().rev().take(4).collect::<Vec<_>>().join(" | ")));
        }
        let device = line.split("\"device\": \"").nth(1).and_then(|s| s.split('"').next()).unwrap_or("?").to_string();
        let dir = cfg.dir.clone();
        std::thread::spawn(move || {
            let mut log = std::fs::File::create(format!("{dir}/learner.log")).ok();
            for l in out.lines().map_while(Result::ok) {
                if let Some(f) = log.as_mut() {
                    let _ = writeln!(f, "{l}");
                }
            }
        });
        let (tx, rx) = sync_channel::<Vec<u8>>(4);
        let mut stdin = child.stdin.take().unwrap();
        let sender = std::thread::spawn(move || {
            for msg in rx {
                if stdin.write_all(&msg).is_err() {
                    return;
                }
                let _ = stdin.flush();
            }
            let _ = stdin.write_all(b"BBEND01\0");
            let _ = stdin.flush();
        });
        Ok(Learner { child, tx: Some(tx), sender: Some(sender), dir: cfg.dir.clone(), last: 0, e2: 1.0, dropped: 0, device })
    }

    pub fn send(&mut self, msg: Vec<u8>) {
        if let Some(tx) = &self.tx {
            match tx.try_send(msg) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => self.dropped += 1,
                Err(TrySendError::Disconnected(_)) => {}
            }
        }
    }

    /// Stop (`true`) or restart (`false`) training steps; queued behind any batches in flight.
    pub fn pause(&self, on: bool) {
        if let Some(tx) = &self.tx {
            tx.send(if on { b"BBPAUSE\0".to_vec() } else { b"BBRESUM\0".to_vec() }).ok();
        }
    }

    fn status(&self) -> Option<Status> {
        let s = std::fs::read_to_string(format!("{}/status.json", self.dir)).ok()?;
        serde_json::from_str(&s).ok()
    }

    /// A newly published network, if any.
    pub fn poll(&mut self) -> Option<(Net, Status)> {
        let st = self.status()?;
        if st.publish <= self.last {
            return None;
        }
        let net = Net::load(&format!("{}/latest.net", self.dir)).ok()?;
        self.last = st.publish;
        if st.e2 > 0.0 {
            self.e2 = st.e2;
        }
        Some((net, st))
    }

    /// `Some(reason)` if the learner process has exited (it never does on its own): its exit
    /// status and the end of learner.err. Exit without a message is usually the OOM killer:
    /// the replay buffer takes about 4 x --learn-buffer x kmax bytes (kmax 512, BB2025 1024).
    pub fn died(&mut self) -> Option<String> {
        let st = self.child.try_wait().ok()??;
        let err = std::fs::read_to_string(format!("{}/learner.err", self.dir)).unwrap_or_default();
        let tail: Vec<&str> = err.lines().rev().take(4).collect();
        Some(if tail.is_empty() {
            format!("{st}, no error message (out of memory? try a smaller --learn-buffer)")
        } else {
            format!("{st}: {}", tail.into_iter().rev().collect::<Vec<_>>().join(" | "))
        })
    }

    /// Stop the learner and return its final weights.
    pub fn finish(mut self) -> Option<Net> {
        drop(self.tx.take());
        if let Some(h) = self.sender.take() {
            let _ = h.join();
        }
        let _ = self.child.wait();
        let st = self.status()?;
        if st.publish == 0 {
            return None;
        }
        Net::load(&format!("{}/latest.net", self.dir)).ok()
    }
}
