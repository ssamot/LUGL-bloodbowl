//! Exact solver for the mini game: memoised expectimax over every legal action with exact dice
//! outcomes, worst-case opponent (zero-sum, value always from the side to move).
//! The game is finite and acyclic (the turn counter only increases), so this terminates.

use crate::actions::{all_actions, legal_actions, Cand};
use crate::game::GameState;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};

/// Description of the game settings a solution belongs to (pitch, turns, rosters).
pub fn config_tag(teams: &[crate::roster::TeamDef; 2]) -> String {
    let r = crate::game::rules();
    let roster = |t: &crate::roster::TeamDef| t.players.iter().map(|p| p.position.clone()).collect::<Vec<_>>().join("+") + &format!("/rr{}", t.rerolls);
    let kv = if crate::game::KEY_V1.load(std::sync::atomic::Ordering::Relaxed) { 1 } else { 2 };
    let sym = if crate::game::sym_on() { " sym=mirror" } else { "" };
    format!("key=v{kv}{sym} {}x{} turns={} halves={} injuries={} mini={} home={} away={}", r.w, r.h, r.turns, r.halves, r.injuries, r.mini, roster(&teams[0]), roster(&teams[1]))
}

/// Hasher for keys that are already hashes (position keys) or small packed integers:
/// one multiply-xorshift round instead of SipHash.
#[derive(Default, Clone, Copy)]
pub struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        let h = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 29);
    }
    #[inline]
    fn write_u128(&mut self, x: u128) {
        self.write_u64(x as u64);
        self.write_u64((x >> 64) as u64);
    }
}

pub type KeyMap<V> = HashMap<u128, V, std::hash::BuildHasherDefault<KeyHasher>>;

/// 128-bit hash of a position's exact key (two independent 64-bit hashes).
pub fn hkey(gs: &GameState) -> u128 {
    let k = gs.canon_key();
    let mut a = std::collections::hash_map::DefaultHasher::new();
    0u8.hash(&mut a);
    k.hash(&mut a);
    let mut b = std::collections::hash_map::DefaultHasher::new();
    1u8.hash(&mut b);
    k.hash(&mut b);
    ((a.finish() as u128) << 64) | b.finish() as u128
}

pub struct Solver {
    pub memo: HashMap<u64, f32>,
    pub eps: f64,
    /// Use the pruned action list (the full-game agent's) instead of every legal action.
    pub pruned: bool,
    /// Optional live counter for progress display.
    pub progress: Option<indicatif::ProgressBar>,
    /// Stop expanding new positions after this many (for benchmarks); values are then partial.
    pub limit: usize,
    pub rate: crate::ui::Rate,
    /// Positions solved per team-turn index (0 = first team-turn of the half).
    pub per_turn: Vec<usize>,
}

impl Solver {
    pub fn new(eps: f64) -> Self {
        Solver { memo: HashMap::new(), eps, pruned: false, progress: None, limit: usize::MAX, rate: crate::ui::Rate::new(), per_turn: vec![] }
    }

    /// Reserve room for `n` positions up front (avoids the memory spike of the table doubling).
    pub fn reserve(&mut self, n: usize) {
        self.memo.reserve(n);
    }

    /// Exact value of a (non-terminal) position for the side to move.
    pub fn value(&mut self, gs: &GameState) -> f32 {
        let k = hkey(gs) as u64;
        if let Some(v) = self.memo.get(&k) {
            return *v;
        }
        if self.memo.len() >= self.limit {
            return 0.0;
        }
        let c = gs.canonical();
        let (_, q) = self.q_all(&c);
        let v = q.iter().cloned().fold(f32::MIN, f32::max);
        self.memo.insert(k, v);
        let t = gs.turn_in_half as usize;
        if self.per_turn.len() <= t {
            self.per_turn.resize(t + 1, 0);
        }
        self.per_turn[t] += 1;
        let n = self.memo.len();
        if let Some(pb) = &self.progress {
            if n % 10_000 == 0 {
                pb.set_position(n as u64);
                if !crate::ui::is_tty() && n % 1_000_000 == 0 {
                    eprintln!("  solve: {}", self.rate.line(n, "positions"));
                }
            }
        }
        v
    }

    pub fn save(&self, path: &str, tag: &str) -> std::io::Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        let tag = format!("{tag} eps={} pruned={}", self.eps, self.pruned);
        f.write_all(b"BBSOL1\0\0")?;
        f.write_all(&(tag.len() as u32).to_le_bytes())?;
        f.write_all(tag.as_bytes())?;
        f.write_all(&(self.memo.len() as u64).to_le_bytes())?;
        for (k, v) in &self.memo {
            f.write_all(&k.to_le_bytes())?;
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// Load a saved solution; refuses one made with different settings.
    pub fn load(path: &str, eps: f64, pruned: bool, tag: &str) -> Result<Self, String> {
        let mut buf = vec![];
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut buf)).map_err(|e| format!("{path}: {e}"))?;
        if buf.len() < 12 || &buf[..8] != b"BBSOL1\0\0" {
            return Err(format!("{path}: not a solution file"));
        }
        let tl = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let have = String::from_utf8_lossy(&buf[12..12 + tl]).to_string();
        let want = format!("{tag} eps={eps} pruned={pruned}");
        if have != want {
            return Err(format!("{path} was solved with different settings:\n  file:    {have}\n  current: {want}"));
        }
        let base = 12 + tl;
        let n = u64::from_le_bytes(buf[base..base + 8].try_into().unwrap()) as usize;
        let mut memo = HashMap::with_capacity(n);
        for i in 0..n {
            let o = base + 8 + i * 12;
            let k = u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
            let v = f32::from_le_bytes(buf[o + 8..o + 12].try_into().unwrap());
            memo.insert(k, v);
        }
        Ok(Solver { memo, eps, pruned, progress: None, limit: usize::MAX, rate: crate::ui::Rate::new(), per_turn: vec![] })
    }

    /// Exact Q-value of every legal action for the side to move.
    pub fn q_all(&mut self, gs: &GameState) -> (Vec<Cand>, Vec<f32>) {
        let m = gs.active;
        let cands = if self.pruned { legal_actions(gs) } else { all_actions(gs) };
        let mut q = Vec::with_capacity(cands.len());
        for c in &cands {
            let mut v = 0.0f32;
            for (s, p) in gs.outcomes(&c.action, self.eps, 4096) {
                let x = if s.game_over {
                    (s.teams[m].score - s.teams[1 - m].score) as f32
                } else {
                    let child = self.value(&s);
                    if s.active == m { child } else { -child }
                };
                v += p as f32 * x;
            }
            q.push(v);
        }
        (cands, q)
    }
}
