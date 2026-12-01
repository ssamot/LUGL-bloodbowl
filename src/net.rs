//! The value network as the engine sees it: Deep Sets with exact geometry, with or without pair
//! terms (src/dsets.rs), trained by the continuous JAX learner (gpu/learner.py) and loaded from
//! its files. Before the learner's first publish the network is "untrained" and worth 0 (the
//! value of a position is then its touchdown difference alone).
//!
//! File format (written by gpu/learner.py): "BBDEEP1\0", u32 header length, a JSON header
//! (arch "dsets" or "dspairs", nin, width, geo, nmax, dp, pr, arrays), then the f32 arrays in the
//! header's order.

use crate::dsets::DSets;
use crate::planes::{nin, Feat};
use std::sync::Arc;

const UNTRAINED: &[u8] = b"BBUNTRN\0";

#[derive(Clone)]
pub struct Net {
    /// None: untrained (value 0)
    pub ds: Option<Arc<DSets>>,
    /// the file's bytes (checkpoints are written back unchanged)
    bytes: Arc<Vec<u8>>,
}

impl Net {
    pub fn untrained() -> Net {
        Net { ds: None, bytes: Arc::new(vec![]) }
    }

    /// Random weights (benchmarks and tests; it cannot be saved as a model).
    pub fn random(width: usize, dp: usize, pair_radius: i32, seed: u64) -> Net {
        Net { ds: Some(Arc::new(DSets::new_pairs(width, dp, pair_radius, seed))), bytes: Arc::new(vec![]) }
    }

    pub fn trained(&self) -> bool {
        self.ds.is_some()
    }

    pub fn load(path: &str) -> Result<Net, String> {
        let buf = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_bytes(buf).map_err(|e| format!("{path}: {e}"))
    }

    pub fn from_bytes(buf: Vec<u8>) -> Result<Net, String> {
        if buf == UNTRAINED {
            return Ok(Net::untrained());
        }
        if buf.len() < 12 || &buf[..8] != b"BBDEEP1\0" {
            return Err("not a model file".into());
        }
        let hl = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let head: serde_json::Value = serde_json::from_slice(&buf[12..12 + hl]).map_err(|e| format!("bad header: {e}"))?;
        let n_in = head["nin"].as_u64().unwrap_or(0) as usize;
        if n_in != nin() {
            return Err(format!("model has {n_in} inputs, this build expects {} (another ruleset?)", nin()));
        }
        let mut o = 12 + hl;
        let mut arrays = std::collections::HashMap::new();
        for a in head["arrays"].as_array().ok_or("no arrays")? {
            let name = a[0].as_str().ok_or("bad array name")?.to_string();
            let n = a[1].as_u64().ok_or("bad array length")? as usize;
            if o + 4 * n > buf.len() {
                return Err("file too short".into());
            }
            let v: Vec<f32> = (0..n).map(|k| f32::from_le_bytes(buf[o + 4 * k..o + 4 * k + 4].try_into().unwrap())).collect();
            o += 4 * n;
            arrays.insert(name, v);
        }
        let mut take = |k: &str| arrays.remove(k).ok_or(format!("missing array {k}"));
        let width = head["width"].as_u64().unwrap_or(0) as usize;
        let arch = head["arch"].as_str().unwrap_or("");
        if arch != "dsets" && arch != "dspairs" {
            return Err(format!("unknown model arch '{arch}' (only dsets / dspairs)"));
        }
        let g = head["geo"].as_array().ok_or("no geo")?;
        let u = |i: usize| g.get(i).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let geo = crate::dsets::Geo { w: u(0), h: u(1), side: u(2), o_tz: u(3), o_fl: u(4), np: u(5) };
        let dp = if arch == "dspairs" { head["dp"].as_u64().ok_or("dspairs: no dp")? as usize } else { 0 };
        let mut names: Vec<&str> = crate::dsets::NAMES.to_vec();
        if dp > 0 {
            names.extend(crate::dsets::PAIR_NAMES);
        }
        let p = names.iter().map(|k| take(k)).collect::<Result<Vec<_>, _>>()?;
        let pr = head["pr"].as_i64().unwrap_or(crate::dsets::PAIR_R as i64) as i32;
        let ds = DSets::from_arrays(geo, width, dp, pr, p)?;
        Ok(Net { ds: Some(Arc::new(ds)), bytes: Arc::new(buf) })
    }

    /// Network value of a position (from its side to move, excluding the touchdown difference).
    #[inline]
    pub fn eval(&self, f: &[Feat]) -> f32 {
        match &self.ds {
            Some(d) => d.eval(f),
            None => 0.0,
        }
    }

    /// The same value straight from a game state seen from team `p` (no input bits; self-play).
    pub fn eval_state(&self, gs: &crate::game::GameState, p: usize) -> f32 {
        match &self.ds {
            Some(d) => d.eval_state(gs, p),
            None => 0.0,
        }
    }

    /// Write the model file (an untrained network is a small marker file, so checkpoint 0 loads).
    pub fn save(&self, path: &str) -> Result<(), String> {
        let bytes: &[u8] = if self.bytes.is_empty() { UNTRAINED } else { &self.bytes };
        if let Some(dir) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(dir).ok();
        }
        std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
    }

    pub fn describe(&self) -> String {
        match &self.ds {
            Some(d) => d.describe(),
            None => "untrained".into(),
        }
    }
}
