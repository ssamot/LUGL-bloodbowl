//! Elo ratings for bots and training snapshots.

use std::collections::{BTreeMap, BTreeSet};

pub struct Elo {
    pub ratings: BTreeMap<String, f64>,
    pub games: BTreeMap<String, u32>,
    pub anchors: BTreeSet<String>,
    pub k: f64,
}

impl Elo {
    pub fn new(k: f64) -> Self {
        Elo { ratings: BTreeMap::new(), games: BTreeMap::new(), anchors: BTreeSet::new(), k }
    }
    /// Add a player; anchors keep a fixed rating so the scale doesn't drift.
    pub fn add(&mut self, name: &str, rating: f64, anchor: bool) {
        self.ratings.entry(name.to_string()).or_insert(rating);
        if anchor {
            self.anchors.insert(name.to_string());
        }
    }
    pub fn get(&self, name: &str) -> f64 {
        *self.ratings.get(name).unwrap_or(&1000.0)
    }
    pub fn expected(ra: f64, rb: f64) -> f64 {
        1.0 / (1.0 + 10f64.powf((rb - ra) / 400.0))
    }
    /// score_a: 1 win, 0.5 draw, 0 loss.
    pub fn update(&mut self, a: &str, b: &str, score_a: f64) {
        let (ra, rb) = (self.get(a), self.get(b));
        let ea = Self::expected(ra, rb);
        // New players move faster until they have some games.
        let ka = if self.games.get(a).copied().unwrap_or(0) < 30 { self.k * 1.5 } else { self.k };
        let kb = if self.games.get(b).copied().unwrap_or(0) < 30 { self.k * 1.5 } else { self.k };
        if !self.anchors.contains(a) {
            self.ratings.insert(a.to_string(), ra + ka * (score_a - ea));
        }
        if !self.anchors.contains(b) {
            self.ratings.insert(b.to_string(), rb + kb * ((1.0 - score_a) - (1.0 - ea)));
        }
        *self.games.entry(a.to_string()).or_default() += 1;
        *self.games.entry(b.to_string()).or_default() += 1;
    }
    pub fn leaderboard(&self) -> Vec<(String, f64, u32)> {
        let mut v: Vec<_> =
            self.ratings.iter().map(|(n, r)| (n.clone(), *r, self.games.get(n).copied().unwrap_or(0))).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        v
    }
}
