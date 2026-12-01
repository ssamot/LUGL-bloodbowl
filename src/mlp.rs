//! A small MLP on the input bits (sparse bits -> h1 clipped ReLU -> h2 clipped ReLU -> k
//! outputs), trained online with AdamW on minibatches. Used by the RL comparison: one output
//! (value), three (categorical value distribution) or several (bootstrap heads).

use crate::planes::nin;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

#[derive(Clone, Copy, PartialEq)]
pub enum Loss {
    /// squared error per output, weighted by a mask (bootstrap heads)
    Mse,
    /// cross-entropy of softmax(outputs) against a target distribution
    CrossEntropy,
}

#[inline]
fn crelu(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

#[derive(Clone)]
struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn new(n: usize) -> Adam {
        Adam { m: vec![0.0; n], v: vec![0.0; n] }
    }
}

pub struct Mlp {
    pub h1: usize,
    pub h2: usize,
    pub k: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
    // optimiser state (absent in frozen copies)
    opt: Option<Box<(Adam, Adam, Adam, Adam, Adam, Adam)>>,
    t: i32,
    g1: Vec<f32>,
}

pub struct Fwd {
    acc: Vec<f32>,
    z2: Vec<f32>,
    pub out: Vec<f32>,
}

impl Mlp {
    pub fn new(h1: usize, h2: usize, k: usize, seed: u64) -> Mlp {
        let mut rng = SmallRng::seed_from_u64(seed);
        let s2 = (1.0 / h1 as f32).sqrt();
        let s3 = 0.05;
        Mlp {
            h1,
            h2,
            k,
            w1: (0..nin() * h1).map(|_| rng.gen_range(-0.05..0.05)).collect(),
            b1: vec![0.5; h1],
            w2: (0..h2 * h1).map(|_| rng.gen_range(-s2..s2)).collect(),
            b2: vec![0.0; h2],
            w3: (0..k * h2).map(|_| rng.gen_range(-s3..s3)).collect(),
            b3: vec![0.0; k],
            opt: Some(Box::new((Adam::new(nin() * h1), Adam::new(h1), Adam::new(h2 * h1), Adam::new(h2), Adam::new(k * h2), Adam::new(k)))),
            t: 0,
            g1: vec![],
        }
    }

    /// Frozen copy of the weights (a target network).
    pub fn frozen(&self) -> Mlp {
        Mlp { h1: self.h1, h2: self.h2, k: self.k, w1: self.w1.clone(), b1: self.b1.clone(), w2: self.w2.clone(), b2: self.b2.clone(), w3: self.w3.clone(), b3: self.b3.clone(), opt: None, t: 0, g1: vec![] }
    }

    pub fn forward(&self, feats: &[crate::planes::Feat]) -> Fwd {
        let (h1, h2) = (self.h1, self.h2);
        let mut acc = self.b1.clone();
        for &i in feats {
            let row = &self.w1[i as usize * h1..(i as usize + 1) * h1];
            acc.iter_mut().zip(row).for_each(|(a, r)| *a += r);
        }
        let mut z2 = self.b2.clone();
        for q in 0..h2 {
            let row = &self.w2[q * h1..(q + 1) * h1];
            z2[q] += row.iter().zip(&acc).map(|(w, a)| w * crelu(*a)).sum::<f32>();
        }
        let mut out = self.b3.clone();
        for j in 0..self.k {
            let row = &self.w3[j * h2..(j + 1) * h2];
            out[j] += row.iter().zip(&z2).map(|(w, z)| w * crelu(*z)).sum::<f32>();
        }
        Fwd { acc, z2, out }
    }

    /// Re-initialise a layer (and its optimiser state): "head" = the output layer,
    /// "hidden" = the 32-unit layer and the output, "input" = the sparse first layer.
    pub fn reset(&mut self, which: &str, seed: u64) {
        let mut rng = SmallRng::seed_from_u64(seed);
        let (h1, h2, k) = (self.h1, self.h2, self.k);
        let opt = self.opt.as_mut();
        match which {
            "input" => {
                self.w1.iter_mut().for_each(|w| *w = rng.gen_range(-0.05..0.05));
                self.b1.iter_mut().for_each(|b| *b = 0.5);
                if let Some(o) = opt {
                    o.0 = Adam::new(self.w1.len());
                    o.1 = Adam::new(h1);
                }
            }
            "hidden" => {
                let s2 = (1.0 / h1 as f32).sqrt();
                self.w2.iter_mut().for_each(|w| *w = rng.gen_range(-s2..s2));
                self.b2.iter_mut().for_each(|b| *b = 0.0);
                self.w3.iter_mut().for_each(|w| *w = rng.gen_range(-0.05..0.05));
                self.b3.iter_mut().for_each(|b| *b = 0.0);
                if let Some(o) = opt {
                    o.2 = Adam::new(h2 * h1);
                    o.3 = Adam::new(h2);
                    o.4 = Adam::new(k * h2);
                    o.5 = Adam::new(k);
                }
            }
            _ => {
                self.w3.iter_mut().for_each(|w| *w = rng.gen_range(-0.05..0.05));
                self.b3.iter_mut().for_each(|b| *b = 0.0);
                if let Some(o) = opt {
                    o.4 = Adam::new(k * h2);
                    o.5 = Adam::new(k);
                }
            }
        }
    }

    pub fn eval(&self, feats: &[crate::planes::Feat]) -> Vec<f32> {
        self.forward(feats).out
    }

    /// One AdamW step on a minibatch of (bits, target, mask).
    pub fn step(&mut self, batch: &[(&[crate::planes::Feat], &[f32], &[f32])], loss: Loss, lr: f32, wd: f32) {
        let (h1, h2, k) = (self.h1, self.h2, self.k);
        if self.g1.len() != nin() * h1 {
            self.g1 = vec![0.0; nin() * h1];
        }
        let mut gb1 = vec![0.0f32; h1];
        let mut gw2 = vec![0.0f32; h2 * h1];
        let mut gb2 = vec![0.0f32; h2];
        let mut gw3 = vec![0.0f32; k * h2];
        let mut gb3 = vec![0.0f32; k];
        let mut touched: Vec<crate::planes::Feat> = vec![];
        let mut seen = std::collections::HashSet::new();
        for (feats, target, mask) in batch {
            let f = self.forward(feats);
            let dout: Vec<f32> = match loss {
                Loss::Mse => (0..k).map(|j| 2.0 * mask[j] * (f.out[j] - target[j])).collect(),
                Loss::CrossEntropy => {
                    let mx = f.out.iter().cloned().fold(f32::MIN, f32::max);
                    let e: Vec<f32> = f.out.iter().map(|o| (o - mx).exp()).collect();
                    let s: f32 = e.iter().sum();
                    (0..k).map(|j| e[j] / s - target[j]).collect()
                }
            };
            let a1: Vec<f32> = f.acc.iter().map(|a| crelu(*a)).collect();
            let mut d_a1 = vec![0.0f32; h1];
            for j in 0..k {
                gb3[j] += dout[j];
            }
            for q in 0..h2 {
                let a2 = crelu(f.z2[q]);
                let mut d_a2 = 0.0;
                for j in 0..k {
                    gw3[j * h2 + q] += dout[j] * a2;
                    d_a2 += dout[j] * self.w3[j * h2 + q];
                }
                if f.z2[q] > 0.0 && f.z2[q] < 1.0 {
                    gb2[q] += d_a2;
                    let row = &self.w2[q * h1..(q + 1) * h1];
                    let grow = &mut gw2[q * h1..(q + 1) * h1];
                    for r in 0..h1 {
                        grow[r] += d_a2 * a1[r];
                        d_a1[r] += d_a2 * row[r];
                    }
                }
            }
            for r in 0..h1 {
                if !(f.acc[r] > 0.0 && f.acc[r] < 1.0) {
                    d_a1[r] = 0.0;
                }
                gb1[r] += d_a1[r];
            }
            for &i in feats.iter() {
                if seen.insert(i) {
                    touched.push(i);
                }
                let g = &mut self.g1[i as usize * h1..(i as usize + 1) * h1];
                g.iter_mut().zip(&d_a1).for_each(|(x, d)| *x += d);
            }
        }
        self.t += 1;
        let n = batch.len().max(1) as f32;
        let (b1a, b2a, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let (c1, c2) = (1.0 - b1a.powi(self.t), 1.0 - b2a.powi(self.t));
        let opt = self.opt.as_mut().expect("frozen network cannot be trained");
        let upd = |p: &mut f32, g: f32, m: &mut f32, v: &mut f32, decay: bool| {
            let g = g / n;
            *m = b1a * *m + (1.0 - b1a) * g;
            *v = b2a * *v + (1.0 - b2a) * g * g;
            *p -= lr * ((*m / c1) / ((*v / c2).sqrt() + eps) + if decay { wd * *p } else { 0.0 });
        };
        for &i in &touched {
            let base = i as usize * h1;
            for q in 0..h1 {
                upd(&mut self.w1[base + q], self.g1[base + q], &mut opt.0.m[base + q], &mut opt.0.v[base + q], true);
                self.g1[base + q] = 0.0;
            }
        }
        for q in 0..h1 {
            upd(&mut self.b1[q], gb1[q], &mut opt.1.m[q], &mut opt.1.v[q], false);
        }
        for q in 0..h2 * h1 {
            upd(&mut self.w2[q], gw2[q], &mut opt.2.m[q], &mut opt.2.v[q], true);
        }
        for q in 0..h2 {
            upd(&mut self.b2[q], gb2[q], &mut opt.3.m[q], &mut opt.3.v[q], false);
        }
        for q in 0..k * h2 {
            upd(&mut self.w3[q], gw3[q], &mut opt.4.m[q], &mut opt.4.v[q], true);
        }
        for q in 0..k {
            upd(&mut self.b3[q], gb3[q], &mut opt.5.m[q], &mut opt.5.v[q], false);
        }
    }
}
