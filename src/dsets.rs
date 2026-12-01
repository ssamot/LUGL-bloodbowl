//! Deep Sets value function with exact geometry and (optionally) pair terms.
//!
//! A position is a set of players plus a game vector, seen from one side:
//!   player = side (0 own, 1 opponent), status one-hot (standing / prone / stunned), the
//!            player's attribute planes (can act, stat thresholds, skills, conditions), tackle
//!            zones on its square (own >= 1..3, opponent >= 1..3), carrier, x / (w-1),
//!            y / (h-1), sideline distance, offset to the ball (dx, dy, Chebyshev, known),
//!            one-hot x, one-hot y, one-hot ball offset dx and dy (clipped to +-3)
//!   game   = the 64 game-level bits, loose-ball flag and position
//! V = rho( own sum, opponent sum, own max, opponent max of phi(player),
//!          the same four pools of psi(pair) for ordered pairs within `pr` squares, game ),
//! phi = relu(W2 relu(W1 x + b1) + b2), psi likewise on [phi_i, phi_j, offset], rho = 2 ReLU
//! layers then linear. gpu/learner.py trains it and mirrors the decoder (check: `make ds-check`).
//!
//! Speed (self-play values every dice outcome of every action, ~300-1,200 positions a decision):
//! - players come straight from the game state (`state_keys`) as compact exact keys (`PKey`);
//!   the input bits are only built for positions that go to the learner;
//! - phi depends on the player alone and psi on the two players and their offset, so both are
//!   cached per thread in direct-mapped tables (`Flat`); a player's vector is built only on a miss;
//! - psi's first layer is split: W1 [phi_i, phi_j, e] + b = A phi_i + B phi_j + (C e + b), with
//!   A phi and B phi stored next to phi in the player cache and C e + b tabulated per offset, so
//!   a pair costs dp additions plus psi's second layer.
//! Not worth it (measured): reusing the parent position's rows (only 13% of a child's players are
//! unchanged: the ball offset is in every player, and 60% of children change the side to move),
//! and batching rho over the children (its weights stay in cache anyway).

use crate::game::NSQ;
use crate::planes::{lay, n_planes, Feat};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

pub const NG: usize = 64 + 3;

/// Geometry of the decoder: pitch and plane layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geo {
    pub w: usize,
    pub h: usize,
    pub side: usize,
    pub o_tz: usize,
    pub o_fl: usize,
    pub np: usize,
}

impl Geo {
    pub fn current() -> Geo {
        let l = lay();
        let g = Geo { w: crate::game::w() as usize, h: crate::game::h() as usize, side: l.side, o_tz: l.o_tz, o_fl: l.o_fl, np: n_planes() };
        assert!(g.nattr() <= 256 && g.w <= 32 && g.h <= 16, "player keys hold 256 attribute bits and a 32 x 16 pitch: {g:?}");
        g
    }
    pub fn nattr(&self) -> usize {
        (self.o_tz - 3) + (self.side - self.o_fl)
    }
    pub fn din(&self) -> usize {
        1 + 3 + self.nattr() + 6 + 1 + 3 + 4 + self.w + self.h + 14
    }
}

/// A player's attribute bits (BB2016 has 36, BB2025 130; room for 256, checked in `Geo::current`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Attr(pub [u64; 4]);

impl Attr {
    #[inline]
    fn set(&mut self, b: usize) {
        self.0[b >> 6] |= 1 << (b & 63);
    }
}

/// One player as the network sees it, compact and exact: everything its input vector holds.
/// `packed`: rel 1 | status 2 | tackle zones 6 | carrier 1 | x 5 | y 4 | ball known 1 |
/// ball dx + 32 6 | ball dy + 32 6. The vector (`fill`) is built only when φ is not cached.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PKey {
    pub attr: Attr,
    pub packed: u64,
}

impl PKey {
    #[inline]
    fn new(rel: u8, st: u8, tz: u8, carrier: bool, x: usize, y: usize, ball: Option<(usize, usize)>, attr: Attr) -> PKey {
        let mut p = rel as u64 | (st as u64) << 1 | (tz as u64) << 3 | (carrier as u64) << 9 | (x as u64) << 10 | (y as u64) << 15;
        if let Some((bx, by)) = ball {
            let (dx, dy) = (bx as i64 - x as i64, by as i64 - y as i64);
            p |= 1 << 19 | ((dx + 32) as u64) << 20 | ((dy + 32) as u64) << 26;
        }
        PKey { attr, packed: p }
    }
    #[inline]
    pub fn rel(&self) -> usize {
        (self.packed & 1) as usize
    }
    #[inline]
    pub fn xy(&self) -> (i32, i32) {
        ((self.packed >> 10 & 31) as i32, (self.packed >> 15 & 15) as i32)
    }
    /// 64-bit hash (the cache key).
    #[inline]
    fn hash(&self) -> u64 {
        let m = |h: u64, v: u64| (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        let a = &self.attr.0;
        let h = m(m(m(m(m(0x243F_6A88_85A3_08D3, a[0]), a[1]), a[2]), a[3]), self.packed);
        h ^ h >> 31
    }
}

/// The player vector of `k` (din values) into `v` (zeroed here).
pub fn fill(geo: &Geo, k: &PKey, v: &mut [f32]) {
    let (w, h) = (geo.w, geo.h);
    let na = geo.nattr();
    v.iter_mut().for_each(|x| *x = 0.0);
    let p = k.packed;
    let r = (p & 1) as usize;
    let st = (p >> 1 & 3) as usize;
    let tz = (p >> 3 & 63) as u8;
    let (x, y) = ((p >> 10 & 31) as usize, (p >> 15 & 15) as usize);
    v[0] = r as f32;
    v[1 + st] = 1.0;
    for (wi, &word) in k.attr.0.iter().enumerate() {
        let mut a = word;
        while a != 0 {
            let b = wi * 64 + a.trailing_zeros() as usize;
            if b < na {
                v[4 + b] = 1.0;
            }
            a &= a - 1;
        }
    }
    let mut o = 4 + na;
    for t in 0..6 {
        v[o + t] = (tz >> t & 1) as f32;
    }
    o += 6;
    v[o] = (p >> 9 & 1) as f32;
    o += 1;
    let (wm, hm) = ((w - 1).max(1) as f32, (h - 1).max(1) as f32);
    v[o] = x as f32 / wm;
    v[o + 1] = y as f32 / hm;
    v[o + 2] = y.min(h - 1 - y) as f32 / ((h - 1) as f32 / 2.0).max(1.0);
    o += 3;
    if p >> 19 & 1 == 1 {
        let (dx, dy) = ((p >> 20 & 63) as i32 - 32, (p >> 26 & 63) as i32 - 32);
        v[o] = dx as f32 / wm;
        v[o + 1] = dy as f32 / hm;
        v[o + 2] = dx.abs().max(dy.abs()) as f32 / wm;
        v[o + 3] = 1.0;
        v[o + 4 + w + h + (dx.clamp(-3, 3) + 3) as usize] = 1.0;
        v[o + 4 + w + h + 7 + (dy.clamp(-3, 3) + 3) as usize] = 1.0;
    }
    o += 4;
    v[o + x] = 1.0;
    v[o + w + y] = 1.0;
}

/// Players (in square order) and the game vector of a position given as input bits.
pub fn decode_keys(geo: &Geo, f: &[Feat], keys: &mut Vec<PKey>, glob: &mut [f32; NG]) {
    let (w, h, side) = (geo.w, geo.h, geo.side);
    let s_n = w * h;
    #[derive(Clone, Copy, Default)]
    struct Sq {
        occ: Option<(u8, u8)>,
        attr: [Attr; 2],
        tz: u8,
        carrier: bool,
    }
    let mut sq = vec![Sq::default(); s_n];
    let mut ball: Option<(usize, usize, bool)> = None; // x, y, loose
    glob.iter_mut().for_each(|v| *v = 0.0);
    let nsp = geo.np * NSQ;
    // attribute plane -> bit index
    let abit = |within: usize| -> Option<usize> {
        if (3..geo.o_tz).contains(&within) {
            Some(within - 3)
        } else if (geo.o_fl..side).contains(&within) {
            Some(geo.o_tz - 3 + within - geo.o_fl)
        } else {
            None
        }
    };
    for &i in f {
        let i = i as usize;
        if i >= nsp {
            if i - nsp < 64 {
                glob[i - nsp] = 1.0;
            }
            continue;
        }
        let (pl, s) = (i / NSQ, i % NSQ);
        let (x, y) = (s % 26, s / 26);
        if x >= w || y >= h {
            continue;
        }
        let k = y * w + x;
        if pl < 2 * side {
            let (r, within) = (pl / side, pl % side);
            if within < 3 {
                sq[k].occ = Some((r as u8, within as u8));
            } else if (geo.o_tz..geo.o_tz + 3).contains(&within) {
                sq[k].tz |= 1 << (r * 3 + within - geo.o_tz);
            } else if let Some(b) = abit(within) {
                sq[k].attr[r].set(b);
            }
        } else if pl == 2 * side {
            ball = Some((x, y, true));
        } else if pl == 2 * side + 1 {
            sq[k].carrier = true;
            if ball.is_none() {
                ball = Some((x, y, false));
            }
        }
    }
    if let Some((bx, by, true)) = ball {
        glob[64] = 1.0;
        glob[65] = bx as f32 / (w - 1).max(1) as f32;
        glob[66] = by as f32 / (h - 1).max(1) as f32;
    }
    keys.clear();
    for k in 0..s_n {
        let Some((r, st)) = sq[k].occ else { continue };
        keys.push(PKey::new(r, st, sq[k].tz, sq[k].carrier, k % w, k / w, ball.map(|b| (b.0, b.1)), sq[k].attr[r as usize]));
    }
}

/// The same players and game vector straight from the game state, seen from team `p`, without
/// building the input bits (self-play's leaves). Gives exactly what `decode_keys(planes(gs, p))`
/// gives (test: `state_keys_match_decoded_bits`).
pub fn state_keys(gs: &crate::game::GameState, p: usize, keys: &mut Vec<PKey>, glob: &mut [f32; NG]) {
    use crate::game::{flag, Ball, Status, DIRS};
    let l = lay();
    let (w, h) = (crate::game::w() as usize, crate::game::h() as usize);
    let flip = p == 1;
    let fx = |x: i32| if flip { w as i32 - 1 - x } else { x } as usize;
    glob.iter_mut().for_each(|v| *v = 0.0);
    crate::planes::game_bits(gs, p, &mut |i| {
        if i < 64 {
            glob[i] = 1.0
        }
    });
    // tackle-zone counts per square (own, opponent), as planes_split counts them
    let mut tz = [[0u8; NSQ]; 2];
    for pl in &gs.players {
        let Some(pos) = pl.pos else { continue };
        if pl.status != Status::Standing || pl.flags & flag::DISTRACTED != 0 {
            continue;
        }
        let rel = (pl.team != p) as usize;
        for d in DIRS {
            let q = pos.add(d);
            if q.on_pitch() {
                tz[rel][q.y as usize * 26 + fx(q.x)] += 1;
            }
        }
    }
    let mut ball: Option<(usize, usize)> = None;
    let mut carrier = usize::MAX;
    match gs.ball {
        Ball::Loose(b) => {
            ball = Some((fx(b.x), b.y as usize));
            glob[64] = 1.0;
            glob[65] = fx(b.x) as f32 / (w - 1).max(1) as f32;
            glob[66] = b.y as f32 / (h - 1).max(1) as f32;
        }
        Ball::Held(c) => {
            if let Some(q) = gs.players[c].pos {
                ball = Some((fx(q.x), q.y as usize));
                carrier = c;
            }
        }
        Ball::Out => {}
    }
    keys.clear();
    for (id, pl) in gs.players.iter().enumerate() {
        let Some(pos) = pl.pos else { continue };
        let (x, y) = (fx(pos.x), pos.y as usize);
        if x >= w || y >= h {
            continue;
        }
        let rel = (pl.team != p) as usize;
        let st: u8 = match pl.status {
            Status::Standing => 0,
            Status::Prone => 1,
            _ => 2,
        };
        // attribute bits, exactly as the planes set them (stats clamped as in planes::token)
        let mut attr = Attr::default();
        let c = |v: i32| v.clamp(0, 15);
        let canact = pl.team == gs.active && !pl.activated && matches!(pl.status, Status::Standing | Status::Prone);
        crate::planes::player_bits(rel, 0, st, canact, [c(pl.ma), c(pl.st), c(pl.ag), c(pl.av), c(pl.pa)], pl.skills, &mut |plane, _| {
            let within = plane - rel * l.side;
            if within >= 3 {
                attr.set(within - 3);
            }
        });
        for k in 0..l.n_flags {
            if pl.flags & (1 << k) != 0 {
                attr.set(l.o_tz - 3 + k);
            }
        }
        let s = y * 26 + x;
        let mut t = 0u8;
        for r in 0..2 {
            for k in 0..3u8 {
                if tz[r][s] > k {
                    t |= 1 << (r * 3 + k as usize);
                }
            }
        }
        keys.push(PKey::new(rel as u8, st, t, id == carrier, x, y, ball, attr));
    }
    keys.sort_unstable_by_key(|k| {
        let (x, y) = k.xy();
        y * 26 + x
    });
}

/// Decode bits into player vectors (n x din, appended to `xs`), their sides, and the game vector.
pub fn decode(geo: &Geo, f: &[Feat], xs: &mut Vec<f32>, rel: &mut Vec<u8>, glob: &mut [f32; NG]) -> usize {
    let mut keys = vec![];
    decode_keys(geo, f, &mut keys, glob);
    let din = geo.din();
    for k in &keys {
        let base = xs.len();
        xs.resize(base + din, 0.0);
        fill(geo, k, &mut xs[base..]);
        rel.push(k.rel() as u8);
    }
    keys.len()
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub struct DSets {
    pub geo: Geo,
    pub d: usize,
    /// pair-term width (0: none)
    pub dp: usize,
    /// pair radius
    pub pr: i32,
    pub p: Vec<Vec<f32>>, // phi1_w, phi1_b, phi2_w, phi2_b, rho1_w, rho1_b, rho2_w, rho2_b, rho3_w, rho3_b (+ psi1_w, psi1_b, psi2_w, psi2_b)
    /// psi's first layer split: W1 [phi_i, phi_j, e] + b = A phi_i + B phi_j + (C e + b), the
    /// last part tabulated per offset (dx, dy): ctab[((dx + w - 1) * (2h - 1) + dy + h - 1) * dp ..]
    ctab: Vec<f32>,
    id: u64,
}

pub const NAMES: [&str; 10] = ["phi1_w", "phi1_b", "phi2_w", "phi2_b", "rho1_w", "rho1_b", "rho2_w", "rho2_b", "rho3_w", "rho3_b"];
pub const PAIR_NAMES: [&str; 4] = ["psi1_w", "psi1_b", "psi2_w", "psi2_b"];

fn psi_cache_on() -> bool {
    use std::sync::OnceLock;
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| std::env::var("BB_DS_PSI_CACHE").map_or(true, |v| v != "0"))
}

/// A direct-mapped cache of fixed-width f32 rows, keyed by 64-bit hashes (slot = hash & mask;
/// a new entry replaces the old one in its slot). One memory access per lookup, no clearing.
#[derive(Default)]
struct Flat {
    keys: Vec<u64>,
    vals: Vec<f32>,
    width: usize,
}

impl Flat {
    fn reset(&mut self, slots: usize, width: usize) {
        let slots = slots.next_power_of_two().max(1024);
        // only the keys need clearing: a row is read only after its key matched
        self.width = width;
        self.keys.clear();
        self.keys.resize(slots, 0);
        if self.vals.len() != slots * width {
            self.vals = vec![0.0; slots * width]; // zeroed pages, touched only when used
        }
    }
    #[inline]
    fn get(&self, k: u64) -> Option<&[f32]> {
        let i = k as usize & (self.keys.len() - 1);
        (self.keys[i] == k).then(|| &self.vals[i * self.width..(i + 1) * self.width])
    }
    #[inline]
    fn put(&mut self, k: u64, v: &[f32]) {
        let i = k as usize & (self.keys.len() - 1);
        self.keys[i] = k;
        self.vals[i * self.width..(i + 1) * self.width].copy_from_slice(v);
    }
}

/// Per-thread state: the caches (phi with A phi and B phi; psi per pair and offset) and scratch.
#[derive(Default)]
struct Tls {
    /// caches of the two networks used most recently on this thread (a match between two
    /// networks alternates them): (network id, phi, psi, last use)
    nets: Vec<(u64, Flat, Flat, u64)>,
    clock: u64,
    keys: Vec<PKey>,
    hs: Vec<f32>,
    hk: Vec<u64>,
    x: Vec<f32>,
}
thread_local!(static TLS: RefCell<Tls> = RefCell::new(Tls::default()));

/// Per-thread cache sizes (entries, rounded up to a power of two): `BB_DS_CACHE` for players
/// (d + 2 dp floats each), `BB_DS_PCACHE` for pairs (dp floats each).
fn cap(var: &str, default: usize) -> usize {
    use std::sync::OnceLock;
    static P: OnceLock<usize> = OnceLock::new();
    static Q: OnceLock<usize> = OnceLock::new();
    let cell = if var == "BB_DS_CACHE" { &P } else { &Q };
    *cell.get_or_init(|| std::env::var(var).ok().and_then(|v| v.parse().ok()).unwrap_or(default))
}

#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            s[k] += x[k] * y[k];
        }
    }
    let mut t: f32 = s.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        t += x * y;
    }
    t
}

/// y = relu?(W x + b), W rows = outputs
pub(crate) fn lin(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32], relu: bool) {
    let n = x.len();
    for o in 0..b.len() {
        let v = b[o] + dot(&w[o * n..(o + 1) * n], x);
        y[o] = if relu { v.max(0.0) } else { v };
    }
}

/// Pair terms: default radius (Chebyshev) of the pairs that are related; the model's own radius
/// is `pr` (--pair-radius; 99 = every pair).
pub const PAIR_R: i32 = 2;
/// Pair-term input: phi_i, phi_j, one-hot dx and dy (clipped to +-3), adjacent, and dx / (w-1),
/// dy / (h-1), Chebyshev / (w-1) (so pairs further than 3 apart still know how far).
pub const PAIR_EXTRA: usize = 18;

/// The pair input's offset part e(dx, dy) (PAIR_EXTRA values).
fn pair_extra(geo: &Geo, dx: i32, dy: i32) -> [f32; PAIR_EXTRA] {
    let mut e = [0.0f32; PAIR_EXTRA];
    e[(dx.clamp(-3, 3) + 3) as usize] = 1.0;
    e[7 + (dy.clamp(-3, 3) + 3) as usize] = 1.0;
    e[14] = (dx.abs().max(dy.abs()) == 1) as u8 as f32;
    let (wm, hm) = ((geo.w - 1).max(1) as f32, (geo.h - 1).max(1) as f32);
    e[15] = dx as f32 / wm;
    e[16] = dy as f32 / hm;
    e[17] = dx.abs().max(dy.abs()) as f32 / wm;
    e
}

impl DSets {
    /// Random weights (tests; training is done by gpu/learner.py --arch dsets / dspairs).
    pub fn new(d: usize, seed: u64) -> DSets {
        Self::new_pairs(d, 0, PAIR_R, seed)
    }

    /// With pair terms of width dp (0: plain Deep Sets) between players within pr squares.
    pub fn new_pairs(d: usize, dp: usize, pr: i32, seed: u64) -> DSets {
        let geo = Geo::current();
        let din = geo.din();
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut he = |n: usize, fan: usize, scale: f32| -> Vec<f32> {
            let s = scale * (2.0 / fan as f32).sqrt();
            (0..n)
                .map(|_| {
                    let (u1, u2): (f32, f32) = (rng.r#gen::<f32>().max(1e-7), rng.r#gen());
                    s * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
                })
                .collect()
        };
        let nr = 4 * d + 4 * dp + NG;
        let mut p = vec![
            he(d * din, din, 1.0),
            vec![0.0; d],
            he(d * d, d, 1.0),
            vec![0.0; d],
            he(d * nr, nr, 1.0),
            vec![0.0; d],
            he(d * d, d, 1.0),
            vec![0.0; d],
            he(d, d, 0.1),
            vec![0.0; 1],
        ];
        if dp > 0 {
            let np = 2 * d + PAIR_EXTRA;
            p.extend([he(dp * np, np, 1.0), vec![0.0; dp], he(dp * dp, dp, 1.0), vec![0.0; dp]]);
        }
        Self::build(geo, d, dp, pr, p)
    }

    fn build(geo: Geo, d: usize, dp: usize, pr: i32, p: Vec<Vec<f32>>) -> DSets {
        let mut ctab = vec![];
        if dp > 0 {
            let np = 2 * d + PAIR_EXTRA;
            let (w, h) = (geo.w as i32, geo.h as i32);
            for dx in -(w - 1)..w {
                for dy in -(h - 1)..h {
                    let e = pair_extra(&geo, dx, dy);
                    for o in 0..dp {
                        ctab.push(p[11][o] + dot(&p[10][o * np + 2 * d..(o + 1) * np], &e));
                    }
                }
            }
        }
        DSets { geo, d, dp, pr, p, ctab, id: NEXT_ID.fetch_add(1, Ordering::Relaxed) }
    }

    pub fn from_arrays(geo: Geo, d: usize, dp: usize, pr: i32, p: Vec<Vec<f32>>) -> Result<DSets, String> {
        if geo != Geo::current() {
            return Err(format!("dsets model is for {geo:?}, this build is {:?}", Geo::current()));
        }
        let din = geo.din();
        let mut want = vec![d * din, d, d * d, d, d * (4 * d + 4 * dp + NG), d, d * d, d, d, 1];
        if dp > 0 {
            want.extend([dp * (2 * d + PAIR_EXTRA), dp, dp * dp, dp]);
        }
        if p.len() != want.len() {
            return Err(format!("dsets: {} arrays, expected {}", p.len(), want.len()));
        }
        for (k, (a, n)) in p.iter().zip(want).enumerate() {
            if a.len() != n {
                return Err(format!("dsets array {k} has {} values, expected {n}", a.len()));
            }
        }
        Ok(Self::build(geo, d, dp, pr, p))
    }

    /// Copy (with a new cache identity).
    pub fn frozen(&self) -> DSets {
        Self::build(self.geo, self.d, self.dp, self.pr, self.p.clone())
    }

    pub fn describe(&self) -> String {
        if self.dp > 0 {
            let r = if self.pr >= 26 { "every pair".to_string() } else { format!("radius {}", self.pr) };
            format!("Deep Sets {} wide + pair terms {} wide ({r}), {} inputs per player", self.d, self.dp, self.geo.din())
        } else {
            format!("Deep Sets {} wide, {} inputs per player", self.d, self.geo.din())
        }
    }

    /// phi of a player vector, followed (pairs) by A phi and B phi: d + 2 dp values.
    fn phi_ext(&self, x: &[f32]) -> Box<[f32]> {
        let (d, dp) = (self.d, self.dp);
        let mut h1 = vec![0.0f32; d];
        let mut out = vec![0.0f32; d + 2 * dp];
        lin(&self.p[0], &self.p[1], x, &mut h1, true);
        lin(&self.p[2], &self.p[3], &h1, &mut out[..d], true);
        if dp > 0 {
            let np = 2 * d + PAIR_EXTRA;
            let w1 = &self.p[10];
            for o in 0..dp {
                out[d + o] = dot(&w1[o * np..o * np + d], &out[..d]);
                out[d + dp + o] = dot(&w1[o * np + d..o * np + 2 * d], &out[..d]);
            }
        }
        out.into_boxed_slice()
    }

    fn rho(&self, z: &[f32]) -> f32 {
        let d = self.d;
        let (mut a, mut b) = ([0.0f32; 512], [0.0f32; 512]);
        lin(&self.p[4], &self.p[5], z, &mut a[..d], true);
        lin(&self.p[6], &self.p[7], &a[..d], &mut b[..d], true);
        self.p[9][0] + dot(&self.p[8], &b[..d])
    }

    /// Value of a position given as input bits (phi and pair terms cached per thread).
    pub fn eval(&self, f: &[Feat]) -> f32 {
        let mut g = [0.0f32; NG];
        let mut keys = TLS.with(|t| std::mem::take(&mut t.borrow_mut().keys));
        decode_keys(&self.geo, f, &mut keys, &mut g);
        let v = self.value(&keys, &g, true);
        TLS.with(|t| t.borrow_mut().keys = keys);
        v
    }

    /// Value of a game state seen from team `p`, straight from the state (no input bits).
    pub fn eval_state(&self, gs: &crate::game::GameState, p: usize) -> f32 {
        let mut g = [0.0f32; NG];
        let mut keys = TLS.with(|t| std::mem::take(&mut t.borrow_mut().keys));
        state_keys(gs, p, &mut keys, &mut g);
        let v = self.value(&keys, &g, true);
        TLS.with(|t| t.borrow_mut().keys = keys);
        v
    }

    /// Value without the caches (tests).
    pub fn eval_nocache(&self, f: &[Feat]) -> f32 {
        let (mut keys, mut g) = (vec![], [0.0f32; NG]);
        decode_keys(&self.geo, f, &mut keys, &mut g);
        self.value(&keys, &g, false)
    }

    fn value(&self, keys: &[PKey], g: &[f32; NG], cached: bool) -> f32 {
        let mut z = [0.0f32; 4 * 512 + 4 * 512 + NG];
        let z = &mut z[..self.nz()];
        self.pooled(keys, g, cached, z);
        self.rho(z)
    }

    /// Length of rho's input.
    fn nz(&self) -> usize {
        4 * self.d + 4 * self.dp + NG
    }

    /// rho's input for one position: own/opponent sum and max of phi (and of psi), game vector.
    fn pooled(&self, keys: &[PKey], g: &[f32; NG], cached: bool, z: &mut [f32]) {
        self.pooled_into(keys, g, cached, z)
    }

    fn pooled_into(&self, keys: &[PKey], g: &[f32; NG], cached: bool, z: &mut [f32]) {
        let (d, dp, din) = (self.d, self.dp, self.geo.din());
        let n = keys.len();
        let e = d + 2 * dp;
        z.iter_mut().for_each(|v| *v = 0.0);
        TLS.with(|t| {
            let t = &mut *t.borrow_mut();
            t.clock += 1;
            let slot = match t.nets.iter().position(|c| c.0 == self.id) {
                Some(i) => i,
                None => {
                    if t.nets.len() < 2 {
                        t.nets.push((0, Flat::default(), Flat::default(), 0));
                    }
                    let i = (0..t.nets.len()).min_by_key(|&i| t.nets[i].3).unwrap();
                    let c = &mut t.nets[i];
                    c.0 = self.id;
                    c.1.reset(cap("BB_DS_CACHE", 1 << 16), e);
                    c.2.reset(if dp > 0 { cap("BB_DS_PCACHE", 1 << 18) } else { 1 }, dp.max(1));
                    i
                }
            };
            let clock = t.clock;
            let Tls { nets, hs, hk: hks, x, .. } = t;
            let (_, phi_c, psi_c, last) = &mut nets[slot];
            *last = clock;
            hs.resize(n * e, 0.0);
            hks.clear();
            x.resize(din, 0.0);
            for (i, k) in keys.iter().enumerate() {
                let out = &mut hs[i * e..(i + 1) * e];
                let hk = k.hash() | 1;
                hks.push(hk);
                match phi_c.get(hk).filter(|_| cached) {
                    Some(v) => out.copy_from_slice(v),
                    None => {
                        fill(&self.geo, k, x);
                        let v = self.phi_ext(x);
                        out.copy_from_slice(&v);
                        if cached {
                            phi_c.put(hk, &v);
                        }
                    }
                }
            }
            for i in 0..n {
                let r = keys[i].rel();
                let h = &hs[i * e..i * e + d];
                for j in 0..d {
                    z[r * d + j] += h[j];
                    z[2 * d + r * d + j] = z[2 * d + r * d + j].max(h[j]);
                }
            }
            if dp > 0 {
                let (w, h) = (self.geo.w as i32, self.geo.h as i32);
                let mut a = [0.0f32; 512];
                let mut pv = [0.0f32; 512];
                let base = 4 * d;
                let pc = cached && psi_cache_on();
                for i in 0..n {
                    let (xi, yi) = keys[i].xy();
                    let r = keys[i].rel();
                    for j in 0..n {
                        let (xj, yj) = keys[j].xy();
                        let (dx, dy) = (xj - xi, yj - yi);
                        if i == j || dx.abs().max(dy.abs()) > self.pr {
                            continue;
                        }
                        let pvs: &[f32] = {
                            {
                                let pk = (hks[i] ^ hks[j].rotate_left(23) ^ (((dx + 32) * 64 + dy + 32) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
                                match if pc { psi_c.get(pk) } else { None } {
                                    Some(v) => v,
                                    None => {
                                        let c = &self.ctab[(((dx + w - 1) * (2 * h - 1) + dy + h - 1) as usize) * dp..][..dp];
                                        let ai = &hs[i * e + d..i * e + d + dp];
                                        let bj = &hs[j * e + d + dp..(j + 1) * e];
                                        for o in 0..dp {
                                            a[o] = (ai[o] + bj[o] + c[o]).max(0.0);
                                        }
                                        lin(&self.p[12], &self.p[13], &a[..dp], &mut pv[..dp], true);
                                        if pc {
                                            psi_c.put(pk, &pv[..dp]);
                                        }
                                        &pv[..dp]
                                    }
                                }
                            }
                        };
                        for k in 0..dp {
                            z[base + r * dp + k] += pvs[k];
                            z[base + 2 * dp + r * dp + k] = z[base + 2 * dp + r * dp + k].max(pvs[k]);
                        }
                    }
                }
            }
        });
        let gz = 4 * d + 4 * dp;
        z[gz..].copy_from_slice(g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full-pitch position by hand: own carrier and two own players, two opponents, tackle
    /// zones, game bits.
    fn position() -> Vec<Feat> {
        let l = lay();
        let sq = |x: usize, y: usize| y * 26 + x;
        let mut f = vec![];
        let mut put = |pl: usize, s: usize| f.push((pl * NSQ + s) as Feat);
        for (x, y) in [(5, 7), (8, 3), (12, 10)] {
            put(0, sq(x, y));
            put(3, sq(x, y));
            put(9, sq(x, y));
        }
        put(1, sq(2, 2)); // own prone
        for (x, y) in [(6, 7), (6, 8)] {
            put(l.side, sq(x, y));
            put(l.side + 10, sq(x, y));
        }
        put(l.side + l.o_tz, sq(5, 7));
        put(l.side + l.o_tz + 1, sq(5, 7));
        put(l.o_tz, sq(6, 7));
        put(2 * l.side + 1, sq(5, 7));
        let nsp = n_planes() * NSQ;
        f.push((nsp + 3) as Feat);
        f.push((nsp + 22) as Feat);
        f.sort_unstable();
        f
    }

    #[test]
    fn decoder_reads_players_and_ball() {
        let geo = Geo::current();
        let (mut xs, mut rel, mut g) = (vec![], vec![], [0.0f32; NG]);
        let n = decode(&geo, &position(), &mut xs, &mut rel, &mut g);
        assert_eq!(n, 6);
        assert_eq!(rel.iter().filter(|r| **r == 1).count(), 2);
        assert_eq!(g[3], 1.0);
        assert_eq!(g[64], 0.0, "ball is carried, not loose");
        assert_eq!(xs.len(), 6 * geo.din());
    }

    #[test]
    fn pairs_cache_gives_the_uncached_value() {
        let f = position();
        let net = DSets::new_pairs(16, 8, 99, 5);
        let v = net.eval_nocache(&f);
        assert!((net.eval(&f) - v).abs() < 1e-5);
        assert!((net.eval(&f) - v).abs() < 1e-5, "second call (from the caches)");
        assert!((net.eval(&f) - DSets::new(16, 5).eval_nocache(&f)).abs() > 1e-6, "pair terms change the value");
    }

    #[test]
    fn cache_gives_the_uncached_value() {
        let f = position();
        let net = DSets::new(16, 3);
        let v = net.eval_nocache(&f);
        assert!((net.eval(&f) - v).abs() < 1e-5);
        assert!((net.eval(&f) - v).abs() < 1e-5, "second call (from the cache)");
        let other = net.frozen();
        assert!((other.eval(&f) - v).abs() < 1e-5, "a copy has its own cache identity");
    }
}

/// Test helper: `state_keys` gives exactly what decoding the input bits gives, for `gs` and every
/// dice outcome of its first `nact` actions, seen from both sides.
pub fn check_state_keys(gs: &crate::game::GameState, nact: usize) -> Result<usize, String> {
    let geo = Geo::current();
    let mut states = vec![gs.clone()];
    for c in crate::actions::legal_actions(gs).iter().take(nact) {
        states.extend(gs.outcomes(&c.action, 1e-3, 512).into_iter().map(|(s, _)| s));
    }
    let (mut a, mut b, mut ga, mut gb) = (vec![], vec![], [0.0f32; NG], [0.0f32; NG]);
    for s in &states {
        for p in 0..2 {
            decode_keys(&geo, &crate::planes::planes(s, p), &mut a, &mut ga);
            state_keys(s, p, &mut b, &mut gb);
            if a != b {
                let i = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
                return Err(format!("players differ (side {p}, {} vs {}): first at {i}: {:?} vs {:?}", a.len(), b.len(), a.get(i), b.get(i)));
            }
            // independent of the keys: every attribute bit of the input reaches a player vector
            let f = crate::planes::planes(s, p);
            let nsp = geo.np * NSQ;
            let want = f.iter().filter(|&&i| (i as usize) < nsp && (i as usize) / NSQ < 2 * geo.side && {
                let within = (i as usize / NSQ) % geo.side;
                (3..geo.o_tz).contains(&within) || (geo.o_fl..geo.side).contains(&within)
            }).count();
            let mut v = vec![0.0f32; geo.din()];
            let mut got = 0;
            for k in &b {
                fill(&geo, k, &mut v);
                got += v[4..4 + geo.nattr()].iter().filter(|x| **x == 1.0).count();
            }
            if want != got {
                return Err(format!("{want} attribute bits in the input, {got} in the player vectors (side {p})"));
            }
            if ga != gb {
                return Err(format!("game vectors differ (side {p}): {ga:?} vs {gb:?}"));
            }
        }
    }
    Ok(states.len())
}

/// Rust <-> JAX check (`blood_bowl_rl ds-check`): positions from random play, as bit lists.
pub fn check_positions(teams: &[crate::roster::TeamDef; 2], n: usize, seed: u64) -> Vec<Vec<Feat>> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = vec![];
    let mut g = 0;
    while out.len() < n {
        let mut gs = crate::rl::new_game(teams, g, seed);
        g += 1;
        while !gs.game_over && out.len() < n {
            gs.canonicalize();
            let cands = crate::actions::legal_actions(&gs);
            if cands.is_empty() {
                break;
            }
            if rng.gen_bool(0.3) {
                out.push(crate::planes::planes(&gs, gs.active));
            }
            let a = rng.gen_range(0..cands.len());
            gs.apply(&cands[a].action);
        }
    }
    out
}
