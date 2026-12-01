//! Bit-plane encoding of a position (like chess bit-boards), always from the point of view of
//! the team `p` (the board is mirrored so that `p` attacks towards +x), and the optional
//! hand-written starting prior Phi.
//!
//! Planes x 390 squares (stride 26, so mini pitches use a prefix) + 56 game-level bits. Each team
//! has the same block of planes (mine first, then theirs), then the loose ball and the carrier:
//!   standing / prone / stunned, can still act this turn, stat thresholds, one plane per skill,
//!   tackle zones exerted on the square >= 1..3.
//! The network sees players only through these: never which team or race they belong to.
//!
//! BB2016 (and mini): 36 planes per team, 74 in all (NIN 28,916):
//!   MA >= 5..9, ST >= 3..5, AG <= 2..4, AV >= 8..10, PA <= 2..4, and 12 skills (Block, Dodge,
//!   Sure Hands, Sure Feet, Catch, Pass, Mighty Blow, Guard, Tackle, Sprint, Thick Skull, Stand Firm).
//! BB2025: 136 planes per team, 274 in all (NIN 106,916):
//!   MA >= 2..9, ST >= 2..7, AG <= 1..5, AV >= 6..11, PA <= 1..6, all 94 skills and traits
//!   (`skill::NAMES`), and the conditions Distracted, Rooted, Chomped, Eye-gouged (`flag::*`).

use crate::game::skill::Skills;
use crate::game::*;

/// Index of an input bit.
pub type Feat = u32;

pub const GLOB: usize = 56;

/// Which planes a ruleset uses.
pub struct Layout {
    pub ma: &'static [i32],
    pub st: &'static [i32],
    pub ag: &'static [i32],
    pub av: &'static [i32],
    pub pa: &'static [i32],
    /// Skills 0..n_skills of `skill::NAMES` get a plane each.
    pub n_skills: usize,
    // offsets inside a team's block
    o_ma: usize,
    pub o_st: usize,
    o_ag: usize,
    o_av: usize,
    o_pa: usize,
    o_sk: usize,
    pub o_tz: usize,
    /// Player conditions (`flag::*`: Distracted, Rooted, Chomped, Eye-gouged), BB2025 only.
    pub n_flags: usize,
    pub o_fl: usize,
    /// Planes per team.
    pub side: usize,
}

const fn layout(ma: &'static [i32], st: &'static [i32], ag: &'static [i32], av: &'static [i32], pa: &'static [i32], n_skills: usize, n_flags: usize) -> Layout {
    let o_ma = 4;
    let o_st = o_ma + ma.len();
    let o_ag = o_st + st.len();
    let o_av = o_ag + ag.len();
    let o_pa = o_av + av.len();
    let o_sk = o_pa + pa.len();
    let o_tz = o_sk + n_skills;
    let o_fl = o_tz + 3;
    Layout { ma, st, ag, av, pa, n_skills, o_ma, o_st, o_ag, o_av, o_pa, o_sk, o_tz, n_flags, o_fl, side: o_fl + n_flags }
}

pub const L16: Layout = layout(&[5, 6, 7, 8, 9], &[3, 4, 5], &[2, 3, 4], &[8, 9, 10], &[2, 3, 4], 12, 0);
pub const L25: Layout = layout(&[2, 3, 4, 5, 6, 7, 8, 9], &[2, 3, 4, 5, 6, 7], &[1, 2, 3, 4, 5], &[6, 7, 8, 9, 10, 11], &[1, 2, 3, 4, 5, 6], skill::NAMES.len(), 4);

/// The layout of the ruleset in force.
#[inline]
pub fn lay() -> &'static Layout {
    if crate::game::rules().bb2025 { &L25 } else { &L16 }
}
/// Number of planes.
#[inline]
pub fn n_planes() -> usize {
    2 * lay().side + 2
}
/// Number of input bits.
#[inline]
pub fn nin() -> usize {
    n_planes() * NSQ + GLOB
}

/// Bits a player sets on its own square (relative team `rel`, square `s` in p's frame).
#[inline]
pub(crate) fn player_bits(rel: usize, s: usize, stat: u8, canact: bool, a: [i32; 5], skills: Skills, push: &mut impl FnMut(usize, usize)) {
    let l = lay();
    let base = rel * l.side;
    let [ma, st, ag, av, pa] = a;
    push(base + stat as usize, s);
    if canact {
        push(base + 3, s);
    }
    for (k, t) in l.ma.iter().enumerate() {
        if ma >= *t {
            push(base + l.o_ma + k, s);
        }
    }
    for (k, t) in l.st.iter().enumerate() {
        if st >= *t {
            push(base + l.o_st + k, s);
        }
    }
    for (k, t) in l.ag.iter().enumerate() {
        if ag <= *t {
            push(base + l.o_ag + k, s);
        }
    }
    for (k, t) in l.av.iter().enumerate() {
        if av >= *t {
            push(base + l.o_av + k, s);
        }
    }
    for (k, t) in l.pa.iter().enumerate() {
        if pa != 0 && pa <= *t {
            push(base + l.o_pa + k, s);
        }
    }
    let mut m = skills & ((1u128 << l.n_skills) - 1);
    while m != 0 {
        let k = m.trailing_zeros() as usize;
        push(base + l.o_sk + k, s);
        m &= m - 1;
    }
}

/// A position's bits split in two sorted lists: one token per player on the pitch (all the bits
/// it sets on its square; see `token_bits`) and the remaining bits (tackle zones, ball, game).
/// Used for incremental evaluation: a moved player changes one token, i.e. one cached row sum.
#[derive(Default, Clone)]
pub struct Split {
    pub toks: Vec<u128>,
    pub other: Vec<Feat>,
}

/// Token layout: s 9 | rel 1 | status 2 | ma, st, ag, av, pa 4 bits each | skills 96.
/// ("can still act" is not in the token: it flips for a whole team at a turn change.)
#[inline]
fn token(rel: usize, s: usize, stat: u8, pl: &Player) -> u128 {
    let c = |v: i32| v.clamp(0, 15) as u128;
    (s as u128) | (rel as u128) << 9 | (stat as u128) << 10 | c(pl.ma) << 12 | c(pl.st) << 16 | c(pl.ag) << 20 | c(pl.av) << 24 | c(pl.pa) << 28 | pl.skills << 32
}

/// The bits of one token.
pub fn token_bits(t: u128, out: &mut Vec<Feat>) {
    let f = |sh: u32, n: u32| ((t >> sh) & ((1u128 << n) - 1)) as i32;
    let (s, rel, stat) = (f(0, 9) as usize, f(9, 1) as usize, f(10, 2) as u8);
    let a = [f(12, 4), f(16, 4), f(20, 4), f(24, 4), f(28, 4)];
    let skills = t >> 32;
    player_bits(rel, s, stat, false, a, skills, &mut |plane, s| out.push((plane * NSQ + s) as Feat));
}

/// Split bits of the position seen from team `p` (both lists sorted).
pub fn planes_split(gs: &GameState, p: usize, out: &mut Split) {
    out.toks.clear();
    out.other.clear();
    let flip = p == 1;
    let ww = w();
    let sq = |q: Pos| -> usize {
        let x = if flip { ww - 1 - q.x } else { q.x };
        (q.y * 26 + x) as usize
    };
    let mut tz = [[0u8; NSQ]; 2];
    let mut touched: Vec<u16> = Vec::with_capacity(256);
    let l = lay();
    for pl in &gs.players {
        let Some(pos) = pl.pos else { continue };
        let rel = if pl.team == p { 0 } else { 1 };
        let s = sq(pos);
        let stat = match pl.status {
            Status::Standing if pl.flags & flag::DISTRACTED != 0 => 0,
            Status::Standing => {
                for d in DIRS {
                    let q = pos.add(d);
                    if q.on_pitch() {
                        let i = sq(q);
                        if tz[0][i] == 0 && tz[1][i] == 0 {
                            touched.push(i as u16);
                        }
                        tz[rel][i] += 1;
                    }
                }
                0
            }
            Status::Prone => 1,
            _ => 2,
        };
        // "can still act" flips for a whole team at a turn change: kept out of the token
        if pl.team == gs.active && !pl.activated && matches!(pl.status, Status::Standing | Status::Prone) {
            out.other.push(((rel * l.side + 3) * NSQ + s) as Feat);
        }
        out.toks.push(token(rel, s, stat, pl));
        for k in 0..l.n_flags {
            if pl.flags & (1 << k) != 0 {
                out.other.push(((rel * l.side + l.o_fl + k) * NSQ + s) as Feat);
            }
        }
    }
    out.toks.sort_unstable();
    let o = &mut out.other;
    for &i in &touched {
        let i = i as usize;
        for rel in 0..2 {
            let c = tz[rel][i];
            for k in 0..3u8 {
                if c > k {
                    o.push(((rel * l.side + l.o_tz + k as usize) * NSQ + i) as Feat);
                }
            }
        }
    }
    match gs.ball {
        Ball::Loose(b) => o.push(((2 * l.side) * NSQ + sq(b)) as Feat),
        Ball::Held(c) => {
            if let Some(q) = gs.players[c].pos {
                o.push(((2 * l.side + 1) * NSQ + sq(q)) as Feat);
            }
        }
        Ball::Out => {}
    }
    // game-level bits
    let g0 = n_planes() * NSQ;
    game_bits(gs, p, &mut |i| o.push((g0 + i) as Feat));
    o.sort_unstable();
}

/// The game-level bits (0..GLOB) of the position seen from team `p`.
pub(crate) fn game_bits(gs: &GameState, p: usize, g: &mut impl FnMut(usize)) {
    g(gs.turn_in_half.min(16) as usize);
    g(17 + (gs.half.saturating_sub(1)).min(1) as usize);
    let d = (gs.teams[p].score - gs.teams[1 - p].score).clamp(-3, 3);
    g(19 + (d + 3) as usize);
    g(26 + gs.teams[p].rerolls_left.clamp(0, 4) as usize);
    g(31 + gs.teams[1 - p].rerolls_left.clamp(0, 4) as usize);
    let at = &gs.teams[gs.active];
    for (k, f) in [at.blitz_used, at.pass_used, at.handoff_used, at.reroll_used].iter().enumerate() {
        if *f {
            g(36 + k);
        }
    }
    match gs.ball {
        Ball::Held(c) => g(if gs.players[c].team == p { 40 } else { 41 }),
        Ball::Loose(_) => g(42),
        Ball::Out => g(43),
    }
    if gs.players.iter().any(|q| q.team == gs.active && q.activated) {
        g(44);
    }
    if gs.active == p {
        g(45);
    }
    // BB2016 weather (nice is no bit)
    if gs.weather > 0 {
        g(45 + gs.weather as usize);
    }
}

/// Sorted indices of the set bits, seen from team `p`.
pub fn planes(gs: &GameState, p: usize) -> Vec<Feat> {
    let mut sp = Split::default();
    planes_split(gs, p, &mut sp);
    let mut out: Vec<Feat> = Vec::with_capacity(sp.other.len() + 24 * sp.toks.len());
    for &t in &sp.toks {
        token_bits(t, &mut out);
    }
    out.extend_from_slice(&sp.other);
    out.sort_unstable();
    out
}

/// Bit planes of the mirror image (y -> h-1-y): squares are re-indexed, game-level bits are
/// unchanged (none of them depends on y).
pub fn mirror_planes(f: &[Feat]) -> Vec<Feat> {
    let hh = h();
    let np = n_planes();
    let mut out: Vec<Feat> = f
        .iter()
        .map(|&i| {
            let i = i as usize;
            if i >= np * NSQ {
                return i as Feat;
            }
            let (pl, sq) = (i / NSQ, i % NSQ);
            let (y, x) = ((sq / 26) as i32, sq % 26);
            (pl * NSQ + (hh - 1 - y) as usize * 26 + x) as Feat
        })
        .collect();
    out.sort_unstable();
    out
}

// ------------------------------------------------------------------ optional prior

fn threats(gs: &GameState, p: Pos, team: usize) -> i32 {
    gs.players.iter().filter(|o| o.team != team && o.standing() && o.pos.unwrap().dist(p) <= o.ma + 3).count().min(4) as i32
}

/// Hand-written zero-sum potential (home view, touchdown units). Only used, if requested, as the
/// starting estimate before the first network fit (`--init phi`); the network replaces it.
pub fn phi_home(gs: &GameState) -> f32 {
    if gs.game_over {
        return 0.0;
    }
    let standing = |t: usize| gs.players.iter().filter(move |q| q.team == t && q.standing()).map(|q| q.pos.unwrap());
    let converge = |t: usize, target: Pos| -> f32 {
        let mut d: Vec<i32> = standing(t).map(|q| q.dist(target)).collect();
        d.sort();
        d.iter().take(4).map(|&x| (6 - x).max(0) as f32 / 6.0).sum()
    };
    let mut v = 0.0;
    match gs.ball {
        Ball::Held(c) => {
            let t = gs.players[c].team;
            let pc = gs.players[c].pos.unwrap();
            let s = if t == 0 { 1.0 } else { -1.0 };
            let x = GameState::progress(t, pc) as f32 / (w() - 1) as f32;
            let screen = standing(1 - t).filter(|q| GameState::progress(t, *q) > GameState::progress(t, pc) && (q.y - pc.y).abs() <= 4).count().min(5) as f32;
            let val = 0.15 + 0.55 * x * x.sqrt() - 0.03 * threats(gs, pc, t) as f32 + 0.02 * gs.friends_adj(pc, t, c).min(4) as f32
                + 0.015 * converge(t, pc)
                - 0.02 * converge(1 - t, pc)
                - 0.02 * screen;
            v += s * val;
        }
        Ball::Loose(b) => {
            v += 0.05 * (converge(0, b) - converge(1, b));
            let near = |t: usize| standing(t).map(|q| q.dist(b)).min().unwrap_or(20);
            v += 0.12 * ((near(1) - near(0)) as f32 / 4.0).clamp(-1.0, 1.0);
        }
        Ball::Out => {}
    }
    let cnt = |t: usize, st: bool| gs.players.iter().filter(|q| q.team == t && q.pos.is_some() && (!st || q.status == Status::Standing)).count() as f32;
    v + 0.03 * (cnt(0, true) - cnt(1, true)) + 0.02 * (cnt(0, false) - cnt(1, false))
}

pub fn phi(gs: &GameState, p: usize) -> f32 {
    if p == 0 { phi_home(gs) } else { -phi_home(gs) }
}

/// Names of the planes and the 56 game-level bits (for figures and debugging).
pub fn plane_names() -> (Vec<String>, Vec<String>) {
    let l = lay();
    let mut planes = vec![];
    for side in ["mine", "theirs"] {
        let mut v: Vec<String> = vec!["standing".into(), "prone".into(), "stunned".into(), "can still act".into()];
        v.extend(l.ma.iter().map(|t| format!("MA ≥ {t}")));
        v.extend(l.st.iter().map(|t| format!("ST ≥ {t}")));
        v.extend(l.ag.iter().map(|t| format!("AG {t}+ or better")));
        v.extend(l.av.iter().map(|t| format!("AV ≥ {t}")));
        v.extend(l.pa.iter().map(|t| format!("PA {t}+ or better")));
        v.extend(skill::NAMES[..l.n_skills].iter().map(|k| k.to_string()));
        v.extend([1, 2, 3].iter().map(|t| format!("tackle zones ≥ {t}")));
        v.extend(["distracted", "rooted", "chomped", "eye-gouged"].iter().take(l.n_flags).map(|t| t.to_string()));
        planes.extend(v.into_iter().map(|n| format!("{side}: {n}")));
    }
    planes.push("ball on the ground".into());
    planes.push("ball carried".into());
    let mut g: Vec<String> = (0..17).map(|t| format!("team-turn {t}")).collect();
    g.extend(["first half", "second half"].map(String::from));
    g.extend((-3..=3).map(|d| format!("score diff {d:+}")));
    g.extend((0..5).map(|r| format!("my re-rolls {r}")));
    g.extend((0..5).map(|r| format!("their re-rolls {r}")));
    g.extend(["blitz used", "pass used", "hand-off used", "re-roll used"].map(String::from));
    g.extend(["I hold the ball", "they hold the ball", "ball loose", "ball out"].map(String::from));
    g.push("mid-turn".into());
    g.push("my turn".into());
    g.extend(["sweltering heat", "very sunny", "pouring rain", "blizzard"].map(String::from));
    while g.len() < GLOB {
        g.push("(unused)".into());
    }
    (planes, g)
}

/// The most players one team can have on the pitch: 11, or 14 with Swarming (BB2025 Snotlings:
/// D3 more after set-up). The learner sizes its player arrays with it.
pub fn max_on_pitch(t: &crate::roster::TeamDef) -> usize {
    let swarm = crate::game::rules().bb2025 && t.race.to_lowercase().contains("snotling");
    t.players.len().min(if swarm { 14 } else { 11 })
}
