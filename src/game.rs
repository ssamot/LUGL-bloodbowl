//! Blood Bowl rules engine (a streamlined subset of the 2020 rules).
//!
//! Implemented: 26x15 pitch, 2 halves x 8 turns per team, kick-off with scatter,
//! touchbacks and catches, moving with dodges (tackle zones) and rushes (GFI),
//! standing up, picking up, block dice with assists (incl. Guard), pushes,
//! follow-ups, crowd surfs, armour/injury (stunned/KO/casualty), KO recovery,
//! blitz, pass (range bands, accurate/inaccurate/fumble), hand-off, bounces,
//! throw-ins, turnovers, team rerolls (one per turn) and skill rerolls.
//!
//! Simplified/omitted: kick-off table, chain pushes, interceptions, fouls,
//! weather, apothecary, Bone Head/Frenzy style traits, wildly-inaccurate passes.

use crate::roster::TeamDef;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};


/// Board capacity (the full 26x15 pitch). Smaller pitches use a prefix of the index space.
pub const NSQ: usize = 26 * 15;

/// Game settings. The full game and the mini (exactly solvable) game share all code.
#[derive(Clone, Copy, Debug)]
pub struct Rules {
    pub w: i32,
    pub h: i32,
    /// Turns per team per half.
    pub turns: u8,
    pub halves: u8,
    /// Armour/injury rolls (off: knocked-down players are just prone).
    pub injuries: bool,
    /// The first touchdown ends the game.
    pub end_on_td: bool,
    /// Mini set-up: teams in lines at their ends, ball loose in the centre, no kick.
    pub mini: bool,
    /// BB2016 as played by botbowl (Bot Bowl): kick-off table, weather, botbowl formations,
    /// BB2016 passing (range table, interceptions, moving before the pass), chain pushes,
    /// catch modifiers for scattered/bouncing balls.
    pub bb2016: bool,
    /// Blood Bowl 2025 core rules (see `bb25` and docs/bb2025.md).
    pub bb2025: bool,
}

impl Rules {
    pub fn full() -> Self {
        Rules { w: 26, h: 15, turns: 8, halves: 2, injuries: true, end_on_td: false, mini: false, bb2016: false, bb2025: false }
    }
    pub fn bb2016() -> Self {
        Rules { bb2016: true, ..Self::full() }
    }
    pub fn bb2025() -> Self {
        Rules { bb2025: true, ..Self::full() }
    }
    pub fn mini(w: i32, h: i32, turns: u8) -> Self {
        Rules { w, h, turns, halves: 1, injuries: false, end_on_td: true, mini: true, bb2016: false, bb2025: false }
    }
    /// A real edition (BB2016 or BB2025): weather, throw-ins from the last square, chain pushes.
    pub fn edition(&self) -> bool {
        self.bb2016 || self.bb2025
    }
}

static RULES: std::sync::OnceLock<Rules> = std::sync::OnceLock::new();

/// Use the old (version 1) position key, which kept the idle side's stale flags. Analysis only.
pub static KEY_V1: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Mirror symmetry (y -> h-1-y): positions and their mirror images share one key.
pub static SYM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn sym_on() -> bool {
    SYM.load(std::sync::atomic::Ordering::Relaxed)
}

/// The key of the position reflected across the long axis (y -> h-1-y).
pub fn mirror_key(k: &[u8]) -> Vec<u8> {
    let hh = h() as u8;
    let mut m = k.to_vec();
    if m[10] == 2 {
        m[12] = hh - 1 - m[12];
    }
    let mut o = 13;
    let end = m.len() - key_tail();
    while o < end {
        if m[o + 1] != 255 {
            m[o + 1] = hh - 1 - m[o + 1];
        }
        o += 3;
    }
    m
}

/// Bytes after the players in `GameState::key` (game-level state that does not mirror).
fn key_tail() -> usize {
    if rules().bb2016 {
        1
    } else if rules().bb2025 {
        8
    } else {
        0
    }
}

/// A 16-bit tag of a team's name: the table key of a BB2025 position includes both teams,
/// since self-play mixes all of them and the same squares mean different things.
fn team_tag(name: &str) -> u16 {
    let mut h: u32 = 0x811c_9dc5;
    for b in name.bytes() {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    (h ^ (h >> 16)) as u16
}

/// Set the rules once at start-up (before any game is created).
pub fn set_rules(r: Rules) {
    assert!(r.w * r.h <= NSQ as i32 && r.w >= 4 && r.h >= 2, "pitch must fit 26x15");
    let _ = RULES.set(r);
}
#[inline]
pub fn rules() -> &'static Rules {
    RULES.get_or_init(Rules::full)
}
#[inline]
pub fn w() -> i32 {
    rules().w
}
#[inline]
pub fn h() -> i32 {
    rules().h
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Pos {
    pub x: i32,
    pub y: i32,
}

impl Pos {
    pub const fn new(x: i32, y: i32) -> Self {
        Pos { x, y }
    }
    #[inline]
    pub fn idx(self) -> usize {
        (self.y * w() + self.x) as usize
    }
    #[inline]
    pub fn from_idx(i: usize) -> Self {
        Pos { x: i as i32 % w(), y: i as i32 / w() }
    }
    #[inline]
    pub fn on_pitch(self) -> bool {
        self.x >= 0 && self.x < w() && self.y >= 0 && self.y < h()
    }
    #[inline]
    pub fn dist(self, o: Pos) -> i32 {
        (self.x - o.x).abs().max((self.y - o.y).abs())
    }
    #[inline]
    pub fn add(self, d: (i32, i32)) -> Pos {
        Pos { x: self.x + d.0, y: self.y + d.1 }
    }
    pub fn euclid(self, o: Pos) -> f32 {
        (((self.x - o.x).pow(2) + (self.y - o.y).pow(2)) as f32).sqrt()
    }
}

pub const DIRS: [(i32, i32); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

pub mod skill {
    /// A player's skills: one bit per entry of `NAMES` (BB2016 uses the first 12).
    pub type Skills = u128;

    pub const BLOCK: Skills = 1 << 0;
    pub const DODGE: Skills = 1 << 1;
    pub const SURE_HANDS: Skills = 1 << 2;
    pub const SURE_FEET: Skills = 1 << 3;
    pub const CATCH: Skills = 1 << 4;
    pub const PASS: Skills = 1 << 5;
    pub const MIGHTY_BLOW: Skills = 1 << 6;
    pub const GUARD: Skills = 1 << 7;
    pub const TACKLE: Skills = 1 << 8;
    pub const SPRINT: Skills = 1 << 9;
    pub const THICK_SKULL: Skills = 1 << 10;
    pub const STAND_FIRM: Skills = 1 << 11;
    pub const PRO: Skills = 1 << 12;
    pub const SIDESTEP: Skills = 1 << 13;
    pub const JUMP_UP: Skills = 1 << 14;
    pub const LEAP: Skills = 1 << 15;
    pub const POGO: Skills = 1 << 16;
    pub const DEFENSIVE: Skills = 1 << 17;
    pub const HIT_AND_RUN: Skills = 1 << 18;
    pub const DIVING_TACKLE: Skills = 1 << 19;
    pub const SHADOWING: Skills = 1 << 20;
    pub const STEADY_FOOTING: Skills = 1 << 21;
    pub const UNSTEADY: Skills = 1 << 22;
    pub const JUGGERNAUT: Skills = 1 << 23;
    pub const BREAK_TACKLE: Skills = 1 << 24;
    pub const PREHENSILE_TAIL: Skills = 1 << 25;
    pub const TENTACLES: Skills = 1 << 26;
    pub const TITCHY: Skills = 1 << 27;
    pub const INSIGNIFICANT: Skills = 1 << 28;
    pub const WRESTLE: Skills = 1 << 29;
    pub const FRENZY: Skills = 1 << 30;
    pub const HORNS: Skills = 1 << 31;
    pub const CLAWS: Skills = 1 << 32;
    pub const FEND: Skills = 1 << 33;
    pub const DAUNTLESS: Skills = 1 << 34;
    pub const BRAWLER: Skills = 1 << 35;
    pub const GRAB: Skills = 1 << 36;
    pub const ARM_BAR: Skills = 1 << 37;
    pub const STRIP_BALL: Skills = 1 << 38;
    pub const IRON_HARD_SKIN: Skills = 1 << 39;
    pub const DISTURBING_PRESENCE: Skills = 1 << 40;
    pub const FOUL_APPEARANCE: Skills = 1 << 41;
    pub const HATRED: Skills = 1 << 42;
    pub const DIVING_CATCH: Skills = 1 << 43;
    pub const SAFE_PASS: Skills = 1 << 44;
    pub const NERVES_OF_STEEL: Skills = 1 << 45;
    pub const ON_THE_BALL: Skills = 1 << 46;
    pub const HAIL_MARY_PASS: Skills = 1 << 47;
    pub const CLOUD_BURSTER: Skills = 1 << 48;
    pub const DUMP_OFF: Skills = 1 << 49;
    pub const GIVE_AND_GO: Skills = 1 << 50;
    pub const FUMBLEROOSKI: Skills = 1 << 51;
    pub const SAFE_PAIR_OF_HANDS: Skills = 1 << 52;
    pub const PUNT: Skills = 1 << 53;
    pub const STRONG_ARM: Skills = 1 << 54;
    pub const MY_BALL: Skills = 1 << 55;
    pub const NO_BALL: Skills = 1 << 56;
    pub const LONER_3: Skills = 1 << 57;
    pub const LONER_4: Skills = 1 << 58;
    pub const BONE_HEAD: Skills = 1 << 59;
    pub const REALLY_STUPID: Skills = 1 << 60;
    pub const UNCHANNELLED_FURY: Skills = 1 << 61;
    pub const ANIMAL_SAVAGERY: Skills = 1 << 62;
    pub const TAKE_ROOT: Skills = 1 << 63;
    pub const ANIMOSITY: Skills = 1 << 64;
    pub const BLOODLUST_2: Skills = 1 << 65;
    pub const BLOODLUST_3: Skills = 1 << 66;
    pub const ALWAYS_HUNGRY: Skills = 1 << 67;
    pub const DRUNKARD: Skills = 1 << 68;
    pub const SQUIG_RAGE: Skills = 1 << 69;
    pub const SQUIG_RESTRAINT: Skills = 1 << 70;
    pub const TIMMM_BER: Skills = 1 << 71;
    pub const DECAY: Skills = 1 << 72;
    pub const REGENERATION: Skills = 1 << 73;
    pub const PLAGUE_RIDDEN: Skills = 1 << 74;
    pub const PICK_ME_UP: Skills = 1 << 75;
    pub const THROW_TEAM_MATE: Skills = 1 << 76;
    pub const KICK_TEAM_MATE: Skills = 1 << 77;
    pub const RIGHT_STUFF: Skills = 1 << 78;
    pub const STUNTY: Skills = 1 << 79;
    pub const SWOOP: Skills = 1 << 80;
    pub const STAB: Skills = 1 << 81;
    pub const PROJECTILE_VOMIT: Skills = 1 << 82;
    pub const BREATHE_FIRE: Skills = 1 << 83;
    pub const HYPNOTIC_GAZE: Skills = 1 << 84;
    pub const CHAINSAW: Skills = 1 << 85;
    pub const BOMBARDIER: Skills = 1 << 86;
    pub const BALL_AND_CHAIN: Skills = 1 << 87;
    pub const SECRET_WEAPON: Skills = 1 << 88;
    pub const DIRTY_PLAYER: Skills = 1 << 89;
    pub const EYE_GOUGE: Skills = 1 << 90;
    pub const MONSTROUS_MOUTH: Skills = 1 << 91;
    pub const TAUNT: Skills = 1 << 92;
    pub const TRICKSTER: Skills = 1 << 93;

    /// Skills the engine plays by: all of them (docs/bb2025_skills.md lists the simplifications).
    pub const SIMULATED: Skills = (1 << NAMES.len()) - 1;

    /// Every skill and trait the engine knows, in bit order.
    pub const NAMES: [&str; 94] = [
        "Block",
        "Dodge",
        "Sure Hands",
        "Sure Feet",
        "Catch",
        "Pass",
        "Mighty Blow",
        "Guard",
        "Tackle",
        "Sprint",
        "Thick Skull",
        "Stand Firm",
        "Pro",
        "Sidestep",
        "Jump Up",
        "Leap",
        "Pogo",
        "Defensive",
        "Hit and Run",
        "Diving Tackle",
        "Shadowing",
        "Steady Footing",
        "Unsteady",
        "Juggernaut",
        "Break Tackle",
        "Prehensile Tail",
        "Tentacles",
        "Titchy",
        "Insignificant",
        "Wrestle",
        "Frenzy",
        "Horns",
        "Claws",
        "Fend",
        "Dauntless",
        "Brawler",
        "Grab",
        "Arm Bar",
        "Strip Ball",
        "Iron Hard Skin",
        "Disturbing Presence",
        "Foul Appearance",
        "Hatred",
        "Diving Catch",
        "Safe Pass",
        "Nerves of Steel",
        "On the Ball",
        "Hail Mary Pass",
        "Cloud Burster",
        "Dump-off",
        "Give and Go",
        "Fumblerooski",
        "Safe Pair of Hands",
        "Punt",
        "Strong Arm",
        "My Ball",
        "No Ball",
        "Loner (3+)",
        "Loner (4+)",
        "Bone Head",
        "Really Stupid",
        "Unchannelled Fury",
        "Animal Savagery",
        "Take Root",
        "Animosity",
        "Bloodlust (2+)",
        "Bloodlust (3+)",
        "Always Hungry",
        "Drunkard",
        "Squig Rage",
        "Squig Restraint",
        "Timmm-ber!",
        "Decay",
        "Regeneration",
        "Plague Ridden",
        "Pick-me-up",
        "Throw Team-mate",
        "Kick Team-mate",
        "Right Stuff",
        "Stunty",
        "Swoop",
        "Stab",
        "Projectile Vomit",
        "Breathe Fire",
        "Hypnotic Gaze",
        "Chainsaw",
        "Bombardier",
        "Ball & Chain",
        "Secret Weapon",
        "Dirty Player",
        "Eye Gouge",
        "Monstrous Mouth",
        "Taunt",
        "Trickster",
    ];

    /// Parse a skill name ("Sure Hands", "sure_hands", "SureHands", "Loner (4+)" all work).
    /// Variants that only differ in a parameter we do not model map to one skill
    /// ("Animosity (All)", "Hatred (Troll)", "Dirty Player (+1)").
    pub fn parse(s: &str) -> Option<Skills> {
        let k = |s: &str| -> String { s.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase() };
        let full = k(s);
        let base = k(s.split('(').next().unwrap_or(s));
        NAMES.iter().position(|n| k(n) == full).or_else(|| NAMES.iter().position(|n| k(n) == base)).map(|i| 1 << i)
    }

    /// Name of a single-bit skill.
    pub fn name(s: Skills) -> &'static str {
        NAMES[s.trailing_zeros() as usize]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Standing,
    Prone,
    /// Stunned during global turn n; becomes Prone at the end of its team's next turn.
    Stunned(u16),
    Reserve,
    Ko,
    Cas,
}

/// Names live for the whole run (a handful of distinct strings), so game states copy pointers.
pub fn intern(s: &str) -> &'static str {
    static T: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, &'static str>>> = std::sync::OnceLock::new();
    let mut t = T.get_or_init(Default::default).lock().unwrap();
    if let Some(v) = t.get(s) {
        return v;
    }
    let v: &'static str = Box::leak(s.to_string().into_boxed_str());
    t.insert(s.to_string(), v);
    v
}

#[derive(Clone, Copy, Debug)]
pub struct Player {
    pub id: usize,
    pub team: usize,
    pub name: &'static str,
    pub position: &'static str,
    pub ma: i32,
    pub st: i32,
    pub ag: i32,
    pub pa: i32,
    pub av: i32,
    pub skills: skill::Skills,
    pub pos: Option<Pos>,
    pub status: Status,
    pub activated: bool,
    /// BB2025 conditions (`flag::*`); always 0 in BB2016.
    pub flags: u8,
    /// BB2025 Shadowing uses this turn (at most MA). Not in the table key.
    pub shadows: u8,
}

/// BB2025 player conditions, kept in the table key (bits 3-6 of a player's status byte).
pub mod flag {
    /// No tackle zone, no active skills, no catching or intercepting; ends at its next activation.
    pub const DISTRACTED: u8 = 1;
    /// Take Root: cannot move, follow up or be pushed; ends at the end of the drive or when down.
    pub const ROOTED: u8 = 2;
    /// Monstrous Mouth: cannot leave its square while a Monstrous Mouth player marks it.
    pub const CHOMPED: u8 = 4;
    /// Eye Gouge: cannot assist until after its next activation.
    pub const GOUGED: u8 = 8;
}

impl Player {
    /// Standing with a tackle zone (not Distracted): marks adjacent opponents, can assist.
    #[inline]
    pub fn has_tz(&self) -> bool {
        self.status == Status::Standing && self.pos.is_some() && self.flags & flag::DISTRACTED == 0
    }
    /// Can use active skills (not Distracted).
    #[inline]
    pub fn alert(&self) -> bool {
        self.flags & flag::DISTRACTED == 0
    }
    #[inline]
    pub fn has(&self, s: skill::Skills) -> bool {
        self.skills & s != 0
    }
    #[inline]
    pub fn standing(&self) -> bool {
        self.status == Status::Standing && self.pos.is_some()
    }
}

#[derive(Clone, Debug)]
pub struct TeamState {
    /// BB2025 Team Captain (player id): while on the pitch, a natural 6 makes a team re-roll free.
    pub captain: Option<usize>,
    pub name: &'static str,
    pub race: &'static str,
    pub rerolls: i32,
    pub rerolls_left: i32,
    pub score: i32,
    pub blitz_used: bool,
    pub pass_used: bool,
    pub handoff_used: bool,
    pub reroll_used: bool,
    /// BB2025: Secure the Ball used this turn.
    pub secure_used: bool,
    /// BB2025 once-per-turn actions: Foul, Throw Team-mate, Kick Team-mate, Throw Bomb or Punt.
    pub foul_used: bool,
    pub ttm_used: bool,
    pub ktm_used: bool,
    pub bomb_used: bool,
    /// BB2025: Plague Ridden / Masters of Undeath used (once per game; the extra player is in the key).
    pub raised: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ball {
    Held(usize),
    Loose(Pos),
    Out,
}

/// A macro action: each one is a complete player activation (or ending the turn).
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    EndTurn,
    /// Move along `path` (excludes the start square). Ending on a loose ball picks it up.
    Move { pid: usize, path: Vec<Pos> },
    Block { pid: usize, target: usize },
    /// Move along `path` to a square next to `target`, then block it.
    Blitz { pid: usize, path: Vec<Pos>, target: usize },
    /// Move along `path` (may be empty), then pass to `target`.
    Pass { pid: usize, path: Vec<Pos>, target: usize },
    /// Move along `path` to a square next to `target`, then hand the ball over.
    HandOff { pid: usize, path: Vec<Pos>, target: usize },
    /// BB2025: move along `path`, then foul the Prone or Stunned `target`.
    Foul { pid: usize, path: Vec<Pos>, target: usize },
    /// BB2025 special action on an adjacent standing opponent (Stab, Projectile Vomit, Breathe
    /// Fire, Hypnotic Gaze, Chainsaw, Monstrous Mouth); with a `path` it replaces a Blitz's block
    /// (Hypnotic Gaze: a move first, not a Blitz).
    Special { pid: usize, path: Vec<Pos>, target: usize, kind: crate::bb25::special::Spec },
    /// BB2025: move along `path`, then throw (`kick`: Kick Team-mate) the adjacent team-mate
    /// `thrown` at square `to`.
    Throw { pid: usize, path: Vec<Pos>, thrown: usize, to: Pos, kick: bool },
    /// BB2025 Hail Mary Pass at an empty square (move along `path` first).
    HailMary { pid: usize, path: Vec<Pos>, to: Pos },
    /// BB2025: `base` with choices made in advance for what may happen during it (follow up or
    /// not, where to push with Grab, Wrestle, Hit and Run, Give and Go, Fumblerooski, rushing
    /// with a Ball & Chain). `base` without a wrapper uses the default choices.
    Opt { base: Box<Action>, opt: crate::bb25::options::Opt },
    /// BB2025 Bombardier: throw a bomb at square `to`.
    Bomb { pid: usize, to: Pos },
    /// BB2025 Ball & Chain: the player's only action.
    Chain { pid: usize },
    /// BB2025: move along `path`, then punt the ball.
    Punt { pid: usize, path: Vec<Pos> },
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub turnovers: [u32; 2],
    pub knockdowns_caused: [u32; 2],
    pub casualties_caused: [u32; 2],
    pub passes: [u32; 2],
    pub completions: [u32; 2],
}

#[derive(Clone)]
pub struct GameState {
    pub players: Vec<Player>,
    pub teams: [TeamState; 2],
    pub grid: Vec<i16>,
    pub ball: Ball,
    pub half: u8,
    /// 0..16 within the half; team turns alternate starting with the receiving team.
    pub turn_in_half: u8,
    pub active: usize,
    pub first_half_kicker: usize,
    pub global_turn: u16,
    pub game_over: bool,
    pub rng: SmallRng,
    pub log: Option<Vec<String>>,
    pub stats: Stats,
    pub actions_taken: u32,
    /// When set, dice are forced/enumerated instead of sampled (used by expectimax).
    pub enum_ctl: Option<Box<EnumCtl>>,
    pub(crate) turnover: bool,
    pub(crate) td: Option<usize>,
    /// BB2016 weather (see `bb16::W_*`) and FAME per team.
    pub weather: u8,
    pub fame: [i32; 2],
    /// BB2025 (see `bb25`): Cheering Fans (an extra assist on the team's first block of its next
    /// turn), re-roll count before a Brilliant Coaching re-roll (lost at the end of the drive),
    /// Dodgy Snack (player, original MA, AV), Pro used in this activation.
    pub cheer: [bool; 2],
    pub rr_cap: [i32; 2],
    pub snack: Option<(usize, i32, i32)>,
    pub(crate) pro_used: bool,
    /// BB2025, within one action: a player who failed Bloodlust (must bite a Thrall), and whether
    /// the ball now arriving is bouncing (no Diving Catch).
    pub(crate) hungry: Option<usize>,
    pub(crate) bouncing: bool,
    /// BB2025, within one action: the choices declared with it (`Action::Opt`).
    pub(crate) opt: crate::bb25::options::Opt,
}

/// d6 test: natural 1 fails, natural 6 succeeds, otherwise roll >= target.
#[inline]
pub fn p_test(target: i32) -> f32 {
    ((7 - target.clamp(2, 6)) as f32) / 6.0
}
#[inline]
pub fn p_with_rr(p: f32, rr: bool) -> f32 {
    if rr { 1.0 - (1.0 - p) * (1.0 - p) } else { p }
}

/// Block die faces: 1 attacker down, 2 both down, 3-4 push, 5 defender stumbles, 6 defender down.
/// Returns (attacker_down, defender_down, push) for a face.
#[inline]
pub fn block_effect(face: u8, att_block: bool, def_block: bool, def_dodge: bool, att_tackle: bool) -> (bool, bool, bool) {
    match face {
        1 => (true, false, false),
        2 => (!att_block, !def_block, false),
        3 | 4 => (false, false, true),
        5 => {
            if def_dodge && !att_tackle {
                (false, false, true)
            } else {
                (false, true, true)
            }
        }
        _ => (false, true, true),
    }
}
#[inline]
pub fn block_value(e: (bool, bool, bool)) -> i32 {
    (if e.1 { 3 } else { 0 }) + (if e.2 { 1 } else { 0 }) - (if e.0 { 5 } else { 0 })
}

/// P(2d6 = s)
#[inline]
pub fn pmf2d6(s: i32) -> f32 {
    if (2..=12).contains(&s) { (6 - (s - 7).abs()) as f32 / 36.0 } else { 0.0 }
}
/// P(2d6 >= t)
#[inline]
pub fn p2d6_ge(t: i32) -> f32 {
    (t.max(2)..=12).map(pmf2d6).sum()
}

/// One random draw made while enumerating outcomes.
#[derive(Clone, Debug)]
pub struct Draw {
    pub probs: Vec<f32>,
    pub choice: u16,
    pub collapsed: bool,
}

/// Controls dice during outcome enumeration: draws listed in `script` are forced,
/// later draws take the first option whose path probability stays >= eps
/// (or, if none does, the most likely option, "collapsed" with no probability cost).
#[derive(Clone, Debug, Default)]
pub struct EnumCtl {
    pub script: Vec<(u16, bool)>,
    pub pos: usize,
    pub trace: Vec<Draw>,
    pub prob: f64,
    pub eps: f64,
}

impl GameState {
    pub fn new(home: &TeamDef, away: &TeamDef, seed: u64, verbose: bool) -> Self {
        let mut players = vec![];
        for (t, def) in [home, away].iter().enumerate() {
            for p in &def.players {
                let id = players.len();
                players.push(Player {
                    id,
                    team: t,
                    name: intern(&p.name),
                    position: intern(&p.position),
                    ma: p.ma,
                    st: p.st,
                    ag: p.ag,
                    pa: p.pa,
                    av: p.av,
                    skills: p.skills,
                    pos: None,
                    status: Status::Reserve,
                    activated: false,
                    flags: 0,
                    shadows: 0,
                });
            }
        }
        let cap = |t: usize| -> Option<usize> {
            let off = if t == 0 { 0 } else { home.players.len() };
            [home, away][t].players.iter().position(|p| p.captain).map(|i| i + off)
        };
        let caps = [cap(0), cap(1)];
        let mk = |d: &TeamDef| TeamState {
            captain: None,
            name: intern(&d.name),
            race: intern(&d.race),
            rerolls: d.rerolls,
            rerolls_left: d.rerolls,
            score: 0,
            blitz_used: false,
            pass_used: false,
            handoff_used: false,
            reroll_used: false,
            secure_used: false,
            foul_used: false,
            ttm_used: false,
            ktm_used: false,
            bomb_used: false,
            raised: false,
        };
        let mut rng = SmallRng::seed_from_u64(seed);
        let kicker = rng.gen_range(0..2);
        let mut teams = [mk(home), mk(away)];
        if rules().bb2025 {
            teams[0].captain = caps[0];
            teams[1].captain = caps[1];
        }
        let mut gs = GameState {
            players,
            teams,
            grid: vec![-1; NSQ],
            ball: Ball::Out,
            half: 1,
            turn_in_half: 0,
            active: 1 - kicker,
            first_half_kicker: kicker,
            global_turn: 0,
            game_over: false,
            rng,
            log: if verbose { Some(vec![]) } else { None },
            stats: Stats::default(),
            actions_taken: 0,
            enum_ctl: None,
            turnover: false,
            td: None,
            weather: 0,
            fame: [0, 0],
            cheer: [false; 2],
            rr_cap: [i32::MAX; 2],
            snack: None,
            pro_used: false,
            hungry: None,
            bouncing: false,
            opt: Default::default(),
        };
        if rules().bb2016 {
            gs.pregame16();
        } else if rules().bb2025 {
            gs.pregame25();
        }
        gs.note(|| "=== First half ===".to_string());
        gs.kickoff(kicker);
        gs.active = 1 - kicker;
        gs.begin_turn();
        gs
    }

    // ------------------------------------------------------------------ helpers

    #[inline]
    pub(crate) fn note<F: FnOnce() -> String>(&mut self, f: F) {
        if let Some(l) = self.log.as_mut() {
            l.push(f());
        }
    }
    /// Exact, compact encoding of everything that affects the future of the game
    /// (used as the key of the value tables and the exact solver).
    /// The side not moving has its "activated" and "used this turn" flags reset before they can
    /// matter, so they are left out (key version 2); version 1 kept them (for comparisons only).
    pub fn key(&self) -> Vec<u8> {
        let v1 = KEY_V1.load(std::sync::atomic::Ordering::Relaxed);
        let mut k = Vec::with_capacity(16 + self.players.len() * 3);
        k.extend_from_slice(&[self.active as u8, self.half, self.turn_in_half, self.game_over as u8]);
        for (ti, t) in self.teams.iter().enumerate() {
            let mut flags = (t.blitz_used as u8) | (t.pass_used as u8) << 1 | (t.handoff_used as u8) << 2 | (t.reroll_used as u8) << 3
                | (t.foul_used as u8) << 4 | (t.ttm_used as u8) << 5 | (t.ktm_used as u8) << 6 | (t.bomb_used as u8) << 7;
            if !v1 && ti != self.active {
                flags = 0;
            }
            k.extend_from_slice(&[t.score as u8, t.rerolls_left as u8, flags]);
        }
        match self.ball {
            Ball::Held(p) => k.extend_from_slice(&[1, p as u8, 0]),
            Ball::Loose(p) => k.extend_from_slice(&[2, p.x as u8, p.y as u8]),
            Ball::Out => k.extend_from_slice(&[0, 0, 0]),
        }
        for p in &self.players {
            let (x, y) = p.pos.map_or((255, 255), |q| (q.x as u8, q.y as u8));
            let st = match p.status {
                Status::Standing => 0,
                Status::Prone => 1,
                Status::Stunned(s) => 2 + (s < self.global_turn) as u8,
                Status::Reserve => 4,
                Status::Ko => 5,
                Status::Cas => 6,
            };
            let act = p.activated && (v1 || p.team == self.active);
            k.extend_from_slice(&[x, y, st | (p.flags & 15) << 3 | (act as u8) << 7]);
        }
        if rules().bb2016 {
            k.push(self.weather);
        } else if rules().bb2025 {
            k.push(self.weather);
            k.push(self.cheer[0] as u8 | (self.cheer[1] as u8) << 1 | ((self.rr_cap[0] != i32::MAX) as u8) << 2 | ((self.rr_cap[1] != i32::MAX) as u8) << 3);
            k.push(self.snack.map(|s| s.0 as u8 + 1).unwrap_or(0));
            k.push(self.teams[self.active].secure_used as u8);
            for t in &self.teams {
                k.extend_from_slice(&team_tag(t.name).to_le_bytes());
            }
        }
        k
    }

    /// Key shared by a position and its mirror image (the smaller of the two) when `SYM` is on.
    pub fn canon_key(&self) -> Vec<u8> {
        let k = self.key();
        if sym_on() {
            let m = mirror_key(&k);
            if m < k {
                return m;
            }
        }
        k
    }

    /// Under `--sym`, replace the position by its symmetry-class representative, so that the
    /// engine's tie-breaks (equally safe paths, push squares) are always made in the same frame.
    /// Call only at decision points (between actions).
    pub fn canonicalize(&mut self) {
        if sym_on() {
            let k = self.key();
            let m = mirror_key(&k);
            if m < k {
                let log = self.log.take();
                *self = self.from_key(&m);
                self.log = log;
            }
        }
    }

    /// The position reflected across the long axis.
    pub fn mirrored(&self) -> GameState {
        self.from_key(&mirror_key(&self.key()))
    }

    /// The representative (canonical) position of this one's symmetry class.
    pub fn canonical(&self) -> std::borrow::Cow<'_, GameState> {
        if sym_on() {
            let k = self.key();
            let m = mirror_key(&k);
            if m < k {
                return std::borrow::Cow::Owned(self.from_key(&m));
            }
        }
        std::borrow::Cow::Borrowed(self)
    }

    /// Rebuild a position from its key, using `self` (same teams) as the template.
    pub fn from_key(&self, k: &[u8]) -> GameState {
        let mut g = self.clone();
        g.log = None;
        g.active = k[0] as usize;
        g.half = k[1];
        g.turn_in_half = k[2];
        g.game_over = k[3] != 0;
        for t in 0..2 {
            let o = 4 + 3 * t;
            g.teams[t].score = k[o] as i32;
            g.teams[t].rerolls_left = k[o + 1] as i32;
            let fl = k[o + 2];
            g.teams[t].blitz_used = fl & 1 != 0;
            g.teams[t].pass_used = fl & 2 != 0;
            g.teams[t].handoff_used = fl & 4 != 0;
            g.teams[t].reroll_used = fl & 8 != 0;
            g.teams[t].foul_used = fl & 16 != 0;
            g.teams[t].ttm_used = fl & 32 != 0;
            g.teams[t].ktm_used = fl & 64 != 0;
            g.teams[t].bomb_used = fl & 128 != 0;
        }
        g.ball = match k[10] {
            1 => Ball::Held(k[11] as usize),
            2 => Ball::Loose(Pos::new(k[11] as i32, k[12] as i32)),
            _ => Ball::Out,
        };
        g.grid.iter_mut().for_each(|c| *c = -1);
        for (i, p) in g.players.iter_mut().enumerate() {
            let o = 13 + 3 * i;
            let (x, y, b) = (k[o], k[o + 1], k[o + 2]);
            p.activated = b & 0x80 != 0;
            p.flags = (b >> 3) & 15;
            p.status = match b & 7 {
                0 => Status::Standing,
                1 => Status::Prone,
                2 => Status::Stunned(u16::MAX),
                3 => Status::Stunned(0),
                4 => Status::Reserve,
                5 => Status::Ko,
                _ => Status::Cas,
            };
            p.pos = if x == 255 { None } else { Some(Pos::new(x as i32, y as i32)) };
            if let Some(q) = p.pos {
                g.grid[q.idx()] = i as i16;
            }
        }
        g.global_turn = 1;
        g
    }

    pub fn take_log(&mut self) -> Vec<String> {
        self.log.as_mut().map(std::mem::take).unwrap_or_default()
    }
    pub(crate) fn pname(&self, pid: usize) -> String {
        let p = &self.players[pid];
        format!("{}({})", p.name, if p.team == 0 { "H" } else { "A" })
    }
    #[inline]
    pub(crate) fn d6(&mut self) -> i32 {
        self.rng.gen_range(1..=6)
    }
    /// Draw an outcome index from `probs`, either sampled or forced by the enumerator.
    pub fn draw(&mut self, probs: &[f32]) -> usize {
        if let Some(ctl) = self.enum_ctl.as_mut() {
            let i = ctl.pos;
            ctl.pos += 1;
            let (choice, collapsed) = if i < ctl.script.len() {
                (ctl.script[i].0 as usize, ctl.script[i].1)
            } else {
                let pr = ctl.prob;
                let eps = ctl.eps;
                match probs.iter().position(|&p| p > 0.0 && pr * p as f64 >= eps) {
                    Some(j) => (j, false),
                    None => (probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0, true),
                }
            };
            if !collapsed {
                ctl.prob *= probs[choice] as f64;
            }
            ctl.trace.push(Draw { probs: probs.to_vec(), choice: choice as u16, collapsed });
            return choice;
        }
        let r: f32 = self.rng.r#gen();
        let mut acc = 0.0;
        for (i, p) in probs.iter().enumerate() {
            acc += p;
            if r < acc {
                return i;
            }
        }
        probs.iter().rposition(|&p| p > 0.0).unwrap_or(0)
    }
    #[inline]
    pub(crate) fn roll_ok(&mut self, target: i32) -> bool {
        let p = p_test(target);
        self.draw(&[1.0 - p, p]) == 1
    }

    /// Every distinct outcome of `a` with its probability. Branches whose probability
    /// falls below `eps` are folded into their most likely continuation.
    pub fn outcomes(&self, a: &Action, eps: f64, max_out: usize) -> Vec<(GameState, f64)> {
        let mut out: Vec<(GameState, f64)> = vec![];
        let mut script: Vec<(u16, bool)> = vec![];
        loop {
            let mut s = self.clone();
            s.log = None;
            s.enum_ctl = Some(Box::new(EnumCtl { script: script.clone(), pos: 0, trace: vec![], prob: 1.0, eps }));
            s.apply(a);
            let ctl = s.enum_ctl.take().unwrap();
            out.push((s, ctl.prob));
            if out.len() >= max_out {
                break;
            }
            let tr = &ctl.trace;
            let mut pre = vec![1.0f64; tr.len() + 1];
            for (i, d) in tr.iter().enumerate() {
                pre[i + 1] = pre[i] * if d.collapsed { 1.0 } else { d.probs[d.choice as usize] as f64 };
            }
            let mut next = None;
            'outer: for i in (0..tr.len()).rev() {
                let d = &tr[i];
                if d.collapsed {
                    continue;
                }
                for j in (d.choice as usize + 1)..d.probs.len() {
                    if d.probs[j] > 0.0 && pre[i] * d.probs[j] as f64 >= eps {
                        next = Some((i, j));
                        break 'outer;
                    }
                }
            }
            match next {
                None => break,
                Some((i, j)) => {
                    script = tr[..i].iter().map(|d| (d.choice, d.collapsed)).collect();
                    script.push((j as u16, false));
                }
            }
        }
        let tot: f64 = out.iter().map(|o| o.1).sum();
        for o in out.iter_mut() {
            o.1 /= tot;
        }
        out
    }

    /// Distribution of the chosen block result (attacker_down, defender_down, push).
    pub fn block_dist(&self, att: usize, ap: Pos, def: usize) -> Vec<((bool, bool, bool), f32)> {
        if rules().bb2025 {
            use crate::bb25::block::Fate;
            let mut out: Vec<((bool, bool, bool), f32)> = vec![];
            for (e, p) in self.block_dist25(att, ap, def, false, 0) {
                let k = (e.att != Fate::Up, e.def != Fate::Up, e.push);
                match out.iter_mut().find(|o| o.0 == k) {
                    Some(o) => o.1 += p,
                    None => out.push((k, p)),
                }
            }
            return out;
        }
        let (n, mine) = self.block_dice(att, ap, def);
        let a = &self.players[att];
        let d = &self.players[def];
        let (ab, db, dd, tk) = (a.has(skill::BLOCK), d.has(skill::BLOCK), d.has(skill::DODGE), a.has(skill::TACKLE));
        let total = 6usize.pow(n as u32);
        let mut out: Vec<((bool, bool, bool), f32)> = vec![];
        for c in 0..total {
            let mut x = c;
            let mut best: Option<((bool, bool, bool), i32)> = None;
            for _ in 0..n {
                let e = block_effect((x % 6) as u8 + 1, ab, db, dd, tk);
                x /= 6;
                let v = block_value(e);
                if best.map_or(true, |(_, bv)| if mine { v > bv } else { v < bv }) {
                    best = Some((e, v));
                }
            }
            let e = best.unwrap().0;
            match out.iter_mut().find(|o| o.0 == e) {
                Some(o) => o.1 += 1.0 / total as f32,
                None => out.push((e, 1.0 / total as f32)),
            }
        }
        out
    }
    pub fn can_team_reroll(&self, team: usize) -> bool {
        // BB2025: no limit per turn; BB2016 and earlier: one per turn
        team == self.active && self.teams[team].rerolls_left > 0 && (rules().bb2025 || !self.teams[team].reroll_used)
    }
    /// Spend a team re-roll for player `pid` (check `can_team_reroll` first). Returns whether the
    /// die may be re-rolled: BB2025 Loner (X+) loses the re-roll on a D6 below X, and while the
    /// Team Captain is on the pitch a natural 6 gives the re-roll back.
    pub(crate) fn team_reroll(&mut self, pid: usize) -> bool {
        let team = self.players[pid].team;
        self.teams[team].rerolls_left -= 1;
        self.teams[team].reroll_used = true;
        self.note(|| "  (team reroll)".into());
        if !rules().bb2025 {
            return true;
        }
        if let Some(c) = self.teams[team].captain {
            if self.players[c].pos.is_some() && self.draw(&[5.0 / 6.0, 1.0 / 6.0]) == 1 {
                self.teams[team].rerolls_left += 1;
                self.note(|| "  (the Team Captain makes it free)".into());
            }
        }
        let loner = if self.players[pid].has(skill::LONER_3) { 3 } else if self.players[pid].has(skill::LONER_4) { 4 } else { 0 };
        if loner > 0 && !self.roll_ok(loner) {
            let n = self.pname(pid);
            self.note(|| format!("  {n} is a Loner: the re-roll is lost"));
            return false;
        }
        true
    }
    /// Roll with an optional skill reroll, then a team reroll if one is available.
    pub(crate) fn test(&mut self, target: i32, skill_rr: bool, pid: usize, team_rr: bool) -> bool {
        if self.roll_ok(target) {
            return true;
        }
        if skill_rr && self.roll_ok(target) {
            return true;
        }
        let team = self.players[pid].team;
        if team_rr && self.can_team_reroll(team) {
            return self.team_reroll(pid) && self.roll_ok(target);
        }
        false
    }

    /// Which x column a team scores in.
    #[inline]
    pub fn target_x(team: usize) -> i32 {
        if team == 0 { w() - 1 } else { 0 }
    }
    /// Distance travelled toward the team's scoring end zone (0..25).
    #[inline]
    pub fn progress(team: usize, p: Pos) -> i32 {
        if team == 0 { p.x } else { w() - 1 - p.x }
    }
    #[inline]
    pub fn in_endzone(team: usize, p: Pos) -> bool {
        p.x == Self::target_x(team)
    }
    #[inline]
    pub fn at(&self, p: Pos) -> Option<usize> {
        let v = self.grid[p.idx()];
        if v >= 0 { Some(v as usize) } else { None }
    }
    pub fn carrier(&self) -> Option<usize> {
        if let Ball::Held(p) = self.ball { Some(p) } else { None }
    }
    pub fn ball_pos(&self) -> Option<Pos> {
        match self.ball {
            Ball::Held(p) => self.players[p].pos,
            Ball::Loose(p) => Some(p),
            Ball::Out => None,
        }
    }
    /// Number of standing players not on `team` adjacent to `pos`, ignoring player `ex`.
    pub fn opp_tz_ex(&self, pos: Pos, team: usize, ex: usize) -> i32 {
        let mut n = 0;
        for d in DIRS {
            let q = pos.add(d);
            if !q.on_pitch() {
                continue;
            }
            if let Some(o) = self.at(q) {
                let pl = &self.players[o];
                if o != ex && pl.team != team && pl.status == Status::Standing && pl.flags & flag::DISTRACTED == 0 {
                    n += 1;
                }
            }
        }
        n
    }
    #[inline]
    pub fn opp_tz(&self, pos: Pos, team: usize) -> i32 {
        self.opp_tz_ex(pos, team, usize::MAX)
    }
    /// Standing team-mates of `team` adjacent to `pos`, ignoring `ex`.
    pub fn friends_adj(&self, pos: Pos, team: usize, ex: usize) -> i32 {
        let mut n = 0;
        for d in DIRS {
            let q = pos.add(d);
            if q.on_pitch() {
                if let Some(o) = self.at(q) {
                    let pl = &self.players[o];
                    if o != ex && pl.team == team && pl.status == Status::Standing {
                        n += 1;
                    }
                }
            }
        }
        n
    }
    pub fn activatable(&self, pid: usize) -> bool {
        let p = &self.players[pid];
        p.team == self.active && !p.activated && p.pos.is_some() && matches!(p.status, Status::Standing | Status::Prone)
    }
    /// Turn number (1..=8) of the active team within the current half.
    pub fn team_turn(&self) -> u8 {
        self.turn_in_half / 2 + 1
    }

    pub(crate) fn move_player(&mut self, pid: usize, to: Pos) {
        if let Some(from) = self.players[pid].pos {
            self.grid[from.idx()] = -1;
        }
        self.grid[to.idx()] = pid as i16;
        self.players[pid].pos = Some(to);
    }
    pub(crate) fn remove_player(&mut self, pid: usize, status: Status) {
        if let Some(from) = self.players[pid].pos {
            self.grid[from.idx()] = -1;
        }
        self.players[pid].pos = None;
        self.players[pid].status = status;
    }

    // ------------------------------------------------------------- turn flow

    fn begin_turn(&mut self) {
        let a = self.active;
        for p in self.players.iter_mut().filter(|p| p.team == a) {
            p.activated = false;
        }
        for p in self.players.iter_mut() {
            p.shadows = 0;
        }
        let t = &mut self.teams[a];
        t.blitz_used = false;
        t.pass_used = false;
        t.handoff_used = false;
        t.reroll_used = false;
        t.secure_used = false;
        t.foul_used = false;
        t.ttm_used = false;
        t.ktm_used = false;
        t.bomb_used = false;
        let (tt, half, name) = (self.team_turn(), self.half, self.teams[a].name);
        self.note(|| format!("--- Half {half}, turn {tt}: {name} ---"));
    }

    pub(crate) fn end_turn(&mut self) {
        if rules().bb2025 {
            self.end_turn25();
        }
        if rules().bb2025 && self.td.is_none() && !self.turnover {
            // a carrier who forgoes activation can be Stalling too
            if let Ball::Held(c) = self.ball {
                if self.players[c].team == self.active && !self.players[c].activated && self.can_score_free(c) {
                    self.crowd_takes_action(c);
                }
            }
        }
        let a = self.active;
        let g = self.global_turn;
        for p in self.players.iter_mut().filter(|p| p.team == a) {
            if let Status::Stunned(s) = p.status {
                if s < g {
                    p.status = Status::Prone;
                }
            }
        }
        if self.turnover {
            self.stats.turnovers[a] += 1;
            self.note(|| "  TURNOVER".into());
        }
        self.global_turn += 1;
        self.turn_in_half += 1;
        if let Some(scorer) = self.td.take() {
            if rules().bb2025 && scorer != a {
                // scored in the opponent's turn: the scorers skip their next turn
                self.global_turn += 1;
                self.turn_in_half += 1;
            }
            if self.turn_in_half < 2 * rules().turns {
                self.kickoff(scorer);
                self.active = 1 - scorer;
                self.begin_turn();
                return;
            }
        }
        if self.turn_in_half >= 2 * rules().turns {
            if self.half < rules().halves {
                self.half += 1;
                self.turn_in_half = 0;
                for t in self.teams.iter_mut() {
                    t.rerolls_left = t.rerolls;
                }
                self.note(|| "=== Second half ===".into());
                let kicker = 1 - self.first_half_kicker;
                self.kickoff(kicker);
                self.active = 1 - kicker;
                self.begin_turn();
            } else {
                self.game_over = true;
                let (a, b) = (self.teams[0].score, self.teams[1].score);
                self.note(|| format!("=== Full time: {a} - {b} ==="));
            }
            return;
        }
        self.active = 1 - self.active;
        self.begin_turn();
    }

    // -------------------------------------------------------------- kick-off

    fn kickoff(&mut self, kicker: usize) {
        let heated = if rules().bb2016 { self.heat16() } else if rules().bb2025 { self.end_of_drive25() } else { vec![] };
        let receiver = 1 - kicker;
        self.ball = Ball::Out;
        for i in 0..self.players.len() {
            match self.players[i].status {
                Status::Standing | Status::Prone | Status::Stunned(_) => self.remove_player(i, Status::Reserve),
                Status::Ko => {
                    if self.d6() >= 4 {
                        self.players[i].status = Status::Reserve;
                    }
                }
                _ => {}
            }
        }
        if rules().bb2016 {
            self.kickoff16(kicker, &heated);
            return;
        }
        if rules().bb2025 {
            self.kickoff25(kicker, &heated);
            return;
        }
        if rules().mini {
            self.setup_mini(0);
            self.setup_mini(1);
            self.ball = Ball::Loose(Pos::new(w() / 2, h() / 2));
            return;
        }
        self.setup(kicker, false);
        self.setup(receiver, true);
        // Kick: aim deep into the receiving half, then scatter d6 squares.
        let depth = self.rng.gen_range(4..=10);
        let ty = self.rng.gen_range(2..=12);
        let tx = if receiver == 0 { 12 - depth } else { 13 + depth };
        let d = DIRS[self.rng.gen_range(0..8)];
        let dist = self.d6();
        let land = Pos::new(tx + d.0 * dist, ty + d.1 * dist);
        let in_rh = |p: Pos| p.on_pitch() && if receiver == 0 { p.x <= 12 } else { p.x >= 13 };
        let (kn, rn) = (self.teams[kicker].name, self.teams[receiver].name);
        self.note(|| format!("{kn} kick off to {rn}"));
        if !in_rh(land) {
            self.touchback(receiver);
            return;
        }
        self.ball_arrives(land, 0, 0);
        if let Ball::Loose(p) = self.ball {
            if !in_rh(p) {
                self.touchback(receiver);
            }
        }
    }

    pub(crate) fn touchback(&mut self, receiver: usize) {
        // Give the ball to the receiving player furthest from the line of scrimmage.
        let best = self
            .players
            .iter()
            .filter(|p| p.team == receiver && p.standing())
            .min_by_key(|p| Self::progress(receiver, p.pos.unwrap()))
            .map(|p| p.id);
        match best {
            Some(pid) => {
                self.ball = Ball::Held(pid);
                let n = self.pname(pid);
                self.note(|| format!("  touchback: ball given to {n}"));
            }
            None => self.ball = Ball::Loose(Pos::new(if receiver == 0 { 6 } else { 19 }, 7)),
        }
    }

    /// Mini set-up: each team in a column just in front of its own end zone, spread evenly.
    fn setup_mini(&mut self, team: usize) {
        let avail: Vec<usize> = self.players.iter().filter(|p| p.team == team && p.status == Status::Reserve).map(|p| p.id).collect();
        let n = avail.len() as i32;
        let x = if team == 0 { 1 } else { w() - 2 };
        for (k, &pid) in avail.iter().enumerate() {
            let y = ((k as i32 + 1) * h()) / (n + 1);
            self.move_player(pid, Pos::new(x, y.clamp(0, h() - 1)));
            self.players[pid].status = Status::Standing;
        }
    }

    fn setup(&mut self, team: usize, receiving: bool) {
        // (depth behind the line of scrimmage, y). First three are on the line.
        const DEF: [(i32, i32); 11] =
            [(0, 6), (0, 7), (0, 8), (1, 3), (1, 11), (2, 5), (2, 9), (3, 1), (3, 13), (5, 7), (8, 7)];
        const OFF: [(i32, i32); 11] =
            [(0, 6), (0, 7), (0, 8), (1, 3), (1, 11), (3, 5), (3, 9), (4, 7), (6, 2), (6, 12), (9, 7)];
        let slots = if receiving { &OFF } else { &DEF };
        let mut avail: Vec<usize> =
            self.players.iter().filter(|p| p.team == team && p.status == Status::Reserve).map(|p| p.id).collect();
        // Strong, armoured players up front; ball handlers and fast players at the back.
        let front = |p: &Player| -> i32 {
            let ball = (p.has(skill::SURE_HANDS) || p.has(skill::CATCH) || p.has(skill::PASS)) as i32;
            p.st * 30 + p.av * 5 + if p.has(skill::BLOCK) { 10 } else { 0 } - ball * 40 - p.ma * 3
        };
        avail.sort_by_key(|&i| -front(&self.players[i]));
        for (k, &pid) in avail.iter().take(11).enumerate() {
            let (d, y) = slots[k];
            let x = if team == 0 { 12 - d } else { 13 + d };
            self.move_player(pid, Pos::new(x, y));
            self.players[pid].status = Status::Standing;
        }
    }

    // ------------------------------------------------------------------ ball

    /// The ball arrives at `p` (from a kick, bounce, pass or throw-in).
    pub(crate) fn ball_arrives(&mut self, p: Pos, catch_mod: i32, depth: u32) {
        if depth > 12 {
            let q = Pos::new(p.x.clamp(0, w() - 1), p.y.clamp(0, h() - 1));
            self.ball = if self.at(q).is_none() { Ball::Loose(q) } else { Ball::Loose(Pos::new(w() / 2, h() / 2)) };
            if let Ball::Loose(b) = self.ball {
                if self.at(b).is_some() {
                    self.ball = Ball::Out;
                    let c = self.players.iter().find(|pl| pl.standing()).map(|pl| pl.id);
                    if let Some(c) = c {
                        self.ball = Ball::Held(c);
                    }
                }
            }
            return;
        }
        if !p.on_pitch() {
            self.throw_in(p, depth);
            return;
        }
        if rules().bb2025 {
            let b = std::mem::take(&mut self.bouncing);
            self.arrive25(p, catch_mod, depth, b);
            return;
        }
        match self.at(p) {
            Some(pid) => {
                if self.players[pid].status == Status::Standing {
                    let team = self.players[pid].team;
                    let target = self.players[pid].ag + self.opp_tz(p, team) + catch_mod + self.rain();
                    let catch = self.players[pid].has(skill::CATCH);
                    if self.test(target, catch, pid, false) {
                        self.ball = Ball::Held(pid);
                        let n = self.pname(pid);
                        self.note(|| format!("  {n} catches the ball"));
                        return;
                    }
                    let n = self.pname(pid);
                    self.note(|| format!("  {n} fails to catch"));
                }
                self.ball = Ball::Loose(p);
                self.bounce(p, depth + 1);
            }
            None => self.ball = Ball::Loose(p),
        }
    }

    pub(crate) fn bounce(&mut self, from: Pos, depth: u32) {
        let d = DIRS[self.draw(&[0.125; 8])];
        // BB2016: catching a bouncing ball has no +1, so it is one harder than an accurate pass.
        let m = if rules().edition() { 1 } else { 0 };
        let to = from.add(d);
        if rules().edition() && !to.on_pitch() && depth <= 12 {
            // thrown in from the last square on the pitch (as botbowl)
            self.throw_in16(from, depth);
            return;
        }
        self.bouncing = rules().bb2025;
        self.ball_arrives(to, m, depth);
    }

    /// BB2016 throw-in as botbowl plays it: from the edge square `from`, a D3 picks one of the
    /// three directions into the pitch (in corners: along either edge or the diagonal), then the
    /// ball travels 2d6 squares one step at a time; if it leaves the pitch again it is thrown in
    /// again from the last square on it. It lands like a bouncing ball: caught if on a standing
    /// player, otherwise it bounces.
    pub(crate) fn throw_in16(&mut self, from: Pos, depth: u32) {
        let (ww, hh) = (w(), h());
        if depth > 12 {
            self.ball_arrives(from, 1, depth + 13);
            return;
        }
        let (cx, cy) = (from.x == 0 || from.x == ww - 1, from.y == 0 || from.y == hh - 1);
        let inx = if from.x == 0 { 1 } else { -1 };
        let iny = if from.y == 0 { 1 } else { -1 };
        let opts: [(i32, i32); 3] = if cx && cy {
            [(inx, 0), (inx, iny), (0, iny)]
        } else if cy {
            [(-1, iny), (0, iny), (1, iny)]
        } else if cx {
            [(inx, -1), (inx, 0), (inx, 1)]
        } else {
            // not on an edge (should not happen): straight towards the middle
            let d = if from.y < hh / 2 { 1 } else { -1 };
            [(0, d), (0, d), (0, d)]
        };
        let (dx, dy) = opts[self.draw(&[1.0 / 3.0; 3])];
        let sums: Vec<f32> = (2..=12).map(pmf2d6).collect();
        let dist = self.draw(&sums) as i32 + 2;
        let mut p = from;
        for _ in 0..dist {
            let q = Pos::new(p.x + dx, p.y + dy);
            if !q.on_pitch() {
                self.note(|| "  the throw-in goes out again".into());
                self.throw_in16(p, depth + 1);
                return;
            }
            p = q;
        }
        self.note(|| "  crowd throws the ball back in".into());
        if self.at(p).is_some() {
            self.ball_arrives(p, 1, depth + 1);
        } else {
            self.ball = Ball::Loose(p);
            self.bounce(p, depth + 1);
        }
    }

    pub(crate) fn throw_in(&mut self, out: Pos, depth: u32) {
        let e = Pos::new(out.x.clamp(0, w() - 1), out.y.clamp(0, h() - 1));
        if rules().edition() {
            self.throw_in16(e, depth);
            return;
        }
        let dx = if out.x < 0 { 1 } else if out.x >= w() { -1 } else { 0 };
        let mut dy = if out.y < 0 { 1 } else if out.y >= h() { -1 } else { 0 };
        if dx == 0 && dy == 0 {
            dy = if e.y < h() / 2 { 1 } else { -1 };
        }
        let sums: Vec<f32> = (2..=12).map(pmf2d6).collect();
        let dist = self.draw(&sums) as i32 + 2;
        let wob = self.draw(&[1.0 / 3.0; 3]) as i32 - 1;
        let t = Pos::new(
            (e.x + dx * dist + if dx == 0 { wob * dist / 2 } else { 0 }).clamp(0, w() - 1),
            (e.y + dy * dist + if dy == 0 { wob * dist / 2 } else { 0 }).clamp(0, h() - 1),
        );
        self.note(|| "  crowd throws the ball back in".into());
        let m = if rules().bb2016 { 1 } else { 0 };
        self.ball_arrives(t, m, depth + 1);
    }

    // ----------------------------------------------------------- knock-downs

    /// Knock a player down: armour roll, injury roll, ball bounce, turnover check.
    pub(crate) fn knock_down(&mut self, pid: usize, mighty_blow: bool) {
        if rules().bb2025 {
            self.knock_down25(pid, crate::bb25::injury::Hit { mb: mighty_blow, ..Default::default() });
            return;
        }
        let Some(p) = self.players[pid].pos else { return };
        let team = self.players[pid].team;
        self.players[pid].status = Status::Prone;
        if team == self.active {
            self.turnover = true;
        }
        self.stats.knockdowns_caused[1 - team] += 1;
        let had_ball = self.ball == Ball::Held(pid);
        if !rules().injuries {
            let n = self.pname(pid);
            self.note(|| format!("  {n} is knocked down"));
            if had_ball {
                self.ball = Ball::Loose(p);
                self.bounce(p, 0);
            }
            return;
        }
        let av = self.players[pid].av;
        let outright = p2d6_ge(av);
        let by_mb = if mighty_blow { pmf2d6(av - 1) } else { 0.0 };
        let k = self.draw(&[1.0 - outright - by_mb, by_mb, outright]);
        let broken = k > 0;
        let mb = mighty_blow && k == 2;
        let n = self.pname(pid);
        if broken {
            let b = if mb { 1 } else { 0 };
            let ts = self.players[pid].has(skill::THICK_SKULL);
            let p_cas = p2d6_ge(10 - b);
            let p_stun = 1.0 - p2d6_ge(8 - b) + if ts { pmf2d6(8 - b) } else { 0.0 };
            let inj = self.draw(&[p_stun, 1.0 - p_stun - p_cas, p_cas]);
            if inj == 0 {
                self.players[pid].status = Status::Stunned(self.global_turn);
                self.note(|| format!("  {n} is knocked down and stunned"));
            } else if inj == 1 {
                self.remove_player(pid, Status::Ko);
                self.note(|| format!("  {n} is knocked out"));
            } else {
                self.remove_player(pid, Status::Cas);
                self.stats.casualties_caused[1 - team] += 1;
                self.note(|| format!("  {n} is a CASUALTY"));
            }
        } else {
            self.note(|| format!("  {n} is knocked down (armour holds)"));
        }
        if had_ball {
            self.ball = Ball::Loose(p);
            self.bounce(p, 0);
        }
    }

    // ------------------------------------------------------------- movement

    /// Returns the movement allowance left after the path, or None if the player fell / failed a pickup.
    fn exec_move(&mut self, pid: usize, path: &[Pos]) -> Option<i32> {
        let team = self.players[pid].team;
        let mut budget = self.players[pid].ma;
        if self.players[pid].status == Status::Prone {
            self.players[pid].status = Status::Standing;
            budget -= 3;
            let n = self.pname(pid);
            self.note(|| format!("  {n} stands up"));
        }
        let mut dodge_rr = self.players[pid].has(skill::DODGE);
        let mut feet_rr = self.players[pid].has(skill::SURE_FEET);
        let ag = self.players[pid].ag;
        for (i, &next) in path.iter().enumerate() {
            let cur = self.players[pid].pos.unwrap();
            let step = i as i32 + 1;
            if step > budget {
                let gfi = self.gfi_target();
                let ok = if self.roll_ok(gfi) {
                    true
                } else if feet_rr {
                    feet_rr = false;
                    self.roll_ok(gfi)
                } else if self.can_team_reroll(team) {
                    self.team_reroll(pid) && self.roll_ok(gfi)
                } else if self.pro_reroll(pid) {
                    self.roll_ok(gfi)
                } else {
                    false
                };
                if !ok {
                    self.move_player(pid, next);
                    let n = self.pname(pid);
                    self.note(|| format!("  {n} trips while rushing"));
                    self.knock_down(pid, false);
                    return None;
                }
            }
            if self.opp_tz(cur, team) > 0 {
                let target = ag + self.opp_tz(next, team);
                // BB2025: no Dodge re-roll when leaving a square marked by a player with Tackle
                let tackled = rules().bb2025 && self.tackler_marks(cur, team);
                let ok = if self.roll_ok(target) {
                    true
                } else if dodge_rr && !tackled {
                    dodge_rr = false;
                    self.roll_ok(target)
                } else if self.can_team_reroll(team) {
                    self.team_reroll(pid) && self.roll_ok(target)
                } else if self.pro_reroll(pid) {
                    self.roll_ok(target)
                } else {
                    false
                };
                if !ok {
                    self.move_player(pid, next);
                    let n = self.pname(pid);
                    self.note(|| format!("  {n} fails a dodge"));
                    self.knock_down(pid, false);
                    return None;
                }
            }
            self.move_player(pid, next);
        }
        let dest = self.players[pid].pos.unwrap();
        if !path.is_empty() {
            let n = self.pname(pid);
            self.note(|| format!("  {n} moves to ({},{})", dest.x, dest.y));
        }
        if self.ball == Ball::Loose(dest) {
            let target = ag + self.opp_tz(dest, team) + self.rain();
            let sh = self.players[pid].has(skill::SURE_HANDS);
            let n = self.pname(pid);
            if rules().bb2025 && self.secure_the_ball(pid, dest, target, sh) {
                return Some(0);
            }
            if self.test(target, sh, pid, true) || (rules().bb2025 && self.pro_reroll(pid) && self.roll_ok(target)) {
                self.ball = Ball::Held(pid);
                self.note(|| format!("  {n} picks up the ball"));
            } else {
                self.note(|| format!("  {n} fails to pick up the ball"));
                self.bounce(dest, 0);
                self.turnover = true;
                return None;
            }
        }
        Some(budget - path.len() as i32)
    }

    // --------------------------------------------------------------- blocks

    /// Number of block dice and whether the attacker chooses, with the attacker standing at `ap`.
    pub fn block_dice(&self, att: usize, ap: Pos, def: usize) -> (i32, bool) {
        if rules().bb2025 {
            return self.block_dice25(att, ap, def, 0);
        }
        let (at, dt) = (self.players[att].team, self.players[def].team);
        let dp = self.players[def].pos.unwrap();
        let assists = |helper_team: usize, near: Pos, excl_opp: usize| -> i32 {
            let mut n = 0;
            for d in DIRS {
                let q = near.add(d);
                if !q.on_pitch() {
                    continue;
                }
                if let Some(h) = self.at(q) {
                    if h == att || h == def {
                        continue;
                    }
                    let hp = &self.players[h];
                    if hp.team != helper_team || hp.status != Status::Standing {
                        continue;
                    }
                    if hp.has(skill::GUARD) || self.opp_tz_ex(q, helper_team, excl_opp) == 0 {
                        n += 1;
                    }
                }
            }
            n
        };
        let a = self.players[att].st + assists(at, dp, def) + (rules().bb2025 && self.cheer[at]) as i32;
        let d = self.players[def].st + assists(dt, ap, att);
        if a == d {
            (1, true)
        } else if a > d {
            (if a > 2 * d { 3 } else { 2 }, true)
        } else {
            (if d > 2 * a { 3 } else { 2 }, false)
        }
    }

    fn exec_block(&mut self, att: usize, def: usize) {
        let ap = self.players[att].pos.unwrap();
        let (n, att_chooses) = self.block_dice(att, ap, def);
        // the Cheering Fans assist is for the first block only
        let at = self.players[att].team;
        self.cheer[at] = false;
        let ab = self.players[att].has(skill::BLOCK);
        let db = self.players[def].has(skill::BLOCK);
        let dd = self.players[def].has(skill::DODGE);
        let tk = self.players[att].has(skill::TACKLE);
        let team = self.players[att].team;
        let _ = (ab, db, dd, tk);
        let dist = self.block_dist(att, ap, def);
        let probs: Vec<f32> = dist.iter().map(|d| d.1).collect();
        let pick = |gs: &mut GameState| -> (bool, bool, bool) { dist[gs.draw(&probs)].0 };
        let mut eff = pick(self);
        if block_value(eff) < 0 && self.can_team_reroll(team) && self.team_reroll(att) {
            eff = pick(self);
        }
        let (an, dn) = (self.pname(att), self.pname(def));
        self.note(|| {
            let r = match eff {
                (true, true, _) => "both down",
                (true, false, _) => "attacker down",
                (false, true, _) => "defender down",
                (false, false, true) => "push",
                _ => "nothing happens",
            };
            format!("  {an} blocks {dn} ({}{} dice): {r}", n, if att_chooses { "" } else { " defender-chooses" })
        });
        let (att_down, def_down, push) = eff;
        if push {
            let dp = self.players[def].pos.unwrap();
            let pushed = self.push(ap, def);
            if pushed && self.players[att].status == Status::Standing && self.at(dp).is_none() {
                self.move_player(att, dp); // follow up
                if self.ball == Ball::Loose(dp) {
                    self.bounce(dp, 0);
                }
            }
        }
        if def_down && self.players[def].pos.is_some() {
            let mb = self.players[att].has(skill::MIGHTY_BLOW);
            self.knock_down(def, mb);
        }
        if att_down {
            self.knock_down(att, false);
        }
    }

    /// Push the defender one square away from `ap`. Returns true if the defender left its square.
    fn push(&mut self, ap: Pos, def: usize) -> bool {
        if self.players[def].has(skill::STAND_FIRM) {
            return false;
        }
        let dp = self.players[def].pos.unwrap();
        let (dx, dy) = ((dp.x - ap.x).signum(), (dp.y - ap.y).signum());
        let cands: [(i32, i32); 3] = if dx != 0 && dy != 0 {
            [(dx, dy), (dx, 0), (0, dy)]
        } else if dx != 0 {
            [(dx, 0), (dx, 1), (dx, -1)]
        } else {
            [(0, dy), (1, dy), (-1, dy)]
        };
        let squares: Vec<Pos> = cands.iter().map(|&d| dp.add(d)).collect();
        let empty: Vec<Pos> = squares.iter().copied().filter(|q| q.on_pitch() && self.at(*q).is_none()).collect();
        if let Some(&to) = empty.iter().min_by_key(|q| q.y.min(h() - 1 - q.y)) {
            self.move_player(def, to);
            if self.ball == Ball::Loose(to) {
                self.bounce(to, 0);
            }
            return true;
        }
        if let Some(&out) = squares.iter().find(|q| !q.on_pitch()) {
            // Crowd surf: straight to an injury roll.
            let had_ball = self.ball == Ball::Held(def);
            let p_cas = p2d6_ge(10);
            let p_res = 1.0 - p2d6_ge(8);
            let inj = if rules().injuries { self.draw(&[p_res, 1.0 - p_res - p_cas, p_cas]) } else { 0 };
            let team = self.players[def].team;
            let n = self.pname(def);
            if inj == 0 {
                self.remove_player(def, Status::Reserve);
                self.note(|| format!("  {n} is pushed into the crowd"));
            } else if inj == 1 {
                self.remove_player(def, Status::Ko);
                self.note(|| format!("  {n} is pushed into the crowd and knocked out"));
            } else {
                self.remove_player(def, Status::Cas);
                self.stats.casualties_caused[1 - team] += 1;
                self.note(|| format!("  {n} is pushed into the crowd: CASUALTY"));
            }
            if had_ball {
                self.ball = Ball::Out;
                // BB2016 (botbowl): thrown in from the carrier's last square on the pitch
                self.throw_in(if rules().edition() { dp } else { out }, 0);
            }
            if rules().bb2025 && team == self.active {
                self.turnover = true;
            }
            return true;
        }
        if rules().edition() {
            // Chain push: every square is occupied. Push the occupant of the preferred square
            // first (from the defender's square), then move the defender in.
            if let Some(&to) = squares.iter().filter(|q| q.on_pitch()).min_by_key(|q| q.y.min(h() - 1 - q.y)) {
                if let Some(occ) = self.at(to) {
                    if self.push(dp, occ) && self.at(to).is_none() {
                        self.move_player(def, to);
                        if self.ball == Ball::Loose(to) {
                            self.bounce(to, 0);
                        }
                        return true;
                    }
                }
            }
        }
        false
    }

    // ------------------------------------------------------- pass / hand-off

    pub fn pass_band(d: f32) -> Option<i32> {
        if d <= 3.5 {
            Some(0)
        } else if d <= 6.5 {
            Some(1)
        } else if d <= 10.5 {
            Some(2)
        } else if d <= 13.5 {
            Some(3)
        } else {
            None
        }
    }

    fn exec_pass(&mut self, pid: usize, target: usize) {
        let team = self.players[pid].team;
        let tp = self.players[pid].pos.unwrap();
        let rp = self.players[target].pos.unwrap();
        let b16 = rules().bb2016;
        let band = if b16 { Self::pass_band16(tp, rp).unwrap_or(3) } else { Self::pass_band(tp.euclid(rp)).unwrap_or(3) };
        let tz = self.opp_tz(tp, team) + if b16 { self.sunny() } else { 0 };
        let pa = if self.players[pid].pa == 0 { 6 } else { self.players[pid].pa };
        self.stats.passes[team] += 1;
        if b16 && self.intercept16(pid, tp, rp) {
            return;
        }
        let b25 = rules().bb2025;
        let tz = tz + if b25 { self.sunny() } else { 0 };
        let eval = |r: i32| -> u8 {
            if r == 6 {
                2
            } else if r == 1 || (b16 && r + 1 - band - tz <= 1) || (b25 && r - band - tz <= 1) {
                0
            } else if r - band - tz >= pa {
                2
            } else {
                1
            }
        };
        let mut pr = [0.0f32; 3];
        for r in 1..=6 {
            pr[eval(r) as usize] += 1.0 / 6.0;
        }
        let mut res = self.draw(&pr) as u8;
        if res < 2 && self.players[pid].has(skill::PASS) {
            res = self.draw(&pr) as u8;
        } else if res < 2 && self.can_team_reroll(team) {
            if self.team_reroll(pid) {
                res = self.draw(&pr) as u8;
            }
        } else if res < 2 && b25 && self.pro_reroll(pid) {
            res = self.draw(&pr) as u8;
        }
        let (a, b) = (self.pname(pid), self.pname(target));
        if b25 && res > 0 && self.intercept25(pid, tp, rp, res == 2) {
            self.stats.completions[team] += 0;
            self.turnover = true;
            return;
        }
        self.ball = Ball::Loose(tp);
        match res {
            0 => {
                self.note(|| format!("  {a} FUMBLES the pass"));
                self.bounce(tp, 0);
            }
            2 => {
                self.note(|| format!("  {a} throws an accurate pass to {b}"));
                self.ball_arrives(rp, 0, 0);
            }
            _ => {
                self.note(|| format!("  {a}'s pass to {b} is inaccurate"));
                let mut p = rp;
                for _ in 0..3 {
                    p = p.add(DIRS[self.draw(&[0.125; 8])]);
                }
                self.ball_arrives(p, 1, 0);
            }
        }
        match self.ball {
            Ball::Held(h) if self.players[h].team == team => self.stats.completions[team] += 1,
            _ => self.turnover = true,
        }
    }

    fn exec_handoff(&mut self, pid: usize, target: usize) {
        let team = self.players[pid].team;
        let rp = self.players[target].pos.unwrap();
        let target_n = self.players[target].ag + self.opp_tz(rp, team) + self.rain();
        let catch = self.players[target].has(skill::CATCH);
        let (a, b) = (self.pname(pid), self.pname(target));
        if self.test(target_n, catch, target, true) {
            self.ball = Ball::Held(target);
            self.note(|| format!("  {a} hands off to {b}"));
        } else {
            self.note(|| format!("  {b} drops the hand-off from {a}"));
            self.ball = Ball::Loose(rp);
            self.bounce(rp, 0);
            self.turnover = true;
        }
    }

    // ---------------------------------------------------------------- apply

    pub fn apply(&mut self, action: &Action) {
        if rules().bb2025 {
            self.apply25(action);
            return;
        }
        if self.game_over {
            return;
        }
        self.actions_taken += 1;
        self.turnover = false;
        self.pro_used = false;
        let team = self.active;
        let mut end = false;
        // BB2025 stalling: the carrier could score without rolling dice at the start of its activation
        let staller = match (rules().bb2025, self.ball, action) {
            (true, Ball::Held(c), Action::Move { pid, .. } | Action::Block { pid, .. } | Action::Blitz { pid, .. })
                if *pid == c && self.players[c].team == team && self.can_score_free(c) => Some(c),
            _ => None,
        };
        match action {
            Action::EndTurn => end = true,
            Action::Move { pid, path } => {
                self.players[*pid].activated = true;
                self.exec_move(*pid, path);
            }
            Action::Block { pid, target } => {
                self.players[*pid].activated = true;
                self.exec_block(*pid, *target);
            }
            Action::Blitz { pid, path, target } => {
                self.players[*pid].activated = true;
                self.teams[team].blitz_used = true;
                let n = self.pname(*pid);
                self.note(|| format!("  {n} blitzes"));
                if let Some(left) = self.exec_move(*pid, path) {
                    let ok_pos = match (self.players[*pid].pos, self.players[*target].pos) {
                        (Some(a), Some(b)) => a.dist(b) == 1 && self.players[*target].standing(),
                        _ => false,
                    };
                    if ok_pos && self.players[*pid].standing() && !self.turnover {
                        let can = if left >= 1 {
                            true
                        } else {
                            let rr = self.players[*pid].has(skill::SURE_FEET);
                            self.test(2, rr, *pid, true)
                        };
                        if can {
                            self.exec_block(*pid, *target);
                        } else {
                            self.note(|| "  trips while rushing to block".into());
                            self.knock_down(*pid, false);
                        }
                    }
                }
            }
            Action::Pass { pid, path, target } => {
                self.players[*pid].activated = true;
                self.teams[team].pass_used = true;
                let moved = path.is_empty() || (self.exec_move(*pid, path).is_some() && !self.turnover);
                if moved && self.ball == Ball::Held(*pid) && self.players[*pid].standing() && self.players[*target].standing() {
                    self.exec_pass(*pid, *target);
                }
            }
            Action::HandOff { pid, path, target } => {
                self.players[*pid].activated = true;
                self.teams[team].handoff_used = true;
                if self.exec_move(*pid, path).is_some() && !self.turnover {
                    let adj = match (self.players[*pid].pos, self.players[*target].pos) {
                        (Some(a), Some(b)) => a.dist(b) == 1,
                        _ => false,
                    };
                    if adj && self.ball == Ball::Held(*pid) && self.players[*target].standing() {
                        self.exec_handoff(*pid, *target);
                    }
                }
            }
            // BB2025 actions go through apply25
            _ => end = true,
        }
        // Touchdown check: a standing ball carrier in the end zone they attack.
        if let Ball::Held(c) = self.ball {
            let p = &self.players[c];
            if p.standing() && Self::in_endzone(p.team, p.pos.unwrap()) {
                let t = p.team;
                self.teams[t].score += 1;
                self.td = Some(t);
                let n = self.pname(c);
                let (a, b) = (self.teams[0].score, self.teams[1].score);
                self.note(|| format!("  TOUCHDOWN by {n}! ({a} - {b})"));
                end = true;
                self.turnover = false;
                if rules().end_on_td {
                    self.game_over = true;
                    self.td = None;
                    return;
                }
            }
        }
        if let Some(c) = staller {
            if self.td.is_none() && !self.turnover && self.ball == Ball::Held(c) && self.players[c].standing() {
                self.crowd_takes_action(c);
            }
        }
        // Hard cap to guarantee termination even with odd agents.
        if self.actions_taken > 4000 {
            self.game_over = true;
            return;
        }
        if end || self.turnover || self.td.is_some() {
            self.end_turn();
        }
    }
}
