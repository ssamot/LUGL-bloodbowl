//! Bots and the game runner: random, the stock (hand-written) bot, and the learned agent.

use crate::actions::{legal_actions, Cand};
use crate::features::{self, ix, AF, AF_OWN};
use crate::game::*;
use crate::learn::{Agent, AgentCfg};
use crate::render;
use crate::roster::TeamDef;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::sync::Arc;
use rayon::prelude::*;

#[derive(Clone)]
pub enum Bot {
    Random,
    /// The hand-written comparison bot.
    Stock,
    /// The learned agent: expectimax over its value function (the Deep Sets network), greedy.
    Agent(Arc<Agent>),
}

impl Bot {
    pub fn parse(s: &str, acfg: &AgentCfg) -> Result<Bot, String> {
        match s {
            "random" => Ok(Bot::Random),
            "stock" | "scripted" => Ok(Bot::Stock),
            _ if s.starts_with("agent:") => {
                // agent:F.net[,depth=2][,width=4][,minp=0.05][,opp]
                let mut parts = s[6..].split(',');
                let mut a = Agent::load(parts.next().unwrap_or(""), *acfg)?;
                for o in parts {
                    match o.split_once('=') {
                        Some(("depth", v)) => a.search.depth = v.parse().map_err(|_| format!("bad {o}"))?,
                        Some(("width", v)) => a.search.width = v.parse().map_err(|_| format!("bad {o}"))?,
                        Some(("minp", v)) => a.search.min_p = v.parse().map_err(|_| format!("bad {o}"))?,
                        None if o == "opp" => a.search.opp_only = true,
                        _ => return Err(format!("unknown agent option '{o}' (depth=, width=, minp=, opp)")),
                    }
                }
                Ok(Bot::Agent(Arc::new(a)))
            }
            _ => Err(format!("unknown bot '{s}' (use random, stock or agent:model.net)")),
        }
    }
    pub fn name(&self) -> String {
        match self {
            Bot::Random => "random".into(),
            Bot::Stock => "stock".into(),
            Bot::Agent(_) => "agent".into(),
        }
    }
}

/// The stock bot: a hand-written heuristic over per-action features.
pub fn scripted_value(f: &[f32]) -> f32 {
    if f[ix::END] > 0.5 {
        return 0.0;
    }
    let p = f[ix::P_OK];
    let risk = 1.0 - p;
    let have = f[AF_OWN + 4] > 0.5;
    let theirs = f[AF_OWN + 5] > 0.5;
    let loose = f[AF_OWN + 6] > 0.5;
    let mut v;
    if f[ix::MOVE] > 0.5 {
        v = -0.3;
        if f[ix::TD] > 0.0 {
            v += 25.0 * f[ix::TD];
        }
        if f[ix::PICKUP] > 0.5 {
            v += 9.0 * p;
        }
        if f[ix::CARRIER] > 0.5 {
            v += 1.1 * f[ix::BALL_PROG] * 10.0 + 0.4 * f[ix::DEST_FRIENDS] * 4.0 - 0.8 * f[ix::DEST_TZ] * 4.0 + 0.6;
        } else {
            if have {
                let d = f[ix::DIST_OWN_CARRIER] * 26.0;
                if d <= 1.5 {
                    v += 1.6;
                } else if d <= 3.5 {
                    v += 0.8;
                }
                v += 1.0 * f[ix::DEST_PROG];
            }
            if loose {
                v += -0.5 * f[ix::D_BALL_DELTA] * 10.0;
            }
            if theirs {
                v += 3.0 * f[ix::MARK_CARRIER] + 0.8 * f[ix::GOAL_SIDE] - 0.25 * f[ix::D_BALL_DELTA] * 10.0;
            }
            if f[ix::MARK_CARRIER] < 0.5 {
                v -= 0.3 * f[ix::DEST_TZ] * 4.0;
            }
        }
        v -= 7.0 * risk;
    } else if f[ix::BLOCK] > 0.5 {
        let tc = f[ix::TARGET_CARRIER];
        v = 2.5 * f[ix::P_DEF_DOWN] - 6.0 * f[ix::P_ATT_DOWN] + 4.0 * tc * f[ix::P_DEF_DOWN] + 0.5;
        if f[ix::DICE] < 0.0 {
            v -= 1.5;
        }
        if f[ix::CARRIER] > 0.5 {
            v -= 4.0; // never risk the ball on a block
        }
    } else if f[ix::BLITZ] > 0.5 {
        let tc = f[ix::TARGET_CARRIER] > 0.5;
        let pm = p / (1.0 - f[ix::P_ATT_DOWN]).max(0.05);
        v = if tc { 9.0 } else { 2.0 } * f[ix::P_DEF_DOWN] * pm - 6.0 * risk - if tc { 0.0 } else { 0.8 };
    } else {
        // pass / hand-off
        let gain = f[ix::BALL_PROG] * 10.0;
        v = 25.0 * f[ix::TD] + 0.7 * gain * p - 8.0 * risk - if f[ix::PASS] > 0.5 { 1.0 } else { 0.3 };
        if gain < 2.0 && f[ix::TD] == 0.0 {
            v -= 2.0;
        }
    }
    v
}

/// Choose and return an action for the side to move.
pub fn decide(bot: &Bot, gs: &GameState, rng: &mut SmallRng) -> Action {
    match bot {
        Bot::Random => {
            let c = legal_actions(gs);
            c[rng.gen_range(0..c.len())].action.clone()
        }
        Bot::Stock => {
            let c = legal_actions(gs);
            let sf = features::state_features(gs, gs.active);
            let mut f = vec![0.0f32; AF];
            let mut best = (f32::MIN, 0);
            for (i, cand) in c.iter().enumerate() {
                // a declared choice is worth its action, minus a little (the defaults are kept)
                let (cand, tie) = match &cand.action {
                    Action::Opt { base, .. } => (&Cand { action: (**base).clone(), p_move: cand.p_move }, 0.01),
                    _ => (cand, 0.0),
                };
                let v = -tie + if matches!(cand.action, Action::EndTurn | Action::Move { .. } | Action::Block { .. } | Action::Blitz { .. } | Action::Pass { .. } | Action::HandOff { .. }) {
                    features::action_features(gs, &sf, cand, &mut f);
                    scripted_value(&f)
                } else {
                    crate::bb25::stock::stock_value(gs, cand)
                };
                if v > best.0 {
                    best = (v, i);
                }
            }
            c[best.1].action.clone()
        }
        Bot::Agent(a) => a.choose(gs),
    }
}

pub struct GameOut {
    pub score: [i32; 2],
    #[allow(dead_code)]
    pub stats: Stats,
    pub log: Vec<String>,
}

pub fn play_game(home: &TeamDef, away: &TeamDef, bots: [&Bot; 2], seed: u64, verbose: bool) -> GameOut {
    let mut gs = GameState::new(home, away, seed, verbose);
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut log = vec![];
    let mut last_turn = (255u8, 255u8);
    while !gs.game_over {
        if verbose {
            log.extend(gs.take_log());
            if (gs.half, gs.turn_in_half) != last_turn {
                last_turn = (gs.half, gs.turn_in_half);
                log.push(render::board(&gs));
            }
        }
        let a = decide(bots[gs.active], &gs, &mut rng);
        gs.apply(&a);
    }
    if verbose {
        log.extend(gs.take_log());
    }
    GameOut { score: [gs.teams[0].score, gs.teams[1].score], stats: gs.stats.clone(), log }
}

/// One full game as frames for `bridge/gif.py --film` (the same drawing as botbowl games): a
/// frame after every action, in the JSON layout of gif.py's `Film` (players as [team, x, y, up,
/// stunned, letter, number, has acted], ball [x, y, carried], score, half, turns, side to move,
/// re-rolls, caption, hold in ms).
pub fn film_game(home: &TeamDef, away: &TeamDef, bots: [&Bot; 2], seed: u64) -> (serde_json::Value, [i32; 2]) {
    use serde_json::json;
    let mut gs = GameState::new(home, away, seed, false);
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut frames = vec![];
    let mut snap = |gs: &GameState, caption: &str, hold: u32| {
        let mut nr = [0usize; 2];
        let players: Vec<_> = gs
            .players
            .iter()
            .filter_map(|p| {
                nr[p.team] += 1;
                let q = p.pos?;
                let (up, stunned) = match p.status {
                    Status::Standing => (true, false),
                    Status::Prone => (false, false),
                    _ => (false, true),
                };
                let letter = p.position.chars().next().unwrap_or('?').to_string();
                Some(json!([p.team, q.x, q.y, up, stunned, letter, nr[p.team], p.activated]))
            })
            .collect();
        let ball = match gs.ball {
            Ball::Loose(b) => json!([b.x, b.y, false]),
            Ball::Held(c) => gs.players[c].pos.map_or(serde_json::Value::Null, |q| json!([q.x, q.y, true])),
            Ball::Out => serde_json::Value::Null,
        };
        let t = gs.team_turn();
        frames.push(json!({"players": players, "ball": ball, "score": [gs.teams[0].score, gs.teams[1].score],
            "half": gs.half, "turns": [t, t], "active": if gs.game_over { serde_json::Value::Null } else { json!(gs.active) },
            "rerolls": [gs.teams[0].rerolls_left, gs.teams[1].rerolls_left], "weather": "", "caption": caption, "hold": hold}));
    };
    snap(&gs, "", 1200);
    while !gs.game_over {
        let a = decide(bots[gs.active], &gs, &mut rng);
        let (score, turn, half, down) = ([gs.teams[0].score, gs.teams[1].score], gs.turn_in_half, gs.half, gs.players.iter().filter(|p| p.pos.is_some() && p.status != Status::Standing).count());
        gs.apply(&a);
        let down2 = gs.players.iter().filter(|p| p.pos.is_some() && p.status != Status::Standing).count();
        let (cap, hold) = if [gs.teams[0].score, gs.teams[1].score] != score {
            ("Touchdown!", 2500)
        } else if gs.half != half {
            ("Half time", 1500)
        } else if gs.turn_in_half != turn {
            ("", 600)
        } else if down2 > down {
            ("Knocked down", 700)
        } else {
            ("", 380)
        };
        snap(&gs, cap, hold);
    }
    snap(&gs, "Final", 4000);
    let short = |b: &Bot| {
        let n = b.name();
        if n.starts_with("agent") { "network".to_string() } else { n }
    };
    let names = [format!("{} ({})", home.race, short(bots[0])), format!("{} ({})", away.race, short(bots[1]))];
    (json!({"names": names, "frames": frames}), [gs.teams[0].score, gs.teams[1].score])
}

/// How a bot plays, for debugging (`blood_bowl_rl diag`): per game and side, decisions, the kinds
/// of action chosen, turns ended with players who could still act, turnovers, touchdowns.
#[derive(Default, Clone)]
pub struct Diag {
    pub games: usize,
    pub decisions: usize,
    pub kinds: std::collections::BTreeMap<String, usize>,
    pub team_turns: usize,
    pub early_end: usize,
    pub turnovers: usize,
    pub td_for: i64,
    pub td_against: i64,
    pub wins: usize,
    pub draws: usize,
    /// (network value of a position for the diagnosed side, final touchdown difference minus the
    /// current one), by the side it played (home 0, away 1)
    pub vals: [Vec<(f32, f32)>; 2],
}

pub fn action_kind(a: &Action) -> String {
    match a {
        Action::Opt { base, .. } => action_kind(base),
        _ => format!("{a:?}").split([' ', '{', '(']).next().unwrap_or("?").to_string(),
    }
}

/// `bots[0]` is diagnosed; it plays home in even games. `pairs` gives the teams of each game.
pub fn diagnose(pairs: &[(TeamDef, TeamDef)], bots: [&Bot; 2], games: usize, seed: u64) -> Diag {
    let one = |g: usize| -> Diag {
        let (h, a) = &pairs[g % pairs.len()];
        let me = g % 2;
        let mut gs = GameState::new(h, a, seed + g as u64, false);
        let mut rng = SmallRng::seed_from_u64(seed ^ (g as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut d = Diag { games: 1, ..Default::default() };
        let mut last_turn = (usize::MAX, -1);
        let mut vs: Vec<(f32, i32)> = vec![];
        while !gs.game_over {
            let side = gs.active;
            let bot = if side == me { bots[0] } else { bots[1] };
            if let (true, Bot::Agent(ag)) = (side == me && d.decisions % 4 == 0, bots[0]) {
                if ag.model.trained() {
                    vs.push((ag.model.eval_state(&gs, me), gs.teams[me].score - gs.teams[1 - me].score));
                }
            }
            let act = decide(bot, &gs, &mut rng);
            if side == me {
                d.decisions += 1;
                *d.kinds.entry(action_kind(&act)).or_default() += 1;
                let key = (gs.half as usize, gs.team_turn() as i32);
                if key != last_turn {
                    d.team_turns += 1;
                    last_turn = key;
                }
                if matches!(act, Action::EndTurn) {
                    let can = gs.players.iter().any(|p| p.team == me && p.pos.is_some() && !p.activated && p.status == Status::Standing);
                    d.early_end += can as usize;
                }
            }
            let was_end = matches!(act, Action::EndTurn);
            gs.apply(&act);
            if side == me && !was_end && !gs.game_over && gs.active != side {
                d.turnovers += 1;
            }
        }
        let (f, o) = (gs.teams[me].score, gs.teams[1 - me].score);
        d.td_for = f as i64;
        d.td_against = o as i64;
        d.wins = (f > o) as usize;
        d.draws = (f == o) as usize;
        d.vals[me] = vs.into_iter().map(|(v, cur)| (v, (f - o - cur) as f32)).collect();
        d
    };
    let parts: Vec<Diag> = (0..games).into_par_iter().map(one).collect();
    let mut t = Diag::default();
    for p in parts {
        t.games += p.games;
        t.decisions += p.decisions;
        for (k, v) in p.kinds {
            *t.kinds.entry(k).or_default() += v;
        }
        t.team_turns += p.team_turns;
        t.early_end += p.early_end;
        t.turnovers += p.turnovers;
        t.td_for += p.td_for;
        t.td_against += p.td_against;
        t.wins += p.wins;
        t.draws += p.draws;
        for k in 0..2 {
            t.vals[k].extend(p.vals[k].iter().copied());
        }
    }
    t
}
