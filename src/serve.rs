//! `serve`: the Rust half of the botbowl bridge. Reads one botbowl position per line (JSON, in
//! this engine's coordinates; see bridge/bbbridge.py), writes the chosen activation as one JSON
//! line. The Python side plays it out step by step as botbowl actions.

use crate::agents::{decide, Bot};
use crate::game::*;
use crate::roster::TeamDef;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};

#[derive(Deserialize)]
pub struct SnapTeam {
    pub score: i32,
    pub rerolls: i32,
    pub reroll_used: bool,
    pub blitz_used: bool,
    pub pass_used: bool,
    pub handoff_used: bool,
}

#[derive(Deserialize)]
pub struct SnapPlayer {
    pub pid: usize,
    pub x: Option<i32>,
    pub y: Option<i32>,
    /// standing, prone, stunned, reserve, ko, cas
    pub status: String,
    pub used: bool,
}

#[derive(Deserialize)]
pub struct Snapshot {
    pub half: u8,
    pub turn_in_half: u8,
    pub active: usize,
    pub weather: u8,
    pub teams: [SnapTeam; 2],
    pub players: Vec<SnapPlayer>,
    /// "held" (with ball_pid), "loose" (with ball_x, ball_y) or "out"
    pub ball: String,
    pub ball_pid: Option<usize>,
    pub ball_x: Option<i32>,
    pub ball_y: Option<i32>,
    #[serde(default)]
    pub seed: u64,
}

#[derive(Serialize)]
pub struct Reply {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub pid: Option<usize>,
    pub path: Vec<[i32; 2]>,
    pub target: Option<usize>,
}

/// Build this engine's state from a botbowl snapshot, using `template` (same teams).
pub fn from_snapshot(template: &GameState, s: &Snapshot) -> GameState {
    let mut g = template.clone();
    g.log = None;
    g.enum_ctl = None;
    g.game_over = false;
    g.half = s.half;
    g.turn_in_half = s.turn_in_half;
    g.active = s.active;
    g.weather = s.weather;
    g.global_turn = 100;
    g.actions_taken = 0;
    g.turnover = false;
    g.td = None;
    for t in 0..2 {
        let st = &s.teams[t];
        g.teams[t].score = st.score;
        g.teams[t].rerolls_left = st.rerolls;
        g.teams[t].reroll_used = st.reroll_used;
        g.teams[t].blitz_used = st.blitz_used;
        g.teams[t].pass_used = st.pass_used;
        g.teams[t].handoff_used = st.handoff_used;
    }
    g.grid.iter_mut().for_each(|c| *c = -1);
    for p in g.players.iter_mut() {
        p.pos = None;
        p.status = Status::Reserve;
        p.activated = false;
    }
    for sp in &s.players {
        let Some(p) = g.players.get_mut(sp.pid) else { continue };
        p.activated = sp.used;
        p.status = match sp.status.as_str() {
            "standing" => Status::Standing,
            "prone" => Status::Prone,
            "stunned" => Status::Stunned(100),
            "ko" => Status::Ko,
            "cas" => Status::Cas,
            _ => Status::Reserve,
        };
        if let (Some(x), Some(y)) = (sp.x, sp.y) {
            if matches!(p.status, Status::Standing | Status::Prone | Status::Stunned(_)) {
                p.pos = Some(Pos::new(x, y));
            }
        }
    }
    for i in 0..g.players.len() {
        if let Some(q) = g.players[i].pos {
            g.grid[q.idx()] = i as i16;
        }
    }
    g.ball = match s.ball.as_str() {
        "held" => Ball::Held(s.ball_pid.unwrap_or(0)),
        "loose" => Ball::Loose(Pos::new(s.ball_x.unwrap_or(13), s.ball_y.unwrap_or(7))),
        _ => Ball::Out,
    };
    g
}

fn path_of(p: &[Pos]) -> Vec<[i32; 2]> {
    p.iter().map(|q| [q.x, q.y]).collect()
}

pub fn reply_of(a: &Action) -> Reply {
    match a {
        Action::EndTurn => Reply { kind: "end_turn", pid: None, path: vec![], target: None },
        Action::Move { pid, path } => Reply { kind: "move", pid: Some(*pid), path: path_of(path), target: None },
        Action::Block { pid, target } => Reply { kind: "block", pid: Some(*pid), path: vec![], target: Some(*target) },
        Action::Blitz { pid, path, target } => Reply { kind: "blitz", pid: Some(*pid), path: path_of(path), target: Some(*target) },
        Action::Pass { pid, path, target } => Reply { kind: "pass", pid: Some(*pid), path: path_of(path), target: Some(*target) },
        Action::HandOff { pid, path, target } => Reply { kind: "handoff", pid: Some(*pid), path: path_of(path), target: Some(*target) },
        // BB2025 only (the bridge plays BB2016)
        _ => Reply { kind: "end_turn", pid: None, path: vec![], target: None },
    }
}

/// `{"check": {"result": "ok"|"turnover"|"td", "after": snapshot (for ok)}}`: what botbowl did
/// with the last action this process chose.
#[derive(Deserialize)]
struct CheckMsg {
    check: CheckBody,
}

#[derive(Deserialize)]
struct CheckBody {
    result: String,
    after: Option<Snapshot>,
}

fn kind_of(a: &Action, g: &GameState) -> String {
    let base = match a {
        Action::EndTurn => "end_turn",
        Action::Move { .. } => "move",
        Action::Block { .. } => "block",
        Action::Blitz { .. } => "blitz",
        Action::Pass { .. } => "pass",
        Action::HandOff { .. } => "handoff",
        _ => "bb2025",
    };
    // a move that picks up the ball is its own kind (the pick-up roll)
    if let (Action::Move { path, .. }, Ball::Loose(b)) = (a, g.ball) {
        if path.contains(&b) {
            return "move+pickup".into();
        }
    }
    base.into()
}

fn status_code(p: &Player) -> &'static str {
    match (p.pos, p.status) {
        (Some(_), Status::Standing) => "standing",
        (Some(_), Status::Prone) => "prone",
        (Some(_), Status::Stunned(_)) => "stunned",
        _ => "off",
    }
}

/// What the check compares: players' squares and states, ball, re-rolls, score.
fn signature(g: &GameState) -> String {
    let mut s = String::new();
    for p in &g.players {
        let c = status_code(p);
        if c != "off" {
            let q = p.pos.unwrap();
            s += &format!("{}:{},{},{};", p.id, q.x, q.y, c);
        }
    }
    s += &format!("{:?}|{}|{}|{}|{}", g.ball, g.teams[0].rerolls_left, g.teams[1].rerolls_left, g.teams[0].score, g.teams[1].score);
    s
}

/// Differences between a predicted state and the actual one, as (tag, text).
fn differences(pred: &GameState, act: &GameState) -> Vec<(String, String)> {
    let mut d = vec![];
    for (a, b) in pred.players.iter().zip(&act.players) {
        let (sa, sb) = (status_code(a), status_code(b));
        if sa == "off" && sb == "off" {
            continue;
        }
        if a.pos != b.pos {
            let f = |p: Option<Pos>| p.map(|q| format!("({},{})", q.x, q.y)).unwrap_or("off".into());
            d.push(("position".into(), format!("player {} at {} (predicted {})", a.id, f(b.pos), f(a.pos))));
        } else if sa != sb {
            d.push((format!("status {sa}->{sb}"), format!("player {} {} (predicted {})", a.id, sb, sa)));
        }
    }
    let ball = |g: &GameState| match g.ball {
        Ball::Held(c) => format!("held by {c}"),
        Ball::Loose(q) => format!("loose at ({},{})", q.x, q.y),
        Ball::Out => "out".into(),
    };
    if ball(pred) != ball(act) {
        d.push(("ball".into(), format!("ball {} (predicted {})", ball(act), ball(pred))));
    }
    for t in 0..2 {
        if pred.teams[t].rerolls_left != act.teams[t].rerolls_left {
            d.push(("rerolls".into(), format!("team {t} rerolls {} (predicted {})", act.teams[t].rerolls_left, pred.teams[t].rerolls_left)));
        }
        if pred.teams[t].score != act.teams[t].score {
            d.push(("score".into(), format!("team {t} score {} (predicted {})", act.teams[t].score, pred.teams[t].score)));
        }
    }
    d
}

/// Compare what botbowl did with the outcomes this engine predicts for the action.
fn check(template: &GameState, before: &GameState, a: &Action, body: &CheckBody) -> serde_json::Value {
    let m = before.active;
    let outs = before.outcomes(a, 1e-4, 4096);
    let (mut p_ok, mut p_to, mut p_td) = (0.0, 0.0, 0.0);
    let mut oks = vec![];
    for (s, p) in outs {
        // the turn ended iff the global turn counter moved (at the end of a half the next
        // drive can start with the same team to move)
        let ended = s.global_turn != before.global_turn || s.game_over;
        if s.teams[m].score > before.teams[m].score {
            p_td += p;
        } else if ended {
            p_to += p;
        } else {
            p_ok += p;
            oks.push((s, p));
        }
    }
    let mut out = serde_json::json!({
        "type": "checked", "kind": kind_of(a, before), "action": format!("{a:?}"),
        "result": body.result, "p_ok": p_ok, "p_turnover": p_to, "p_td": p_td,
        "ball_before": match before.ball { Ball::Held(c) => format!("held by {c}"), Ball::Loose(q) => format!("loose at ({},{})", q.x, q.y), Ball::Out => "out".into() },
        "turn": before.turn_in_half, "half": before.half, "active": m,
    });
    // block dice as the engine sees them (for a blitz: from the end of the path)
    let bd = match a {
        Action::Block { pid, target } => before.players[*pid].pos.map(|ap| before.block_dice(*pid, ap, *target)),
        Action::Blitz { pid, path, target } => path.last().copied().or(before.players[*pid].pos).map(|ap| {
            let mut g = before.clone();
            g.move_player(*pid, ap);
            g.block_dice(*pid, ap, *target)
        }),
        _ => None,
    };
    if let Some((n, att)) = bd {
        out["engine_dice"] = serde_json::json!([n, att]);
    }
    if body.result == "ok" {
        if let Some(after) = &body.after {
            let act = from_snapshot(template, after);
            // likelihood of what botbowl produced under the engine's distribution (given ok),
            // and its expectation if botbowl drew from that distribution
            // (outcomes that differ only in what botbowl does not show are grouped)
            let mut groups: std::collections::HashMap<String, f64> = Default::default();
            for (s, p) in &oks {
                *groups.entry(signature(s)).or_default() += p;
            }
            let p_match = groups.get(&signature(&act)).copied().unwrap_or(0.0) / p_ok.max(1e-12);
            let p_expect: f64 = groups.values().map(|p| p * p).sum::<f64>() / (p_ok * p_ok).max(1e-12);
            out["p_match"] = serde_json::json!(p_match);
            out["p_expect"] = serde_json::json!(p_expect);
            let best = oks.iter().map(|(s, p)| (differences(s, &act), *p)).min_by_key(|(d, _)| d.len());
            match best {
                Some((d, p)) => {
                    out["matched"] = serde_json::json!(d.is_empty());
                    out["best_p"] = serde_json::json!(p);
                    out["tags"] = serde_json::json!(d.iter().map(|x| x.0.clone()).collect::<Vec<_>>());
                    out["diffs"] = serde_json::json!(d.iter().map(|x| x.1.clone()).collect::<Vec<_>>());
                }
                None => {
                    out["matched"] = serde_json::json!(false);
                    out["tags"] = serde_json::json!(["no ok outcome predicted"]);
                    out["diffs"] = serde_json::json!([]);
                }
            }
        }
    }
    out
}

pub fn run(teams: &[TeamDef; 2], bot: &Bot) {
    let template = GameState::new(&teams[0], &teams[1], 0, false);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let mut rng = SmallRng::seed_from_u64(1);
    let mut last: Option<(GameState, Action)> = None;
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        if line.contains("\"check\"") {
            let reply = match (serde_json::from_str::<CheckMsg>(&line), &last) {
                (Ok(c), Some((g, a))) => check(&template, g, a, &c.check).to_string(),
                (Ok(_), None) => "{\"type\":\"error\",\"message\":\"nothing to check\"}".into(),
                (Err(e), _) => format!("{{\"type\":\"error\",\"message\":{:?}}}", e.to_string()),
            };
            writeln!(out, "{reply}").ok();
            out.flush().ok();
            continue;
        }
        let reply = match serde_json::from_str::<Snapshot>(&line) {
            Ok(s) => {
                if s.seed != 0 {
                    rng = SmallRng::seed_from_u64(s.seed);
                }
                let g = from_snapshot(&template, &s);
                let a = decide(bot, &g, &mut rng);
                let r = serde_json::to_string(&reply_of(&a)).unwrap();
                last = Some((g, a));
                r
            }
            Err(e) => format!("{{\"type\":\"error\",\"message\":{:?}}}", e.to_string()),
        };
        writeln!(out, "{reply}").ok();
        out.flush().ok();
    }
}
