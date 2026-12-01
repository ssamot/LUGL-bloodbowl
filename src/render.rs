//! ASCII rendering of the pitch.
//!
//! Home players are upper-case, away players lower-case (first letter of their
//! position). Prone players are shown as `_` (home) / `.` (away), stunned as `~`.
//! `*` is a loose ball; the ball carrier is wrapped in brackets in the legend.

use crate::game::*;

pub fn board(gs: &GameState) -> String {
    let mut s = String::new();
    let (ht, at) = (&gs.teams[0], &gs.teams[1]);
    s.push_str(&format!(
        "\n  {} [{}] {} - {} [{}] {}   (half {}, {} turn {})\n",
        ht.name, ht.race, ht.score, at.score, at.race, at.name, gs.half, gs.teams[gs.active].name, gs.team_turn()
    ));
    s.push_str("   ");
    for x in 0..w() {
        s.push(if x == 0 || x == w() - 1 { '|' } else if x == 13 { ':' } else { ' ' });
    }
    s.push('\n');
    for y in 0..h() {
        s.push_str(&format!("{:2} ", y));
        for x in 0..w() {
            let p = Pos::new(x, y);
            let c = match gs.at(p) {
                Some(pid) => {
                    let pl = &gs.players[pid];
                    match pl.status {
                        Status::Standing => {
                            if gs.ball == Ball::Held(pid) {
                                '@'
                            } else {
                                let ch = pl.position.chars().next().unwrap_or('?');
                                if pl.team == 0 { ch.to_ascii_uppercase() } else { ch.to_ascii_lowercase() }
                            }
                        }
                        Status::Prone => if pl.team == 0 { '_' } else { '.' },
                        _ => '~',
                    }
                }
                None => {
                    if gs.ball == Ball::Loose(p) {
                        '*'
                    } else if x == 0 || x == w() - 1 {
                        '#'
                    } else if !rules().mini && (x == 12 || x == 13) {
                        ':'
                    } else if !rules().mini && (y == 3 || y == 11) {
                        '-'
                    } else {
                        ' '
                    }
                }
            };
            s.push(c);
        }
        s.push('\n');
    }
    if let Some(c) = gs.carrier() {
        let pl = &gs.players[c];
        s.push_str(&format!("  @ = ball carrier: {} ({})\n", pl.name, if pl.team == 0 { "home" } else { "away" }));
    }
    s
}
