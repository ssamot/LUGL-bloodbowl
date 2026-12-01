//! BB2025 rule tests: one or more per skill and trait, mostly exact probabilities from the
//! engine's outcome enumeration (`GameState::outcomes` with no pruning) compared with the dice
//! arithmetic of the rule. Every scene starts from an empty pitch with plain players
//! (MA 6, ST 3, AG 3+, PA 4+, AV 9+, no skills), no re-rolls, nice weather; each test then adds
//! exactly what it is about. `every_skill_is_tested` fails if a skill has no test.
//!
//!     cargo test --release --lib bb25

use crate::actions::{legal_actions, reach};
use crate::game::*;
use super::W_NICE;
use super::injury::{injury_probs, Hit};
#[allow(unused_imports)]
use super::special::Spec;
use crate::roster::{load_races, load_rules_file, load_team, TeamDef};
use std::path::Path;

// ------------------------------------------------------------------ harness

fn team(race: &str) -> TeamDef {
    set_rules(Rules::bb2025());
    let races = load_races(Path::new("data/bb2025")).unwrap();
    let rules = load_rules_file(Path::new("data/bb2025/rules.toml"));
    load_team(Path::new(&format!("data/bb2025/teams/{race}.toml")), &races, &rules).0.unwrap()
}

/// Human vs Human, everybody in the reserves and plain, home (team 0, attacking +x) to act.
fn scene() -> GameState {
    let t = team("human");
    let mut gs = GameState::new(&t, &t, 1, false);
    for i in 0..gs.players.len() {
        gs.remove_player(i, Status::Reserve);
        let p = &mut gs.players[i];
        p.ma = 6;
        p.st = 3;
        p.ag = 3;
        p.pa = 4;
        p.av = 9;
        p.skills = 0;
        p.flags = 0;
        p.activated = false;
        p.position = intern("Lineman");
    }
    gs.ball = Ball::Out;
    gs.weather = W_NICE;
    gs.active = 0;
    gs.half = 1;
    gs.turn_in_half = 2;
    gs.global_turn = 3;
    gs.td = None;
    gs.turnover = false;
    gs.cheer = [false; 2];
    gs.rr_cap = [i32::MAX; 2];
    gs.snack = None;
    for t in gs.teams.iter_mut() {
        t.rerolls_left = 0;
        t.captain = None;
        t.blitz_used = false;
        t.pass_used = false;
        t.handoff_used = false;
        t.reroll_used = false;
        t.secure_used = false;
        t.foul_used = false;
        t.ttm_used = false;
        t.ktm_used = false;
        t.bomb_used = false;
        t.raised = false;
        t.race = intern("Human");
    }
    gs
}

/// Home player number k (0..) and away player number k.
const fn h(k: usize) -> usize {
    k
}
const fn a(k: usize) -> usize {
    12 + k
}

fn put(gs: &mut GameState, pid: usize, x: i32, y: i32) {
    gs.move_player(pid, Pos::new(x, y));
    gs.players[pid].status = Status::Standing;
}

fn put_with(gs: &mut GameState, pid: usize, x: i32, y: i32, sk: skill::Skills) {
    put(gs, pid, x, y);
    gs.players[pid].skills |= sk;
}

fn pos(gs: &GameState, pid: usize) -> Option<Pos> {
    gs.players[pid].pos
}

fn at(x: i32, y: i32) -> Pos {
    Pos::new(x, y)
}

/// Exact probability that `f` holds after `act`.
/// Branches below 1e-9 (long chains of bounces) are folded into their likeliest continuation,
/// which moves any result by far less than the 1e-6 tolerance of `close`.
fn prob(gs: &GameState, act: &Action, f: impl Fn(&GameState) -> bool) -> f64 {
    pf(gs, |g| g.apply(act), f)
}

/// `x` is `y` plus at most `slack` (rare chains such as a ball bouncing back into the same hands).
fn near(x: f64, y: f64, slack: f64) {
    assert!(x >= y - 1e-6 && x <= y + slack, "got {x:.6}, expected {y:.6} (+ up to {slack})");
}

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-6, "got {x:.6}, expected {y:.6}");
}

/// `prob` with branches under 1e-5 folded: for comparisons between scenes with long chains
/// (bombs caught and thrown on).
fn prob_rough(gs: &GameState, act: &Action, test: impl Fn(&GameState) -> bool) -> f64 {
    let (mut yes, mut tot) = (0.0, 0.0);
    walk_eps(gs, &|g: &mut GameState| g.apply(act), |g, p| {
        tot += p;
        if test(g) {
            yes += p;
        }
    }, 1e-5);
    yes / tot
}

/// Every outcome of running `f` on a copy of `gs` (kept: for small enumerations).
fn outs_fn(gs: &GameState, f: impl Fn(&mut GameState)) -> Vec<(GameState, f64)> {
    let mut out = vec![];
    walk(gs, &f, |g, p| out.push((g.clone(), p)));
    out
}

/// Exact probability that `test` holds after running `f` (streamed: outcomes are not kept).
fn pf(gs: &GameState, f: impl Fn(&mut GameState), test: impl Fn(&GameState) -> bool) -> f64 {
    let (mut yes, mut tot) = (0.0, 0.0);
    walk(gs, &f, |g, p| {
        tot += p;
        if test(g) {
            yes += p;
        }
    });
    // branches under 1e-9 that are not the likeliest are dropped (as in `outcomes`): renormalise
    assert!((tot - 1.0).abs() < 1e-3, "probabilities sum to {tot}");
    yes / tot
}

/// Visit every outcome of `f` on a copy of `gs` with its probability (the engine's enumeration:
/// branches below 1e-9 are folded into their likeliest continuation).
fn walk(gs: &GameState, f: &impl Fn(&mut GameState), visit: impl FnMut(&GameState, f64)) {
    walk_eps(gs, f, visit, 1e-9)
}

fn walk_eps(gs: &GameState, f: &impl Fn(&mut GameState), mut visit: impl FnMut(&GameState, f64), eps: f64) {
    let mut script: Vec<(u16, bool)> = vec![];
    let mut n = 0usize;
    loop {
        let mut g = gs.clone();
        g.log = None;
        g.enum_ctl = Some(Box::new(EnumCtl { script: script.clone(), pos: 0, trace: vec![], prob: 1.0, eps }));
        f(&mut g);
        let ctl = g.enum_ctl.take().unwrap();
        visit(&g, ctl.prob);
        n += 1;
        assert!(n < 20_000_000, "too many outcomes");
        let tr = &ctl.trace;
        let mut next = None;
        'o: for i in (0..tr.len()).rev() {
            if tr[i].collapsed {
                continue;
            }
            let pre: f64 = tr[..i].iter().filter(|d| !d.collapsed).map(|d| d.probs[d.choice as usize] as f64).product();
            for j in (tr[i].choice as usize + 1)..tr[i].probs.len() {
                if tr[i].probs[j] > 0.0 && pre * tr[i].probs[j] as f64 >= eps {
                    next = Some((i, j));
                    break 'o;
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
}

/// P(2d6 >= t)
fn ge(t: i32) -> f64 {
    p2d6_ge(t) as f64
}

fn down(g: &GameState, pid: usize) -> bool {
    g.players[pid].status != Status::Standing || g.players[pid].pos.is_none()
}

fn off(g: &GameState, pid: usize) -> bool {
    g.players[pid].pos.is_none()
}

/// P(d6 test with target t) (natural 1 fails, natural 6 passes).
fn pt(t: i32) -> f64 {
    p_test(t) as f64
}

fn standing_at(gs: &GameState, pid: usize, p: Pos) -> bool {
    gs.players[pid].pos == Some(p) && gs.players[pid].status == Status::Standing
}

fn mv(pid: usize, path: &[(i32, i32)]) -> Action {
    Action::Move { pid, path: path.iter().map(|&(x, y)| at(x, y)).collect() }
}

/// The turn ended (turnover or touchdown) if the other team is now active.
fn turned_over(gs: &GameState) -> bool {
    gs.active != 0
}

// skills each test is about, checked by every_skill_is_tested
macro_rules! covers {
    ($($s:ident),* $(,)?) => {
        const _: () = { $( let _ = skill::$s; )* };
    };
}
#[allow(unused_imports)]
use covers;

// ------------------------------------------------------------------ movement

#[test]
fn dodge_is_ag_plus_markers_on_the_destination() {
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    // to (9,7): no marker there -> 3+
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| standing_at(g, h(0), at(9, 7))), pt(3));
    // to (10,6) next to the opponent still: one marker -> 4+
    close(prob(&gs, &mv(h(0), &[(10, 6)]), |g| standing_at(g, h(0), at(10, 6))), pt(4));
    // a failed dodge is a turnover
    close(prob(&gs, &mv(h(0), &[(9, 7)]), turned_over), 1.0 - pt(3));
}

#[test]
fn dodge_skill_rerolls_once_tackle_cancels_it() {
    covers!(DODGE, TACKLE);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::DODGE);
    put(&mut gs, a(0), 11, 7);
    let p = pt(3);
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| standing_at(g, h(0), at(9, 7))), 1.0 - (1.0 - p) * (1.0 - p));
    // two dodges: the re-roll is only once per turn
    put(&mut gs, a(1), 9, 6);
    let two = prob(&gs, &mv(h(0), &[(9, 7), (8, 8)]), |g| standing_at(g, h(0), at(8, 8)));
    let q = pt(4); // into (9,7): marked by a(1) -> 4+
    let p2 = pt(3);
    // reroll used on the first failure if any
    let expect = q * (1.0 - (1.0 - p2) * (1.0 - p2)) + (1.0 - q) * q * p2;
    close(two, expect);
    // Tackle on the square being left: no Dodge re-roll
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::DODGE);
    put_with(&mut gs, a(0), 11, 7, skill::TACKLE);
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| standing_at(g, h(0), at(9, 7))), pt(3));
}

#[test]
fn stunty_and_titchy_change_the_marked_modifier() {
    covers!(STUNTY, TITCHY);
    // into a square marked by two: 5+ normally, 3+ with Stunty
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    put(&mut gs, a(1), 9, 5);
    put(&mut gs, a(2), 8, 6);
    let act = mv(h(0), &[(9, 6)]);
    let markers = gs.opp_tz(at(9, 6), 0);
    assert_eq!(markers, 2);
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(9, 6))), pt(3 + 2));
    gs.players[h(0)].skills |= skill::STUNTY;
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(9, 6))), pt(3));
    // Titchy mover: +1; Titchy markers do not count on the destination
    gs.players[h(0)].skills = skill::TITCHY;
    gs.players[a(1)].skills = skill::TITCHY;
    gs.players[a(2)].skills = skill::TITCHY;
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(9, 6))), pt(2));
}

#[test]
fn prehensile_tail_diving_tackle_and_break_tackle() {
    covers!(PREHENSILE_TAIL, DIVING_TACKLE, BREAK_TACKLE);
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put_with(&mut gs, a(0), 11, 7, skill::PREHENSILE_TAIL);
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| standing_at(g, h(0), at(9, 7))), pt(4));
    // Diving Tackle against the carrier: −2, and the tackler lies in the vacated square
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put_with(&mut gs, a(0), 11, 7, skill::DIVING_TACKLE);
    gs.ball = Ball::Held(h(0));
    let act = mv(h(0), &[(9, 7)]);
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(9, 7))), pt(5));
    close(prob(&gs, &act, |g| pos(g, a(0)) == Some(at(10, 7)) && g.players[a(0)].status == Status::Prone), 1.0);
    // not against a player without the ball
    gs.ball = Ball::Out;
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(9, 7))), pt(3));
    // Break Tackle: +1 (ST 3) to one dodge, used only when it saves the roll
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::BREAK_TACKLE);
    put(&mut gs, a(0), 11, 7);
    put(&mut gs, a(1), 8, 8);
    let act = mv(h(0), &[(9, 7)]); // marked by a(1): 4+, with Break Tackle 3+
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(9, 7))), pt(3));
    gs.players[h(0)].st = 5; // +3 at ST 5: 2+ (a natural 1 still fails)
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(9, 7))), pt(2));
}

#[test]
fn tentacles_hold_shadowing_follows_arm_bar_hurts() {
    covers!(TENTACLES, SHADOWING, ARM_BAR);
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put_with(&mut gs, a(0), 11, 7, skill::TENTACLES);
    // equal ST: held on a 6; held is not a turnover and the player stays put
    let act = mv(h(0), &[(9, 7)]);
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(10, 7)) && !turned_over(g)), 1.0 / 6.0);
    gs.players[a(0)].st = 5; // 6 − 5 + 3 = 4+
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(10, 7))), pt(4));
    // Shadowing: after the dodge, 4+ to step into the vacated square
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put_with(&mut gs, a(0), 11, 7, skill::SHADOWING);
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| standing_at(g, h(0), at(9, 7)) && pos(g, a(0)) == Some(at(10, 7))), pt(3) * 0.5);
    // Arm Bar: +1 to the armour of a player falling while dodging away
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    let hurt = |g: &GameState| g.players[h(0)].status != Status::Prone && g.players[h(0)].status != Status::Standing || g.players[h(0)].pos.is_none();
    let fail = 1.0 - pt(3);
    close(prob(&gs, &mv(h(0), &[(9, 7)]), hurt), fail * p2d6_ge(9) as f64);
    gs.players[a(0)].skills = skill::ARM_BAR;
    close(prob(&gs, &mv(h(0), &[(9, 7)]), hurt), fail * p2d6_ge(8) as f64);
}

#[test]
fn rushing_sprint_sure_feet_drunkard() {
    covers!(SPRINT, SURE_FEET, DRUNKARD);
    let mut gs = scene();
    put(&mut gs, h(0), 5, 7);
    gs.players[h(0)].ma = 1;
    let path: Vec<(i32, i32)> = vec![(6, 7), (7, 7), (8, 7)];
    let ok = |g: &GameState| standing_at(g, h(0), at(8, 7));
    close(prob(&gs, &mv(h(0), &path), ok), pt(2) * pt(2));
    gs.players[h(0)].skills = skill::SURE_FEET;
    let q = pt(2);
    // one re-roll for the two rushes
    close(prob(&gs, &mv(h(0), &path), ok), q * (q + (1.0 - q) * q) + (1.0 - q) * q * q);
    gs.players[h(0)].skills = skill::DRUNKARD;
    close(prob(&gs, &mv(h(0), &path), ok), pt(3) * pt(3));
    // Sprint: the pathfinder allows a third rush
    let r = reach(&gs, h(0));
    assert_eq!(r.max_steps, 3);
    gs.players[h(0)].skills = skill::SPRINT;
    assert_eq!(reach(&gs, h(0)).max_steps, 4);
}

#[test]
fn jumping_over_a_prone_player_and_leap_pogo_over_anyone() {
    covers!(LEAP, POGO);
    // a prone player at (11,7): jump from (10,7) to (12,7), −1 per marker of start or landing
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    gs.players[a(0)].status = Status::Prone;
    // walls at (11,6) and (11,8) and MA 2: the only way to (12,7) is the jump
    put(&mut gs, h(1), 11, 6);
    put(&mut gs, h(2), 11, 8);
    gs.players[h(0)].ma = 2;
    gs.players[h(0)].ag = 2; // the jump (5/6) beats walking round with two rushes (25/36)
    let r = reach(&gs, h(0));
    close(r.p(at(12, 7)) as f64, pt(2));
    assert_eq!(r.path_to(at(12, 7)), vec![at(12, 7)], "a jump is one step of two squares");
    gs.players[h(0)].ag = 3;
    close(prob(&gs, &mv(h(0), &[(12, 7)]), |g| standing_at(g, h(0), at(12, 7))), pt(3));
    // a standing opponent cannot be jumped over without Leap or Pogo
    gs.players[a(0)].status = Status::Standing;
    assert_ne!(reach(&gs, h(0)).path_to(at(12, 7)).len(), 1);
    // Leap: the marked modifier (1 here) cannot get better than −1; with two markers it is −1
    gs.players[h(0)].skills = skill::LEAP;
    assert!(reach(&gs, h(0)).path_to(at(12, 7)).len() == 1);
    close(prob(&gs, &mv(h(0), &[(12, 7)]), |g| standing_at(g, h(0), at(12, 7))), pt(4));
    put(&mut gs, a(1), 13, 8);
    close(prob(&gs, &mv(h(0), &[(12, 7)]), |g| standing_at(g, h(0), at(12, 7))), pt(4));
    // Pogo ignores the modifiers
    gs.players[h(0)].skills = skill::POGO;
    close(prob(&gs, &mv(h(0), &[(12, 7)]), |g| standing_at(g, h(0), at(12, 7))), pt(3));
}

#[test]
fn standing_up_jump_up_and_timmm_ber() {
    covers!(JUMP_UP, TIMMM_BER);
    let mut gs = scene();
    put(&mut gs, h(0), 5, 7);
    gs.players[h(0)].status = Status::Prone;
    // standing costs 3: six squares needs three rushes; with Jump Up none
    let path: Vec<(i32, i32)> = (6..=11).map(|x| (x, 7)).collect();
    gs.players[h(0)].skills = skill::JUMP_UP;
    close(prob(&gs, &mv(h(0), &path), |g| standing_at(g, h(0), at(11, 7))), 1.0);
    // MA 2 or less: 4+ to stand up, +1 per adjacent Open standing team-mate with Timmm-ber!
    gs.players[h(0)].skills = 0;
    gs.players[h(0)].ma = 2;
    let act = mv(h(0), &[(6, 7)]);
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(6, 7))), pt(4));
    close(prob(&gs, &act, |g| !turned_over(g)), 1.0); // failing to stand is not a turnover
    gs.players[h(0)].skills = skill::TIMMM_BER;
    put(&mut gs, h(1), 4, 7);
    put(&mut gs, h(2), 5, 6);
    close(prob(&gs, &act, |g| standing_at(g, h(0), at(6, 7))), pt(2));
}

#[test]
fn no_ball_unsteady_and_securing_the_ball() {
    covers!(NO_BALL, UNSTEADY);
    let mut gs = scene();
    put(&mut gs, h(0), 5, 7);
    gs.ball = Ball::Loose(at(6, 7));
    // Secure the Ball (no opponent within 2): 2+
    close(prob(&gs, &mv(h(0), &[(6, 7)]), |g| g.ball == Ball::Held(h(0))), pt(2));
    gs.players[h(0)].skills = skill::UNSTEADY;
    close(prob(&gs, &mv(h(0), &[(6, 7)]), |g| g.ball == Ball::Held(h(0))), pt(3));
    gs.players[h(0)].skills = skill::NO_BALL;
    close(prob(&gs, &mv(h(0), &[(6, 7)]), |g| g.ball == Ball::Held(h(0))), 0.0);
    // and the bots never walk onto the ball with it
    assert!(!legal_actions(&gs).iter().any(|c| matches!(&c.action, Action::Move { pid, path } if *pid == h(0) && path.last() == Some(&at(6, 7)))));
}

#[test]
fn rooted_and_chomped_players_cannot_move() {
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    gs.players[h(0)].flags = flag::ROOTED;
    assert!(!legal_actions(&gs).iter().any(|c| matches!(&c.action, Action::Move { pid, .. } if *pid == h(0))));
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| pos(g, h(0)) == Some(at(10, 7))), 1.0);
    // Chomped: only while a Monstrous Mouth marks it
    gs.players[h(0)].flags = flag::CHOMPED;
    put_with(&mut gs, a(0), 11, 7, skill::MONSTROUS_MOUTH);
    assert!(!gs.can_move25(h(0)));
    gs.remove_player(a(0), Status::Reserve);
    assert!(gs.can_move25(h(0)));
}

// ------------------------------------------------------------------ blocks

/// h(0) at (10,7) blocks a(0) at (11,7): one die, equal strength.
fn duel(att_sk: skill::Skills, def_sk: skill::Skills) -> GameState {
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, att_sk);
    put_with(&mut gs, a(0), 11, 7, def_sk);
    gs
}

fn blk() -> Action {
    Action::Block { pid: h(0), target: a(0) }
}

fn blitz() -> Action {
    Action::Blitz { pid: h(0), path: vec![], target: a(0) }
}

#[test]
fn one_die_block_faces() {
    covers!(BLOCK);
    let gs = duel(0, 0);
    // def down on Both Down, Stumble, POW; attacker down on Player Down, Both Down
    close(prob(&gs, &blk(), |g| down(g, a(0))), 3.0 / 6.0);
    close(prob(&gs, &blk(), |g| down(g, h(0))), 2.0 / 6.0);
    close(prob(&gs, &blk(), turned_over), 2.0 / 6.0);
    // pushes follow up: the attacker moves into (11,7) on 3, 4, 5, 6
    close(prob(&gs, &blk(), |g| pos(g, h(0)) == Some(at(11, 7))), 4.0 / 6.0);
    // Block: Both Down only knocks the side without it down
    let gs = duel(skill::BLOCK, 0);
    close(prob(&gs, &blk(), |g| down(g, h(0))), 1.0 / 6.0);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 3.0 / 6.0);
    let gs = duel(0, skill::BLOCK);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 2.0 / 6.0);
    close(prob(&gs, &blk(), |g| down(g, h(0))), 2.0 / 6.0);
}

#[test]
fn dodge_on_stumble_and_tackle() {
    let gs = duel(0, skill::DODGE);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 2.0 / 6.0);
    let gs = duel(skill::TACKLE, skill::DODGE);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 3.0 / 6.0);
    // a Distracted defender cannot use Dodge (an active skill)
    let mut gs = duel(0, skill::DODGE);
    gs.players[a(0)].flags = flag::DISTRACTED;
    close(prob(&gs, &blk(), |g| down(g, a(0))), 3.0 / 6.0);
}

#[test]
fn wrestle_places_both_prone_without_a_turnover() {
    covers!(WRESTLE);
    // attacker's Wrestle on Both Down: both prone, no armour, no turnover
    let gs = duel(skill::WRESTLE, 0);
    close(prob(&gs, &blk(), turned_over), 1.0 / 6.0);
    close(prob(&gs, &blk(), |g| g.players[h(0)].status == Status::Prone && g.players[a(0)].status == Status::Prone), 1.0 / 6.0);
    // defender's Wrestle against an attacker with Block: the attacker goes prone too
    let gs = duel(skill::BLOCK, skill::WRESTLE);
    close(prob(&gs, &blk(), |g| g.players[h(0)].status == Status::Prone), 1.0 / 6.0 * (1.0 - ge(9)) + 1.0 / 6.0);
    close(prob(&gs, &blk(), turned_over), 1.0 / 6.0);
}

#[test]
fn juggernaut_horns_and_dauntless() {
    covers!(JUGGERNAUT, HORNS, DAUNTLESS, STAND_FIRM);
    // Juggernaut on a Blitz: Both Down is a push; Stand Firm does not hold
    let gs = duel(skill::JUGGERNAUT, skill::STAND_FIRM);
    close(prob(&gs, &blitz(), turned_over), 1.0 / 6.0);
    // pushed on 2-6, still on the pitch unless knocked out of the game on 5-6
    let offp = table(false, false, 0)[1] + table(false, false, 0)[2];
    close(prob(&gs, &blitz(), |g| pos(g, a(0)).is_some_and(|p| p.x == 12)), 5.0 / 6.0 - 2.0 / 6.0 * ge(9) * offp);
    // without the Blitz, Stand Firm holds
    let gs = duel(skill::JUGGERNAUT, skill::STAND_FIRM);
    close(prob(&gs, &blk(), |g| pos(g, a(0)).is_some_and(|p| p.x == 12)), 0.0);
    // Horns: +1 ST on a Blitz -> two dice, attacker picks
    let gs = duel(skill::HORNS, 0);
    close(prob(&gs, &blitz(), |g| down(g, a(0))), 23.0 / 36.0);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 3.0 / 6.0);
    // Dauntless against ST 4: D6 + 3 > 4 (2+) makes it one die, else two dice the defender picks
    let mut gs = duel(skill::DAUNTLESS, 0);
    gs.players[a(0)].st = 4;
    close(prob(&gs, &blk(), |g| down(g, a(0))), 5.0 / 6.0 * 0.5 + 1.0 / 6.0 * 13.0 / 36.0);
}

#[test]
fn brawler_and_hatred_reroll_one_die() {
    covers!(BRAWLER, HATRED);
    let gs = duel(skill::BRAWLER, 0);
    close(prob(&gs, &blk(), |g| down(g, h(0))), 1.0 / 6.0 + 1.0 / 6.0 * 2.0 / 6.0);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 2.0 / 6.0 + 1.0 / 6.0 * 3.0 / 6.0);
    let mut gs = duel(skill::HATRED, 0);
    close(prob(&gs, &blk(), |g| down(g, h(0))), 2.0 / 6.0);
    gs.players[a(0)].position = intern("Troll");
    close(prob(&gs, &blk(), |g| down(g, h(0))), 1.0 / 6.0 * 2.0 / 6.0 + 1.0 / 6.0);
}

#[test]
fn frenzy_blocks_again_fend_and_taunt() {
    covers!(FRENZY, FEND, TAUNT);
    // per block (with Block): def down 3/6, push 2/6, attacker down 1/6; a push means a second block
    let gs = duel(skill::FRENZY | skill::BLOCK, 0);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 3.0 / 6.0 + 2.0 / 6.0 * 3.0 / 6.0);
    // Fend: no follow-up (so no second Frenzy block either)
    let gs = duel(skill::FRENZY | skill::BLOCK, skill::FEND);
    close(prob(&gs, &blk(), |g| pos(g, h(0)) == Some(at(11, 7))), 0.0);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 3.0 / 6.0);
    // Taunt: the attacker follows up (ours always does)
    let gs = duel(0, skill::TAUNT);
    close(prob(&gs, &blk(), |g| pos(g, h(0)) == Some(at(11, 7))), 4.0 / 6.0);
}

#[test]
fn sidestep_and_grab_choose_the_push_square() {
    covers!(SIDESTEP, GRAB);
    // squares behind the defender are all marked by our players: Sidestep goes elsewhere
    let mut gs = duel(0, skill::SIDESTEP);
    put(&mut gs, h(1), 13, 6);
    put(&mut gs, h(2), 13, 8);
    let pushed_back = |g: &GameState| pos(g, a(0)).is_some_and(|p| p.x == 12);
    close(prob(&gs, &blk(), pushed_back), 0.0);
    gs.players[a(0)].skills = 0;
    assert!(prob(&gs, &blk(), pushed_back) > 0.5);
    // Grab: the attacker pushes to the square most of its team marks, here (11,8)
    let mut gs = duel(skill::GRAB, skill::SIDESTEP);
    put(&mut gs, h(1), 10, 9);
    put(&mut gs, h(2), 12, 9);
    let to_118 = prob(&gs, &blk(), |g| pos(g, a(0)) == Some(at(11, 8)));
    let pushes = 4.0 / 6.0;
    let removed = 2.0 / 6.0 * ge(9) * (1.0 - 21.0 / 36.0);
    close(to_118, pushes - removed);
}

#[test]
fn strip_ball_eye_gouge_and_the_mouth() {
    covers!(STRIP_BALL, EYE_GOUGE, SURE_HANDS, MONSTROUS_MOUTH);
    let mut gs = duel(0, 0);
    gs.ball = Ball::Held(a(0));
    let keeps = |g: &GameState| g.ball == Ball::Held(a(0));
    // keeps it on Player Down and on the pushes 3-4
    close(prob(&gs, &blk(), keeps), 3.0 / 6.0);
    gs.players[h(0)].skills = skill::STRIP_BALL;
    // only Player Down now (plus the rare bounce back into its hands)
    let p = prob(&gs, &blk(), keeps);
    assert!(p > 1.0 / 6.0 - 1e-9 && p < 0.2, "{p}");
    gs.players[a(0)].skills = skill::SURE_HANDS;
    close(prob(&gs, &blk(), keeps), 3.0 / 6.0);
    gs.players[a(0)].skills = skill::MONSTROUS_MOUTH;
    close(prob(&gs, &blk(), keeps), 3.0 / 6.0);
    // Eye Gouge: a pushed player cannot assist until its next activation
    let gs = duel(skill::EYE_GOUGE, 0);
    close(prob(&gs, &blk(), |g| g.players[a(0)].flags & flag::GOUGED != 0), 4.0 / 6.0);
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    put(&mut gs, h(1), 12, 6); // assists against a(0)
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (2, true));
    gs.players[h(1)].flags = flag::GOUGED;
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (1, true));
    gs.players[h(1)].flags = flag::DISTRACTED;
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (1, true));
}

#[test]
fn guard_and_defensive() {
    covers!(GUARD, DEFENSIVE);
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    put(&mut gs, h(1), 12, 6); // next to the target, but marked by a(1)
    put(&mut gs, a(1), 13, 6);
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (1, true));
    gs.players[h(1)].skills = skill::GUARD;
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (2, true));
    // a Defensive opponent marking the guard cancels Guard during our turn
    gs.players[a(1)].skills = skill::DEFENSIVE;
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (1, true));
    // ... but not in its own team's turn
    gs.active = 1;
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (2, true));
}

#[test]
fn foul_appearance_trickster_dump_off_hit_and_run() {
    covers!(FOUL_APPEARANCE, TRICKSTER, DUMP_OFF, HIT_AND_RUN);
    let gs = duel(0, skill::FOUL_APPEARANCE);
    close(prob(&gs, &blk(), |g| !down(g, a(0)) && !down(g, h(0)) && pos(g, a(0)) == Some(at(11, 7)) && !turned_over(g)), 1.0 / 6.0);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 5.0 / 6.0 * 0.5);
    // Trickster steps away from the assisting player before the dice
    let mut gs = duel(0, skill::TRICKSTER);
    put(&mut gs, h(1), 12, 6);
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (2, true));
    gs.react_to_target(h(0), a(0));
    assert_ne!(pos(&gs, a(0)), Some(at(11, 7)));
    assert_eq!(pos(&gs, a(0)).unwrap().dist(at(10, 7)), 1);
    assert_eq!(gs.block_dice25(h(0), at(10, 7), a(0), 0), (1, true));
    // Dump-off: the carrier passes to an unmarked team-mate in Quick range first
    let mut gs = duel(0, skill::DUMP_OFF);
    gs.ball = Ball::Held(a(0));
    put(&mut gs, a(1), 13, 9);
    let p = prob(&gs, &blk(), |g| g.ball == Ball::Held(a(1)));
    // the Quick pass (marked: accurate on 5+) caught on 3+, plus inaccurate passes landing on it
    assert!(p >= 2.0 / 6.0 * pt(3) - 1e-9, "{p}");
    assert!(prob(&gs, &blk(), |g| g.ball == Ball::Held(a(0))) < 0.05);
    // Hit and Run: never ends next to an opponent
    let mut gs = duel(skill::HIT_AND_RUN | skill::BLOCK, 0);
    put(&mut gs, a(1), 12, 9);
    close(prob(&gs, &blk(), |g| !down(g, h(0)) && g.markers(pos(g, h(0)).unwrap(), 0).count() > 0), 0.0);
    close(prob(&gs, &blk(), |g| !down(g, h(0)) && g.players.iter().any(|o| o.team == 1 && o.pos.is_some_and(|q| q.dist(pos(g, h(0)).unwrap()) == 1))), 0.0);
}


// ------------------------------------------------------------------ armour and injury

/// [stunned, KO, casualty] for 2d6 + m, from the tables in the rules text.
fn table(stunty: bool, ts: bool, m: i32) -> [f64; 3] {
    let mut r = [0.0; 3];
    for a in 1..=6 {
        for b in 1..=6 {
            let t = a + b + m;
            let c = match (stunty, ts) {
                (false, false) => if t <= 7 { 0 } else if t <= 9 { 1 } else { 2 },
                (false, true) => if t <= 8 { 0 } else if t <= 9 { 1 } else { 2 },
                // Stunty: 2-6 Stunned, 7-8 KO, 9 Badly Hurt, 10-12 Casualty (both off the pitch)
                (true, false) => if t <= 6 { 0 } else if t <= 8 { 1 } else { 2 },
                (true, true) => if t <= 7 { 0 } else if t <= 8 { 1 } else { 2 },
            };
            r[c] += 1.0 / 36.0;
        }
    }
    r
}

#[test]
fn injury_tables_thick_skull_and_stunty() {
    covers!(THICK_SKULL);
    let mut gs = scene();
    for (st, ts) in [(false, false), (false, true), (true, false), (true, true)] {
        let sk = if st { skill::STUNTY } else { 0 } | if ts { skill::THICK_SKULL } else { 0 };
        gs.players[0].skills = sk;
        for m in 0..=1 {
            let got = injury_probs(&gs.players[0], m);
            let want = table(st, ts, m);
            for k in 0..3 {
                close(got[k] as f64, want[k]);
            }
        }
    }
}

fn hit(gs: &GameState, pid: usize, h: Hit) -> impl Fn(&mut GameState) + '_ {
    let _ = gs;
    move |g: &mut GameState| {
        g.knock_down25(pid, h);
    }
}

#[test]
fn armour_mighty_blow_claws_iron_hard_skin_chainsaw() {
    covers!(MIGHTY_BLOW, CLAWS, IRON_HARD_SKIN, CHAINSAW);
    let mut gs = scene();
    put(&mut gs, a(0), 11, 7);
    let offp = |m: i32| table(false, false, m)[1] + table(false, false, m)[2];
    let hurt = |g: &GameState| g.players[a(0)].status != Status::Prone;
    let gone = |g: &GameState| off(g, a(0));
    close(pf(&gs, hit(&gs, a(0), Hit::default()), hurt), ge(9));
    close(pf(&gs, hit(&gs, a(0), Hit::default()), gone), ge(9) * offp(0));
    // Mighty Blow: +1 to the armour, or to the injury if the armour broke anyway
    let mb = Hit { mb: true, ..Hit::default() };
    close(pf(&gs, hit(&gs, a(0), mb), hurt), ge(8));
    close(pf(&gs, hit(&gs, a(0), mb), gone), ge(9) * offp(1) + pmf2d6(8) as f64 * offp(0));
    // Claws against AV 10: a natural 8+
    gs.players[a(0)].av = 10;
    let claws = Hit { claws: true, ..Hit::default() };
    close(pf(&gs, hit(&gs, a(0), claws), hurt), ge(8));
    // Iron Hard Skin: no Claws, no armour modifiers; Mighty Blow can still go on the injury
    gs.players[a(0)].skills = skill::IRON_HARD_SKIN;
    close(pf(&gs, hit(&gs, a(0), claws), hurt), ge(10));
    close(pf(&gs, hit(&gs, a(0), mb), hurt), ge(10));
    close(pf(&gs, hit(&gs, a(0), mb), gone), ge(10) * offp(1));
    // a Chainsaw player knocked down: +3
    gs.players[a(0)].skills = skill::CHAINSAW;
    gs.players[a(0)].av = 9;
    close(pf(&gs, hit(&gs, a(0), Hit::default()), hurt), ge(6));
    // Stab-like: no modifiers at all
    close(pf(&gs, hit(&gs, a(0), Hit { plain: true, mb: true, ..Hit::default() }), hurt), ge(9));
}

#[test]
fn regeneration_steady_footing_safe_pair_of_hands() {
    covers!(REGENERATION, STEADY_FOOTING, SAFE_PAIR_OF_HANDS);
    let mut gs = scene();
    put_with(&mut gs, a(0), 11, 7, skill::REGENERATION);
    let cas = table(false, false, 0)[2];
    close(pf(&gs, hit(&gs, a(0), Hit::default()), |g| g.players[a(0)].status == Status::Cas), ge(9) * cas * 0.5);
    close(pf(&gs, hit(&gs, a(0), Hit::default()), |g| g.players[a(0)].status == Status::Reserve), ge(9) * cas * 0.5);
    gs.players[a(0)].skills = skill::STEADY_FOOTING;
    close(pf(&gs, hit(&gs, a(0), Hit::default()), |g| standing_at(g, a(0), at(11, 7))), 1.0 / 6.0);
    // placed prone is not knocked down: Steady Footing does not apply
    close(pf(&gs, hit(&gs, a(0), Hit { prone: true, ..Hit::default() }), |g| standing_at(g, a(0), at(11, 7))), 0.0);
    // Safe Pair of Hands: the ball goes to one chosen square, it does not bounce
    gs.players[a(0)].skills = skill::SAFE_PAIR_OF_HANDS;
    gs.ball = Ball::Held(a(0));
    let outs = outs_fn(&gs, hit(&gs, a(0), Hit::default()));
    let first = outs[0].0.ball;
    assert!(matches!(first, Ball::Loose(p) if p.dist(at(11, 7)) == 1));
    assert!(outs.iter().all(|o| o.0.ball == first));
}

#[test]
fn plague_ridden_masters_of_undeath_and_decay() {
    covers!(PLAGUE_RIDDEN, DECAY);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::PLAGUE_RIDDEN);
    put(&mut gs, a(0), 11, 7);
    let n0 = gs.players.len();
    let cas = table(false, false, 0)[2];
    let by = Hit { by: Some(h(0)), block: true, ..Hit::default() };
    let raised = move |g: &GameState| g.players.len() == n0 + 1 && g.players[n0].team == 0 && g.players[n0].status == Status::Reserve;
    close(pf(&gs, hit(&gs, a(0), by), raised), ge(9) * cas / 8.0);
    // not from a non-Block knock-down, not against Decay / Regeneration / Stunty / Big Guys
    close(pf(&gs, hit(&gs, a(0), Hit { by: Some(h(0)), ..Hit::default() }), raised), 0.0);
    for sk in [skill::DECAY, skill::REGENERATION, skill::STUNTY, skill::LONER_4] {
        gs.players[a(0)].skills = sk;
        close(pf(&gs, hit(&gs, a(0), by), raised), 0.0);
    }
    // only once per game
    gs.players[a(0)].skills = 0;
    gs.teams[0].raised = true;
    close(pf(&gs, hit(&gs, a(0), by), raised), 0.0);
    // Masters of Undeath: any Dead ST 4 or less non-Stunty victim; Decay makes Dead likelier
    gs.teams[0].raised = false;
    gs.players[h(0)].skills = 0;
    gs.teams[0].race = intern("Shambling Undead");
    let nb = Hit { by: Some(h(0)), ..Hit::default() };
    close(pf(&gs, hit(&gs, a(0), nb), raised), ge(9) * cas / 8.0);
    gs.players[a(0)].skills = skill::DECAY;
    close(pf(&gs, hit(&gs, a(0), nb), raised), ge(9) * cas * 3.0 / 16.0);
    gs.players[a(0)].st = 5;
    close(pf(&gs, hit(&gs, a(0), nb), raised), 0.0);
}

#[test]
fn the_crowd_injures_and_the_active_team_turns_over() {
    let mut gs = scene();
    put(&mut gs, h(0), 11, 1);
    put(&mut gs, a(0), 11, 0);
    let pushes = 4.0 / 6.0;
    let offp = table(false, false, 0)[1] + table(false, false, 0)[2];
    close(prob(&gs, &blk(), |g| off(g, a(0))), pushes + 1.0 / 6.0 * ge(9) * offp);
    close(prob(&gs, &blk(), |g| g.players[a(0)].status == Status::Reserve), pushes * table(false, false, 0)[0]);
    // our own player in the crowd (pushed by a Ball & Chain team-mate here: a crowd push) is a turnover
    let mut g = scene();
    put(&mut g, h(0), 11, 0);
    g.crowd25(h(0), at(11, 0));
    assert!(g.turnover);
}

// ------------------------------------------------------------------ passing and catching

fn pass_scene() -> GameState {
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, h(1), 13, 7);
    gs.ball = Ball::Held(h(0));
    gs
}

fn pass() -> Action {
    Action::Pass { pid: h(0), path: vec![], target: h(1) }
}

#[test]
fn safe_pass_nerves_of_steel_disturbing_presence_pass() {
    covers!(SAFE_PASS, NERVES_OF_STEEL, DISTURBING_PRESENCE, PASS);
    let gs = pass_scene();
    let base = prob(&gs, &pass(), turned_over);
    let mut g = gs.clone();
    g.players[h(0)].skills = skill::SAFE_PASS;
    // a fumble very rarely bounces back into the passer's hands
    near(prob(&g, &pass(), turned_over), base - 1.0 / 6.0, 0.0);
    let d = base - prob(&g, &pass(), turned_over);
    assert!(d > 1.0 / 6.0 - 0.002 && d < 1.0 / 6.0 + 1e-6, "{d}");
    // a marker behind the passer: −1, unless Nerves of Steel
    let mut marked = gs.clone();
    put(&mut marked, a(0), 9, 7);
    let pm = prob(&marked, &pass(), turned_over);
    assert!(pm > base + 0.05);
    marked.players[h(0)].skills = skill::NERVES_OF_STEEL;
    // (the marker is still in the way of a bouncing ball)
    assert!((prob(&marked, &pass(), turned_over) - base).abs() < 0.003);
    // Disturbing Presence within 3 squares: the same −1 as that marker
    let mut dp = gs.clone();
    put_with(&mut dp, a(0), 8, 10, skill::DISTURBING_PRESENCE);
    // (the two differ only through where a loose ball can bounce)
    assert!((prob(&dp, &pass(), turned_over) - pm).abs() < 0.003);
    // Pass re-rolls a failed pass
    let mut g = gs.clone();
    g.players[h(0)].skills = skill::PASS;
    assert!(prob(&g, &pass(), turned_over) < base - 0.05);
}

#[test]
fn interceptions_stunty_no_ball_cloud_burster_hail_mary() {
    covers!(CLOUD_BURSTER, HAIL_MARY_PASS);
    let mut gs = pass_scene();
    gs.remove_player(h(1), Status::Reserve);
    put(&mut gs, h(1), 14, 7); // Short pass: accurate on 5+, fumbles on 1-2
    put(&mut gs, a(0), 12, 7);
    gs.players[a(0)].ag = 2;
    let caught = |g: &GameState| g.ball == Ball::Held(a(0));
    let p = prob(&gs, &pass(), caught);
    let exact = 2.0 / 6.0 * pt(5) + 2.0 / 6.0 * pt(4);
    assert!(p >= exact - 1e-9 && p < exact + 0.03, "{p} vs {exact}");
    gs.players[a(0)].skills = skill::STUNTY;
    let p = prob(&gs, &pass(), caught);
    let exact = 2.0 / 6.0 * pt(6) + 2.0 / 6.0 * pt(5);
    assert!(p >= exact - 1e-9 && p < exact + 0.03, "{p} vs {exact}");
    gs.players[a(0)].skills = skill::NO_BALL;
    close(prob(&gs, &pass(), caught), 0.0);
    gs.players[a(0)].skills = 0;
    gs.players[h(0)].skills = skill::CLOUD_BURSTER;
    let p = prob(&gs, &pass(), caught);
    assert!(p < 0.03, "{p}");
    // Hail Mary: out of range is allowed, never accurate, never intercepted
    let mut gs = pass_scene();
    gs.remove_player(h(1), Status::Reserve);
    put(&mut gs, h(1), 24, 7);
    put(&mut gs, a(0), 15, 7);
    let far = |g: &GameState| legal_actions(g).iter().any(|c| matches!(&c.action, Action::Pass { target, path, .. } if *target == h(1) && path.is_empty()));
    assert!(!far(&gs));
    gs.players[h(0)].skills = skill::HAIL_MARY_PASS;
    assert!(far(&gs));
    // (only a ball scattering and bouncing a long way can reach it)
    assert!(prob(&gs, &pass(), |g| g.ball == Ball::Held(a(0))) < 0.002);
    close(prob(&gs, &pass(), |g| g.ball == Ball::Held(h(1)) && g.stats.completions[0] == 1), prob(&gs, &pass(), |g| g.ball == Ball::Held(h(1))));
}

#[test]
fn animosity_my_ball_and_handoffs() {
    covers!(ANIMOSITY, MY_BALL);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::ANIMOSITY | skill::NO_BALL);
    put(&mut gs, h(1), 11, 7);
    gs.ball = Ball::Held(h(0));
    let ho = Action::HandOff { pid: h(0), path: vec![], target: h(1) };
    close(prob(&gs, &ho, |g| g.ball == Ball::Held(h(0)) && !turned_over(g)), 1.0 / 6.0);
    // Underworld Denizens' Animosity is against Goblins only
    gs.teams[0].race = intern("Underworld Denizens");
    gs.players[h(1)].position = intern("Skaven Clanrat");
    close(prob(&gs, &ho, |g| g.ball == Ball::Held(h(0))), 0.0);
    gs.players[h(1)].position = intern("Goblin Lineman");
    close(prob(&gs, &ho, |g| g.ball == Ball::Held(h(0)) && !turned_over(g)), 1.0 / 6.0);
    // My Ball: no pass or hand-off is offered
    let mut gs = pass_scene();
    gs.players[h(0)].skills = skill::MY_BALL;
    assert!(!legal_actions(&gs).iter().any(|c| matches!(c.action, Action::Pass { .. } | Action::HandOff { .. })));
}

#[test]
fn catching_catch_diving_catch_no_ball_distracted() {
    covers!(CATCH, DIVING_CATCH);
    let mut gs = scene();
    put(&mut gs, h(1), 12, 7);
    let arrive = |bounce: bool| move |g: &mut GameState| g.arrive25(at(12, 7), 0, 0, bounce);
    let held = |g: &GameState| g.ball == Ball::Held(h(1));
    close(pf(&gs, arrive(false), held), pt(3));
    gs.players[h(1)].skills = skill::CATCH;
    close(pf(&gs, arrive(false), held), 1.0 - (1.0 - pt(3)) * (1.0 - pt(3)));
    // Nerves of Steel ignores the markers when catching
    put(&mut gs, a(0), 13, 7);
    gs.players[h(1)].skills = 0;
    // (a dropped ball can bounce off the marker back to the catcher)
    near(pf(&gs, arrive(false), held), pt(4), 0.005);
    gs.players[h(1)].skills = skill::NERVES_OF_STEEL;
    near(pf(&gs, arrive(false), held), pt(3), 0.005);
    gs.players[h(1)].skills = skill::NO_BALL;
    close(pf(&gs, arrive(false), held), 0.0);
    gs.players[h(1)].skills = 0;
    gs.players[h(1)].flags = flag::DISTRACTED;
    close(pf(&gs, arrive(false), held), 0.0);
    // Diving Catch: a ball landing next to the player (not a bounce)
    let mut gs = scene();
    put_with(&mut gs, h(1), 13, 7, skill::DIVING_CATCH);
    // (+ the dropped ball bouncing onto it: 1/8 of the misses, caught on 4+)
    close(pf(&gs, arrive(false), held), pt(3) + (1.0 - pt(3)) / 8.0 * pt(4));
    close(pf(&gs, arrive(true), held), 0.0);
    // and +1 for an accurate pass to it
    let mut gs = pass_scene();
    let p0 = prob(&gs, &pass(), |g| g.ball == Ball::Held(h(1)));
    gs.players[h(1)].skills = skill::DIVING_CATCH;
    assert!(prob(&gs, &pass(), |g| g.ball == Ball::Held(h(1))) > p0 + 0.03);
}

#[test]
fn on_the_ball_give_and_go_punt() {
    covers!(ON_THE_BALL, GIVE_AND_GO, PUNT);
    let mut gs = pass_scene();
    put_with(&mut gs, a(0), 17, 10, skill::ON_THE_BALL);
    let d0 = at(17, 10).dist(at(13, 7));
    close(prob(&gs, &pass(), |g| pos(g, a(0)).is_some_and(|p| p.dist(at(13, 7)) < d0)), 1.0);
    // Give and Go: after the hand-off, the giver moves on to a safer square
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::GIVE_AND_GO);
    put(&mut gs, h(1), 11, 7);
    put(&mut gs, a(0), 12, 9);
    gs.ball = Ball::Held(h(0));
    let ho = Action::HandOff { pid: h(0), path: vec![], target: h(1) };
    let got = prob(&gs, &ho, |g| g.ball == Ball::Held(h(1)));
    assert!(got > 0.5);
    let clean = prob(&gs, &ho, |g| g.ball == Ball::Held(h(1)) && !turned_over(g));
    close(prob(&gs, &ho, |g| g.ball == Ball::Held(h(1)) && !turned_over(g) && pos(g, h(0)) != Some(at(10, 7))), clean);
    // Punt: D6 squares forward, never a turnover on an empty pitch
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::PUNT);
    gs.ball = Ball::Held(h(0));
    let punt = Action::Punt { pid: h(0), path: vec![] };
    close(prob(&gs, &punt, turned_over), 0.0);
    close(prob(&gs, &punt, |g| matches!(g.ball, Ball::Loose(p) if (11..=16).contains(&p.x) && (p.x - 10) >= (p.y - 7).abs())), 1.0);
}

// ------------------------------------------------------------------ activation traits

fn moved(g: &GameState, pid: usize, from: Pos) -> bool {
    pos(g, pid) != Some(from)
}

fn distracted(g: &GameState, pid: usize) -> bool {
    g.players[pid].flags & flag::DISTRACTED != 0
}

#[test]
fn bone_head_really_stupid_and_distraction() {
    covers!(BONE_HEAD, REALLY_STUPID);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::BONE_HEAD);
    let go = mv(h(0), &[(9, 7)]);
    close(prob(&gs, &go, |g| distracted(g, h(0)) && !moved(g, h(0), at(10, 7))), 1.0 / 6.0);
    close(prob(&gs, &go, turned_over), 0.0);
    // a Distracted player has no tackle zone; it clears at its next activation
    let mut g = gs.clone();
    put(&mut g, a(0), 11, 7);
    g.players[h(0)].flags = flag::DISTRACTED;
    assert_eq!(g.opp_tz(at(11, 7), 1), 0);
    g.players[h(0)].skills = 0;
    close(prob(&g, &go, |x| !distracted(x, h(0))), 1.0);
    // Really Stupid: 4+, 2+ next to a standing team-mate without it
    gs.players[h(0)].skills = skill::REALLY_STUPID;
    close(prob(&gs, &go, |g| moved(g, h(0), at(10, 7))), pt(4));
    put(&mut gs, h(1), 11, 8);
    close(prob(&gs, &go, |g| moved(g, h(0), at(10, 7))), pt(2));
    gs.players[h(1)].skills = skill::REALLY_STUPID;
    close(prob(&gs, &go, |g| moved(g, h(0), at(10, 7))), pt(4));
    gs.players[h(1)].skills = 0;
    gs.players[h(1)].flags = flag::DISTRACTED;
    close(prob(&gs, &go, |g| moved(g, h(0), at(10, 7))), pt(4));
}

#[test]
fn unchannelled_fury_and_animal_savagery() {
    covers!(UNCHANNELLED_FURY, ANIMAL_SAVAGERY);
    let mut gs = duel(skill::UNCHANNELLED_FURY, 0);
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| standing_at(g, h(0), at(9, 7))), pt(4) * pt(3));
    close(prob(&gs, &blk(), |g| down(g, a(0))), pt(2) * 0.5);
    // Animal Savagery: on a failure it lashes out at a team-mate, then goes on
    gs.players[h(0)].skills = skill::ANIMAL_SAVAGERY;
    put(&mut gs, h(1), 9, 8);
    close(prob(&gs, &blk(), |g| down(g, h(1))), 1.0 / 6.0);
    close(prob(&gs, &blk(), |g| down(g, a(0))), 0.5);
    close(prob(&gs, &blk(), turned_over), 2.0 / 6.0);
    // with nobody to hit, it is Distracted
    gs.remove_player(h(1), Status::Reserve);
    close(prob(&gs, &blk(), |g| distracted(g, h(0))), 1.0 / 6.0);
}

#[test]
fn take_root() {
    covers!(TAKE_ROOT);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::TAKE_ROOT);
    let go = mv(h(0), &[(9, 7)]);
    close(prob(&gs, &go, |g| g.players[h(0)].flags & flag::ROOTED != 0 && !moved(g, h(0), at(10, 7))), 1.0 / 6.0);
    // rooted: cannot be pushed, cannot follow up
    gs.players[h(0)].flags = flag::ROOTED;
    let mut g = gs.clone();
    put(&mut g, a(0), 11, 7);
    assert_eq!(g.push25(at(11, 7), h(0), Some(a(0)), false), (false, false));
    let mut g = duel(0, 0);
    g.players[h(0)].flags = flag::ROOTED;
    close(prob(&g, &blk(), |x| pos(x, h(0)) == Some(at(11, 7))), 0.0);
    // the knock-down ends it
    let mut g = gs.clone();
    g.knock_down25(h(0), Hit { prone: true, ..Hit::default() });
    assert_eq!(g.players[h(0)].flags & flag::ROOTED, 0);
    // and so does the end of the drive
    gs.drive_end25();
    assert_eq!(gs.players[h(0)].flags, 0);
}

#[test]
fn bloodlust_bites_a_thrall_or_turns_over() {
    covers!(BLOODLUST_2, BLOODLUST_3);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::BLOODLUST_2);
    gs.ball = Ball::Held(h(0));
    let go = mv(h(0), &[(9, 7)]);
    // fails on a 1: no Thrall to bite, so a turnover, Distracted, the ball dropped
    close(prob(&gs, &go, |g| turned_over(g) && distracted(g, h(0)) && g.ball != Ball::Held(h(0))), 1.0 / 6.0);
    // a Thrall next to the end square is bitten instead
    put(&mut gs, h(1), 8, 7);
    gs.players[h(1)].position = intern("Thrall Lineman");
    close(prob(&gs, &go, turned_over), 0.0);
    close(prob(&gs, &go, |g| down(g, h(1))), 1.0 / 6.0);
    // Bloodlust (3+): 3+ to move, 2+ (+1) to block
    gs.remove_player(h(1), Status::Reserve);
    gs.players[h(0)].skills = skill::BLOODLUST_3;
    close(prob(&gs, &go, turned_over), 2.0 / 6.0);
    let mut g = duel(skill::BLOODLUST_3 | skill::BLOCK, 0);
    g.ball = Ball::Out;
    // (unless the vampire was knocked out of the game by the block first: no bite then)
    let offp = table(false, false, 0)[1] + table(false, false, 0)[2];
    close(prob(&g, &blk(), |x| distracted(x, h(0))), 1.0 / 6.0 * (1.0 - 1.0 / 6.0 * ge(9) * offp));
}

#[test]
fn squig_rage_and_restraint() {
    covers!(SQUIG_RAGE, SQUIG_RESTRAINT);
    let mut gs = duel(skill::SQUIG_RAGE | skill::DODGE | skill::BLOCK, 0);
    // declared a move away: on 1-2 it must block the opponent it marks instead
    let go = mv(h(0), &[(9, 7)]);
    close(prob(&gs, &go, |g| down(g, a(0))), 2.0 / 6.0 * 0.5);
    // a Squig Restraint team-mate within 3 squares: no roll
    put_with(&mut gs, h(1), 7, 7, skill::SQUIG_RESTRAINT);
    close(prob(&gs, &go, |g| down(g, a(0))), 0.0);
    // nobody to block: Distracted
    let mut g = scene();
    put_with(&mut g, h(0), 10, 7, skill::SQUIG_RAGE);
    close(prob(&g, &go, |x| distracted(x, h(0))), 2.0 / 6.0);
}

#[test]
fn loner_team_captain_and_pro() {
    covers!(LONER_3, LONER_4, PRO);
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    gs.teams[0].rerolls_left = 1;
    let go = mv(h(0), &[(9, 7)]);
    let ok = |g: &GameState| standing_at(g, h(0), at(9, 7));
    let p = pt(3);
    close(prob(&gs, &go, ok), p + (1.0 - p) * p);
    gs.players[h(0)].skills = skill::LONER_4;
    close(prob(&gs, &go, ok), p + (1.0 - p) * pt(4) * p);
    gs.players[h(0)].skills = skill::LONER_3;
    close(prob(&gs, &go, ok), p + (1.0 - p) * pt(3) * p);
    // the re-roll is spent even when Loner fails
    close(prob(&gs, &go, |g| g.teams[0].rerolls_left == 0), 1.0 - p);
    // Team Captain on the pitch: a natural 6 gives the re-roll back
    gs.players[h(0)].skills = 0;
    put(&mut gs, h(1), 3, 3);
    gs.teams[0].captain = Some(h(1));
    close(prob(&gs, &go, |g| g.teams[0].rerolls_left == 1), p + (1.0 - p) / 6.0);
    gs.remove_player(h(1), Status::Reserve);
    close(prob(&gs, &go, |g| g.teams[0].rerolls_left == 1), p);
    // Pro: 3+ to re-roll one die per activation (when no team re-roll)
    gs.teams[0].rerolls_left = 0;
    gs.players[h(0)].skills = skill::PRO;
    close(prob(&gs, &go, ok), p + (1.0 - p) * pt(3) * p);
}

#[test]
fn pick_me_up_secret_weapon_swarming_insignificant() {
    covers!(PICK_ME_UP, SECRET_WEAPON, INSIGNIFICANT);
    let mut gs = scene();
    put_with(&mut gs, a(1), 15, 7, skill::PICK_ME_UP);
    put(&mut gs, a(2), 17, 9);
    put(&mut gs, a(3), 19, 7);
    gs.players[a(2)].status = Status::Prone;
    gs.players[a(3)].status = Status::Prone;
    // at the end of our turn, their Prone players within 3 squares get up on 5+
    close(prob(&gs, &Action::EndTurn, |g| g.players[a(2)].status == Status::Standing), pt(5));
    close(prob(&gs, &Action::EndTurn, |g| g.players[a(3)].status == Status::Standing), 0.0);
    // Secret Weapons on the pitch are sent off at the end of the drive
    let mut g = scene();
    put_with(&mut g, h(0), 10, 7, skill::SECRET_WEAPON);
    put(&mut g, h(1), 10, 8);
    g.drive_end25();
    assert!(off(&g, h(0)) && g.players[h(0)].status == Status::Cas);
    assert!(!off(&g, h(1)));
    // Swarming: D3 extra Snotling Linemen
    let mut g = scene();
    g.teams[0].race = intern("Snotling");
    for k in 0..6 {
        g.players[h(k)].position = intern("Snotling Lineman");
    }
    for n in 1..=3usize {
        close(pf(&g, |x| x.swarm25(), |x| x.players.iter().filter(|p| p.team == 0 && p.pos.is_some()).count() == n), 1.0 / 3.0);
    }
    // Insignificant: no roster has more Insignificant players than others
    for race in ["snotling", "underworld_denizens", "ogre"] {
        let t = team(race);
        let ins = t.players.iter().filter(|p| p.skills & skill::INSIGNIFICANT != 0).count();
        assert!(ins <= t.players.len() - ins, "{race}");
    }
}

// ------------------------------------------------------------------ special actions

fn special(kind: Spec) -> Action {
    Action::Special { pid: h(0), path: vec![], target: a(0), kind }
}

#[test]
fn stab_vomit_fire_gaze_chainsaw_chomp() {
    covers!(STAB, PROJECTILE_VOMIT, BREATHE_FIRE, HYPNOTIC_GAZE, MONSTROUS_MOUTH);
    let gs = duel(skill::STAB | skill::MIGHTY_BLOW, 0);
    close(prob(&gs, &special(Spec::Stab), |g| down(g, a(0))), ge(9));
    close(prob(&gs, &special(Spec::Stab), turned_over), 0.0);
    let gs = duel(skill::PROJECTILE_VOMIT, 0);
    close(prob(&gs, &special(Spec::Vomit), |g| down(g, a(0))), 5.0 / 6.0 * ge(9));
    close(prob(&gs, &special(Spec::Vomit), |g| down(g, h(0))), 1.0 / 6.0 * ge(9));
    close(prob(&gs, &special(Spec::Vomit), turned_over), 1.0 / 6.0 * ge(9));
    // Breathe Fire: 1 we go down, 4+ prone, natural 6 knocked down; −1 against ST 5+
    let mut gs = duel(skill::BREATHE_FIRE, 0);
    close(prob(&gs, &special(Spec::Fire), |g| down(g, a(0))), 3.0 / 6.0);
    close(prob(&gs, &special(Spec::Fire), |g| down(g, h(0))), 1.0 / 6.0);
    close(prob(&gs, &special(Spec::Fire), |g| down(g, a(0)) && g.players[a(0)].status != Status::Prone), 1.0 / 6.0 * ge(9));
    gs.players[a(0)].st = 5;
    close(prob(&gs, &special(Spec::Fire), |g| down(g, a(0))), 2.0 / 6.0);
    close(prob(&gs, &special(Spec::Fire), |g| down(g, h(0))), 2.0 / 6.0);
    let gs = duel(skill::HYPNOTIC_GAZE, 0);
    close(prob(&gs, &special(Spec::Gaze), |g| distracted(g, a(0))), pt(3));
    // a gaze after a move is not the Blitz
    let mut g = scene();
    put_with(&mut g, h(0), 8, 7, skill::HYPNOTIC_GAZE);
    put(&mut g, a(0), 11, 7);
    let gaze = Action::Special { pid: h(0), path: vec![at(9, 7), at(10, 7)], target: a(0), kind: Spec::Gaze };
    close(prob(&g, &gaze, |x| !x.teams[0].blitz_used), 1.0);
    let stab_blitz = Action::Special { pid: h(0), path: vec![at(9, 7), at(10, 7)], target: a(0), kind: Spec::Stab };
    g.players[h(0)].skills = skill::STAB;
    close(prob(&g, &stab_blitz, |x| x.teams[0].blitz_used), 1.0);
    let mut gs = duel(skill::CHAINSAW, 0);
    close(prob(&gs, &special(Spec::Chainsaw), |g| down(g, h(0))), 1.0 / 6.0);
    close(prob(&gs, &special(Spec::Chainsaw), |g| down(g, a(0))), 5.0 / 6.0 * ge(6));
    gs.players[a(0)].skills = skill::IRON_HARD_SKIN;
    close(prob(&gs, &special(Spec::Chainsaw), |g| down(g, a(0))), 5.0 / 6.0 * ge(9));
    let gs = duel(skill::MONSTROUS_MOUTH, 0);
    close(prob(&gs, &special(Spec::Chomp), |g| g.players[a(0)].flags & flag::CHOMPED != 0), pt(3));
    // Foul Appearance applies to special actions too
    let gs = duel(skill::STAB, skill::FOUL_APPEARANCE);
    close(prob(&gs, &special(Spec::Stab), |g| down(g, a(0))), 5.0 / 6.0 * ge(9));
}

#[test]
fn fouls_dirty_player_assists_and_sending_off() {
    covers!(DIRTY_PLAYER);
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    gs.players[a(0)].status = Status::Prone;
    let foul = Action::Foul { pid: h(0), path: vec![], target: a(0) };
    let offp = |m: i32| table(false, false, m)[1] + table(false, false, m)[2];
    close(prob(&gs, &foul, |g| off(g, a(0))), ge(9) * offp(0));
    // doubles on the armour roll, or on the injury roll after a break: sent off unless a 6
    let mut p_dbl = 0.0;
    for x in 1..=6 {
        for y in 1..=6 {
            let pr = 1.0 / 36.0;
            if x == y {
                p_dbl += pr;
            } else if x + y >= 9 {
                p_dbl += pr / 6.0;
            }
        }
    }
    let sent = |g: &GameState| g.players[h(0)].status == Status::Cas;
    close(prob(&gs, &foul, sent), p_dbl * 5.0 / 6.0);
    close(prob(&gs, &foul, turned_over), p_dbl);
    // Dirty Player: +1 to the armour, or to the injury if the armour broke anyway
    gs.players[h(0)].skills = skill::DIRTY_PLAYER;
    close(prob(&gs, &foul, |g| off(g, a(0))), ge(9) * offp(1) + pmf2d6(8) as f64 * offp(0));
    // an Open team-mate next to the victim: +1; an Open opponent next to the fouler: −1
    gs.players[h(0)].skills = 0;
    put(&mut gs, h(1), 12, 6);
    close(prob(&gs, &foul, |g| g.players[a(0)].status != Status::Prone), ge(8));
    put(&mut gs, a(1), 9, 6);
    close(prob(&gs, &foul, |g| g.players[a(0)].status != Status::Prone), ge(9));
    // Chainsaw: +3, but it can kick back
    let mut g = scene();
    put_with(&mut g, h(0), 10, 7, skill::CHAINSAW);
    put(&mut g, a(0), 11, 7);
    g.players[a(0)].status = Status::Prone;
    close(prob(&g, &foul, |x| x.players[a(0)].status != Status::Prone), 5.0 / 6.0 * ge(6));
}

#[test]
fn throw_team_mate_right_stuff_strong_arm_always_hungry_swoop() {
    covers!(THROW_TEAM_MATE, RIGHT_STUFF, STRONG_ARM, ALWAYS_HUNGRY, SWOOP);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::THROW_TEAM_MATE);
    put_with(&mut gs, h(1), 11, 7, skill::RIGHT_STUFF);
    let throw = Action::Throw { pid: h(0), path: vec![], thrown: h(1), to: at(14, 7), kick: false };
    let lands = |g: &GameState| g.players[h(1)].status == Status::Standing && pos(g, h(1)).is_some();
    // Short throw (−1): superb on 5+, fumbled on 1-2, else subpar (landing −1)
    close(prob(&gs, &throw, lands), 2.0 / 6.0 * pt(3) + 2.0 / 6.0 * pt(4) + 2.0 / 6.0 * pt(4));
    close(prob(&gs, &throw, turned_over), 0.0);
    let mut g = gs.clone();
    g.players[h(0)].skills |= skill::STRONG_ARM;
    close(prob(&g, &throw, lands), 3.0 / 6.0 * pt(3) + 2.0 / 6.0 * pt(4) + 1.0 / 6.0 * pt(4));
    let mut g = gs.clone();
    g.players[h(0)].skills |= skill::ALWAYS_HUNGRY;
    // eaten on 1 then 1 (the only turnover); a squirm (1 then 2+) is a fumbled throw
    close(prob(&g, &throw, turned_over), 1.0 / 36.0);
    let fumble = 2.0 / 6.0;
    close(prob(&g, &throw, lands), 5.0 / 6.0 * (2.0 / 6.0 * pt(3) + 2.0 / 6.0 * pt(4) + fumble * pt(4)) + 5.0 / 36.0 * pt(4));
    let mut g = gs.clone();
    g.players[h(1)].skills |= skill::SWOOP;
    let re = |t: i32| 1.0 - (1.0 - pt(t)) * (1.0 - pt(t));
    close(prob(&g, &throw, lands), 2.0 / 6.0 * re(3) + 2.0 / 6.0 * re(4) + 2.0 / 6.0 * pt(4));
    // no Right Stuff: nothing happens
    let mut g = gs.clone();
    g.players[h(1)].skills = 0;
    close(prob(&g, &throw, |x| standing_at(x, h(1), at(11, 7))), 1.0);
    // a Distracted team-mate always crashes
    let mut g = gs.clone();
    g.players[h(1)].flags = flag::DISTRACTED;
    close(prob(&g, &throw, lands), 0.0);
    // a crash landing knocks the occupant down, without a turnover
    let mut g = gs.clone();
    put(&mut g, a(0), 15, 7);
    g.remove_player(h(1), Status::Reserve);
    g.land25(h(1), at(15, 7), 0, false, false, false, 0);
    assert!(down(&g, a(0)) && !g.turnover);
}

#[test]
fn kick_team_mate_fumble_hurts() {
    covers!(KICK_TEAM_MATE);
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::KICK_TEAM_MATE);
    put_with(&mut gs, h(1), 11, 7, skill::RIGHT_STUFF);
    let kick = Action::Throw { pid: h(0), path: vec![], thrown: h(1), to: at(14, 7), kick: true };
    let offp = table(false, false, 0)[1] + table(false, false, 0)[2];
    let miss = 2.0 / 6.0 * (1.0 - pt(3)) + 2.0 / 6.0 * (1.0 - pt(4));
    close(prob(&gs, &kick, |g| off(g, h(1))), 2.0 / 6.0 + miss * ge(9) * offp);
    close(prob(&gs, &kick, |g| g.teams[0].ktm_used && !g.teams[0].ttm_used), 1.0);
}

#[test]
fn bombs_ball_and_chain() {
    covers!(BOMBARDIER, BALL_AND_CHAIN);
    let mut gs = scene();
    put(&mut gs, a(0), 12, 7);
    put(&mut gs, a(1), 13, 7);
    put(&mut gs, a(2), 12, 8);
    gs.players[a(2)].status = Status::Prone;
    let boom = |g: &mut GameState| g.explode25(at(12, 7));
    close(pf(&gs, boom, |g| down(g, a(0))), 1.0);
    close(pf(&gs, boom, |g| down(g, a(1))), 0.5);
    close(pf(&gs, boom, |g| g.players[a(2)].status != Status::Prone), 0.5 * ge(9));
    // a thrown bomb: fumbled on a 1 (Quick) and explodes on the thrower
    let mut g = scene();
    put_with(&mut g, h(0), 10, 7, skill::BOMBARDIER);
    put(&mut g, a(0), 13, 7);
    assert!(legal_actions(&g).iter().any(|c| matches!(c.action, Action::Bomb { .. })));
    // at an empty square: (+ inaccurate bombs scattering next to the thrower: hit on 4+)
    let bomb = Action::Bomb { pid: h(0), to: at(12, 5) };
    near(prob(&g, &bomb, |x| down(x, h(0))), 1.0 / 6.0, 0.05);
    // a standing player can catch a bomb and throw it on; with No Ball it cannot
    let bomb = Action::Bomb { pid: h(0), to: at(13, 7) };
    let caught = prob_rough(&g, &bomb, |x| down(x, a(0)));
    g.players[a(0)].skills = skill::NO_BALL;
    assert!(prob_rough(&g, &bomb, |x| down(x, a(0))) > caught + 0.2);
    // and an opponent on the line can intercept it
    g.players[a(0)].skills = 0;
    put(&mut g, a(1), 12, 7);
    let mut g2 = g.clone();
    g2.players[a(1)].skills = skill::NO_BALL;
    assert!(prob_rough(&g, &bomb, |x| down(x, h(0))) > prob_rough(&g2, &bomb, |x| down(x, h(0))) + 0.01);
    // Ball & Chain: the only action it has; MA squares, ahead being towards the opponents
    let mut g = scene();
    put_with(&mut g, h(0), 10, 7, skill::BALL_AND_CHAIN);
    g.players[h(0)].ma = 3;
    put(&mut g, a(0), 24, 7);
    let mine: Vec<_> = legal_actions(&g).into_iter().filter(|c| c.action.pid() == Some(h(0))).collect();
    // Chain, and Chain with one or two rushes
    assert_eq!(mine.len(), 3);
    assert!(mine.iter().all(|c| matches!(c.action.base(), Action::Chain { .. })));
    close(prob(&g, &Action::Chain { pid: h(0) }, |x| pos(x, h(0)).is_some_and(|p| p.x == 13 && (p.y - 7).abs() <= 3)), 1.0);
    // any fall of a Ball & Chain player is an injury roll, Stunned counting as KO
    close(pf(&g, |x| { x.knock_down25(h(0), Hit::default()); }, |x| off(x, h(0))), 1.0);
}

#[test]
fn no_skill_is_unknown_and_fumblerooski_is_never_forced() {
    covers!(FUMBLEROOSKI);
    // every skill in every roster parses
    for e in std::fs::read_dir("data/bb2025/races").unwrap() {
        let s = std::fs::read_to_string(e.unwrap().path()).unwrap();
        let v: toml::Value = toml::from_str(&s).unwrap();
        for p in v["positions"].as_array().unwrap() {
            for sk in p["skills"].as_array().unwrap() {
                let n = sk.as_str().unwrap();
                assert!(skill::parse(n).is_some(), "{n}");
            }
        }
    }
    // Fumblerooski is a choice our bots never make: holding the ball, no drop is offered
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::FUMBLEROOSKI);
    gs.ball = Ball::Held(h(0));
    close(prob(&gs, &mv(h(0), &[(9, 7), (8, 7)]), |g| g.ball == Ball::Held(h(0))), 1.0);
}

// ------------------------------------------------------------------ the key

#[test]
fn conditions_survive_the_table_key() {
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put(&mut gs, a(0), 11, 7);
    gs.players[h(0)].flags = flag::DISTRACTED | flag::GOUGED;
    gs.players[a(0)].flags = flag::ROOTED | flag::CHOMPED;
    gs.teams[0].foul_used = true;
    gs.teams[1].bomb_used = true;
    let k = gs.key();
    let g = gs.from_key(&k);
    assert_eq!(g.players[h(0)].flags, flag::DISTRACTED | flag::GOUGED);
    assert_eq!(g.players[a(0)].flags, flag::ROOTED | flag::CHOMPED);
    // (only the active team's once-per-turn flags matter, so only they are kept)
    assert!(g.teams[0].foul_used);
    assert_eq!(g.key(), k);
    // a different condition, a different key
    gs.players[h(0)].flags = 0;
    assert_ne!(gs.key(), k);
}

// ------------------------------------------------------------------ completeness

/// The constant name of a skill (as in `skill::*`).
fn const_name(n: &str) -> String {
    let up = n.to_uppercase().replace('&', "AND").replace(['(', '+', ')'], "");
    let mut s = String::new();
    for c in up.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c);
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    s.trim_matches('_').to_string()
}

#[test]
fn every_skill_is_tested() {
    let src = include_str!("tests.rs");
    let mut covered = std::collections::BTreeSet::new();
    let mut rest = src;
    while let Some(i) = rest.find("covers!(") {
        let tail = &rest[i + 8..];
        let j = tail.find(')').unwrap();
        for w in tail[..j].split(',') {
            let w = w.trim();
            if !w.is_empty() && w.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') {
                covered.insert(w.to_string());
            }
        }
        rest = &tail[j..];
    }
    let names: Vec<String> = skill::NAMES.iter().map(|n| const_name(n)).collect();
    let missing: Vec<&String> = names.iter().filter(|c| !covered.contains(*c)).collect();
    assert!(missing.is_empty(), "skills without a test: {missing:?}");
    let unknown: Vec<&String> = covered.iter().filter(|c| !names.contains(c)).collect();
    assert!(unknown.is_empty(), "covers! names that are not skills: {unknown:?}");
    assert_eq!(names.len(), 94);
}


// ------------------------------------------------------------------ choices declared with the action

fn with(base: Action, opt: super::options::Opt) -> Action {
    Action::Opt { base: Box::new(base), opt }
}

fn o() -> super::options::Opt {
    Default::default()
}

#[test]
fn follow_up_is_a_choice_unless_frenzy_or_taunt() {
    let gs = duel(0, 0);
    let stay = with(blk(), super::options::Opt { stay: true, ..o() });
    close(prob(&gs, &stay, |g| pos(g, h(0)) == Some(at(11, 7))), 0.0);
    close(prob(&gs, &stay, |g| down(g, a(0))), 0.5);
    // offered for every block; not for Frenzy (it must follow up)
    assert!(legal_actions(&gs).iter().any(|c| c.action == stay));
    let gs = duel(skill::FRENZY | skill::BLOCK, 0);
    assert!(!legal_actions(&gs).iter().any(|c| matches!(c.action, Action::Opt { .. })));
    // the target's Taunt makes us follow up anyway
    let gs = duel(0, skill::TAUNT);
    close(prob(&gs, &stay, |g| pos(g, h(0)) == Some(at(11, 7))), 4.0 / 6.0);
}

#[test]
fn grab_wrestle_and_hit_and_run_choices() {
    // Grab: the declared square
    let gs = duel(skill::GRAB, 0);
    let to = with(blk(), super::options::Opt { push: Some(at(12, 8)), ..o() });
    let offp = table(false, false, 0)[1] + table(false, false, 0)[2];
    close(prob(&gs, &to, |g| pos(g, a(0)) == Some(at(12, 8))), 4.0 / 6.0 - 2.0 / 6.0 * ge(9) * offp);
    let to = with(blk(), super::options::Opt { push: Some(at(10, 8)), ..o() });
    close(prob(&gs, &to, |g| pos(g, a(0)) == Some(at(10, 8))), 4.0 / 6.0 - 2.0 / 6.0 * ge(9) * offp);
    assert!(legal_actions(&gs).iter().filter(|c| matches!(&c.action, Action::Opt { opt, .. } if opt.push.is_some())).count() >= 7);
    // Wrestle can be left unused: then Both Down knocks both down
    let gs = duel(skill::WRESTLE, 0);
    let no = with(blk(), super::options::Opt { no_wrestle: true, ..o() });
    close(prob(&gs, &no, turned_over), 2.0 / 6.0);
    close(prob(&gs, &blk(), turned_over), 1.0 / 6.0);
    // Hit and Run: stay, or step the way declared
    let gs = duel(skill::HIT_AND_RUN | skill::BLOCK, 0);
    let stay = with(blk(), super::options::Opt { run: Some(None), stay: true, ..o() });
    close(prob(&gs, &stay, |g| pos(g, h(0)) == Some(at(10, 7)) || off(g, h(0))), 1.0);
    let back = with(blk(), super::options::Opt { run: Some(Some((-1, 0))), stay: true, ..o() });
    // after a push or a knock-down (no follow-up) the step back is free of opponents
    let up = 5.0 / 6.0;
    close(prob(&gs, &back, |g| pos(g, h(0)) == Some(at(9, 7))), up);
}

#[test]
fn give_and_go_fumblerooski_and_chain_rushes_as_choices() {
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::GIVE_AND_GO);
    put(&mut gs, h(1), 11, 7);
    gs.ball = Ball::Held(h(0));
    let ho = Action::HandOff { pid: h(0), path: vec![], target: h(1) };
    let caught = pt(3);
    let none = with(ho.clone(), super::options::Opt { go: Some(None), ..o() });
    // (+ a dropped hand-off bouncing back to the receiver)
    near(prob(&gs, &none, |g| g.ball == Ball::Held(h(1)) && pos(g, h(0)) == Some(at(10, 7))), caught, 0.005);
    let there = with(ho.clone(), super::options::Opt { go: Some(Some(at(7, 4))), ..o() });
    close(prob(&gs, &there, |g| g.ball == Ball::Held(h(1)) && !turned_over(g) && pos(g, h(0)) == Some(at(7, 4))), caught);
    assert!(legal_actions(&gs).iter().filter(|c| matches!(&c.action, Action::Opt { opt, .. } if opt.go.is_some())).count() >= 2);
    // Fumblerooski: leave the ball on the start square, no turnover
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::FUMBLEROOSKI);
    gs.ball = Ball::Held(h(0));
    let drop = with(mv(h(0), &[(9, 7), (8, 7)]), super::options::Opt { drop: Some(at(10, 7)), ..o() });
    close(prob(&gs, &drop, |g| g.ball == Ball::Loose(at(10, 7)) && standing_at(g, h(0), at(8, 7)) && !turned_over(g)), 1.0);
    let drop = with(mv(h(0), &[(9, 7), (8, 7)]), super::options::Opt { drop: Some(at(9, 7)), ..o() });
    close(prob(&gs, &drop, |g| g.ball == Ball::Loose(at(9, 7))), 1.0);
    assert!(legal_actions(&gs).iter().any(|c| matches!(&c.action, Action::Opt { opt, .. } if opt.drop.is_some())));
    // Ball & Chain: two rushes after its MA, 2+ each (falling on a 1 after entering the square)
    let mut g = scene();
    put_with(&mut g, h(0), 10, 7, skill::BALL_AND_CHAIN);
    g.players[h(0)].ma = 3;
    put(&mut g, a(0), 24, 7);
    let rush2 = with(Action::Chain { pid: h(0) }, super::options::Opt { rush: 2, ..o() });
    close(prob(&g, &rush2, |x| pos(x, h(0)).is_some_and(|p| p.x == 15) && !down(x, h(0))), pt(2) * pt(2));
    close(prob(&g, &rush2, |x| off(x, h(0))), 1.0 - pt(2) * pt(2));
}

#[test]
fn hail_mary_at_an_empty_square_and_throws_after_a_move() {
    let mut gs = scene();
    put_with(&mut gs, h(0), 10, 7, skill::HAIL_MARY_PASS);
    put(&mut gs, h(1), 22, 7);
    put(&mut gs, a(0), 16, 7);
    gs.ball = Ball::Held(h(0));
    let hm = Action::HailMary { pid: h(0), path: vec![], to: at(21, 7) };
    assert!(legal_actions(&gs).iter().any(|c| matches!(c.action, Action::HailMary { .. })));
    // never intercepted; a fumble (1, or 2-4 with the Long Bomb −3) is a turnover
    assert!(prob(&gs, &hm, |g| g.ball == Ball::Held(a(0))) < 0.002);
    assert!(prob(&gs, &hm, turned_over) >= 4.0 / 6.0 - 1e-9);
    // Throw Team-mate after a move next to the team-mate (here one safe step)
    let mut gs = scene();
    put_with(&mut gs, h(0), 9, 6, skill::THROW_TEAM_MATE);
    put_with(&mut gs, h(1), 11, 7, skill::RIGHT_STUFF);
    let throw = Action::Throw { pid: h(0), path: vec![at(10, 7)], thrown: h(1), to: at(14, 7), kick: false };
    let lands = |g: &GameState| g.players[h(1)].status == Status::Standing && pos(g, h(1)).is_some_and(|p| p != at(11, 7));
    // landing back on (11,7): a fumble (1 in 8), or a scatter of three steps west (7 in 512)
    let back = 2.0 / 6.0 * pt(4) / 8.0 + 7.0 / 512.0 * (2.0 / 6.0 * pt(3) + 2.0 / 6.0 * pt(4));
    close(prob(&gs, &throw, lands), 2.0 / 6.0 * pt(3) + 2.0 / 6.0 * pt(4) + 2.0 / 6.0 * pt(4) - back);
    assert!(legal_actions(&gs).iter().any(|c| matches!(&c.action, Action::Throw { path, .. } if !path.is_empty())));
}

#[test]
fn shadowing_uses_are_limited_by_ma() {
    let mut gs = scene();
    put(&mut gs, h(0), 10, 7);
    put_with(&mut gs, a(0), 11, 7, skill::SHADOWING);
    gs.players[a(0)].ma = 2;
    gs.players[a(0)].shadows = 2;
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| pos(g, a(0)) == Some(at(10, 7))), 0.0);
    // (it follows on 4+ whether the dodge works or not)
    gs.players[a(0)].shadows = 1;
    close(prob(&gs, &mv(h(0), &[(9, 7)]), |g| pos(g, a(0)) == Some(at(10, 7))), 0.5);
}

#[test]
fn on_the_ball_and_diving_catch_at_the_kick_off() {
    // On the Ball: an Open receiver moves up to 3 squares towards where the kick will land
    let mut gs = scene();
    put_with(&mut gs, h(0), 5, 7, skill::ON_THE_BALL);
    gs.on_the_ball_kick25(0, at(9, 7));
    assert_eq!(pos(&gs, h(0)).unwrap().dist(at(9, 7)), 1);
    let mut gs = scene();
    put_with(&mut gs, h(0), 5, 7, skill::ON_THE_BALL);
    put(&mut gs, a(0), 6, 8); // marked: not Open
    gs.on_the_ball_kick25(0, at(9, 7));
    assert_eq!(pos(&gs, h(0)), Some(at(5, 7)));
    // never into the other half
    let mut gs = scene();
    put_with(&mut gs, h(0), 11, 7, skill::ON_THE_BALL);
    gs.on_the_ball_kick25(0, at(12, 7));
    assert!(pos(&gs, h(0)).unwrap().x <= 12);
    gs.on_the_ball_kick25(0, at(16, 7));
    assert!(pos(&gs, h(0)).unwrap().x <= 12);
    // Diving Catch: receivers with it catch more kick-offs
    let gs = scene();
    let catch = |g: &GameState| matches!(g.ball, Ball::Held(c) if g.players[c].team == 0);
    let kick = |g: &mut GameState| g.kickoff25(1, &[]);
    let p0 = {
        let (mut y, mut t) = (0.0, 0.0);
        walk_eps(&gs, &kick, |g, p| { t += p; if catch(g) { y += p; } }, 1e-4);
        y / t
    };
    let mut g1 = gs.clone();
    for k in 0..12 {
        g1.players[h(k)].skills = skill::DIVING_CATCH;
    }
    let p1 = {
        let (mut y, mut t) = (0.0, 0.0);
        walk_eps(&g1, &kick, |g, p| { t += p; if catch(g) { y += p; } }, 1e-4);
        y / t
    };
    assert!(p1 > p0 + 0.02, "{p0} -> {p1}");
}
