//! Loading and validating races (positional templates) and team rosters.
//!
//! Each edition has its own folder (`data/bb2016`, `data/mini`, later `data/bb2025`) with:
//! * `rules.toml`      – league rules (budget, squad size, reroll cap)
//! * `races/*.toml`    – one file per race
//! * `teams/*.toml`    – team rosters built from a race's positionals

use crate::game::skill;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Rules {
    pub starting_budget: u32,
    pub min_players: u32,
    pub max_players: u32,
    pub max_rerolls: u32,
}

impl Default for Rules {
    fn default() -> Self {
        Rules { starting_budget: 1_000_000, min_players: 11, max_players: 16, max_rerolls: 8 }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Positional {
    pub name: String,
    pub cost: u32,
    pub max: u32,
    pub ma: i32,
    pub st: i32,
    pub ag: i32,
    #[serde(default)]
    pub pa: i32,
    pub av: i32,
    #[serde(default)]
    pub skills: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Race {
    pub name: String,
    pub reroll_cost: u32,
    pub positions: Vec<Positional>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TeamEntry {
    pub position: String,
    #[serde(default = "one")]
    pub count: u32,
    #[serde(default)]
    pub names: Vec<String>,
    /// Skills these players have on top of the position's, at no cost (BB2025 Team Captain: Pro).
    #[serde(default)]
    pub extra_skills: Vec<String>,
}
fn one() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct TeamFile {
    pub name: String,
    pub race: String,
    pub rerolls: u32,
    pub players: Vec<TeamEntry>,
}

/// A fully resolved player ready to be placed in a game.
#[derive(Debug, Clone)]
pub struct PlayerDef {
    pub name: String,
    pub position: String,
    pub ma: i32,
    pub st: i32,
    pub ag: i32,
    pub pa: i32,
    pub av: i32,
    pub skills: crate::game::skill::Skills,
    #[allow(dead_code)]
    pub skill_names: Vec<String>,
    /// BB2025 Team Captain (given Pro by the team file's `extra_skills`).
    pub captain: bool,
}

/// A fully resolved team ready to play.
#[derive(Debug, Clone)]
pub struct TeamDef {
    pub name: String,
    pub race: String,
    pub rerolls: i32,
    pub players: Vec<PlayerDef>,
    pub value: u32,
}

pub struct Report {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

pub fn load_rules_file(p: &Path) -> Rules {
    let p = p.to_path_buf();
    match std::fs::read_to_string(&p) {
        Ok(s) => toml::from_str(&s).unwrap_or_else(|e| {
            eprintln!("warning: could not parse {}: {e}; using defaults", p.display());
            Rules::default()
        }),
        Err(_) => Rules::default(),
    }
}

/// Load every `*.toml` in `<data_dir>/races`, keyed by lower-case race name.
pub fn load_races(data_dir: &Path) -> Result<BTreeMap<String, Race>, String> {
    let dir = data_dir.join("races");
    let mut out = BTreeMap::new();
    let rd = std::fs::read_dir(&dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut paths: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.extension().and_then(|s| s.to_str()) != Some("toml") {
            continue;
        }
        let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let race: Race = toml::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))?;
        out.insert(race.name.to_lowercase(), race);
    }
    Ok(out)
}

/// Sanity checks on a race definition (useful when someone proposes a new race).
pub fn check_race(race: &Race) -> Report {
    let mut errors = vec![];
    let mut warnings = vec![];
    if race.positions.is_empty() {
        errors.push(format!("race {} has no positions", race.name));
    }
    for p in &race.positions {
        let n = &p.name;
        if !(1..=9).contains(&p.ma) {
            errors.push(format!("{n}: MA {} outside 1..9", p.ma));
        }
        if !(1..=7).contains(&p.st) {
            errors.push(format!("{n}: ST {} outside 1..7", p.st));
        }
        if !(1..=6).contains(&p.ag) {
            errors.push(format!("{n}: AG {}+ outside 1..6", p.ag));
        }
        if p.pa != 0 && !(1..=6).contains(&p.pa) {
            errors.push(format!("{n}: PA {}+ outside 1..6 (use 0 for none)", p.pa));
        }
        if !(3..=11).contains(&p.av) {
            errors.push(format!("{n}: AV {}+ outside 3..11", p.av));
        }
        for s in &p.skills {
            match skill::parse(s) {
                None => warnings.push(format!("{n}: skill '{s}' is unknown (ignored)")),
                Some(b) if b & skill::SIMULATED == 0 => warnings.push(format!("{n}: skill '{s}' is not simulated yet (ignored in games)")),
                _ => {}
            }
        }
        // Very rough price check: how far is the cost from a simple stat-based estimate?
        let est = estimate_value(p);
        let ratio = p.cost as f64 / est;
        if !(0.65..=1.6).contains(&ratio) {
            warnings.push(format!(
                "{n}: costs {}k but a rough stat-based estimate is {:.0}k (ratio {:.2})",
                p.cost / 1000,
                est / 1000.0,
                ratio
            ));
        }
    }
    Report { errors, warnings }
}

/// Crude stat-based value estimate in gold pieces, calibrated so a 6/3/3+/4+/9+
/// lineman with no skills is worth about 50k.
pub fn estimate_value(p: &Positional) -> f64 {
    let mut v = 50_000.0;
    v += (p.ma - 6) as f64 * 10_000.0;
    v += if p.st > 3 { (p.st - 3) as f64 * 55_000.0 } else { (p.st - 3) as f64 * 20_000.0 };
    v += (3 - p.ag) as f64 * 15_000.0;
    let pa = if p.pa == 0 { 7 } else { p.pa };
    v += (4 - pa) as f64 * 5_000.0;
    v += (p.av - 9) as f64 * 10_000.0;
    for s in &p.skills {
        v += match s.to_lowercase().replace(' ', "").as_str() {
            "block" | "dodge" | "guard" | "mightyblow" | "dauntless" => 15_000.0,
            "frenzy" => 10_000.0,
            "surehands" | "catch" | "pass" | "tackle" | "surefeet" | "sprint" | "standfirm" => 10_000.0,
            "thickskull" => 5_000.0,
            "bonehead" | "loner" | "reallystupid" => -15_000.0,
            "stunty" => -5_000.0,
            _ => 5_000.0,
        };
    }
    v.max(20_000.0)
}

/// Load a team file, resolve it against its race, and validate it against the rules.
pub fn load_team(path: &Path, races: &BTreeMap<String, Race>, rules: &Rules) -> (Option<TeamDef>, Report) {
    let mut errors = vec![];
    let mut warnings = vec![];
    let s = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            errors.push(format!("cannot read {}: {e}", path.display()));
            return (None, Report { errors, warnings });
        }
    };
    let tf: TeamFile = match toml::from_str(&s) {
        Ok(t) => t,
        Err(e) => {
            errors.push(format!("{}: {e}", path.display()));
            return (None, Report { errors, warnings });
        }
    };
    let race = match races.get(&tf.race.to_lowercase()) {
        Some(r) => r,
        None => {
            errors.push(format!(
                "unknown race '{}'. Known races: {}",
                tf.race,
                races.values().map(|r| r.name.as_str()).collect::<Vec<_>>().join(", ")
            ));
            return (None, Report { errors, warnings });
        }
    };
    let rr = check_race(race);
    errors.extend(rr.errors);

    let mut players = vec![];
    let mut cost = tf.rerolls * race.reroll_cost;
    let mut per_pos: BTreeMap<String, u32> = BTreeMap::new();
    for entry in &tf.players {
        let pos = match race.positions.iter().find(|p| p.name.eq_ignore_ascii_case(&entry.position)) {
            Some(p) => p,
            None => {
                errors.push(format!(
                    "race {} has no position '{}'. Options: {}",
                    race.name,
                    entry.position,
                    race.positions.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ")
                ));
                continue;
            }
        };
        *per_pos.entry(pos.name.clone()).or_default() += entry.count;
        cost += pos.cost * entry.count;
        if entry.names.len() > entry.count as usize {
            warnings.push(format!("{}: {} names given for {} players", pos.name, entry.names.len(), entry.count));
        }
        let mut sk = 0;
        let all: Vec<String> = pos.skills.iter().chain(entry.extra_skills.iter()).cloned().collect();
        for s in &all {
            match skill::parse(s) {
                Some(b) => {
                    sk |= b;
                    if b & skill::SIMULATED == 0 {
                        let w = format!("{}: skill '{s}' is not simulated yet (ignored in games)", pos.name);
                        if !warnings.contains(&w) {
                            warnings.push(w);
                        }
                    }
                }
                None => {
                    let w = format!("{}: skill '{s}' is unknown (ignored)", pos.name);
                    if !warnings.contains(&w) {
                        warnings.push(w);
                    }
                }
            }
        }
        for i in 0..entry.count as usize {
            let name = entry.names.get(i).cloned().unwrap_or_else(|| format!("{} #{}", pos.name, i + 1));
            players.push(PlayerDef {
                name,
                position: pos.name.clone(),
                ma: pos.ma,
                st: pos.st,
                ag: pos.ag,
                pa: pos.pa,
                av: pos.av,
                skills: sk,
                skill_names: all.clone(),
                captain: entry.extra_skills.iter().any(|x| skill::parse(x) == Some(skill::PRO)),
            });
        }
    }
    for (name, n) in &per_pos {
        let max = race.positions.iter().find(|p| &p.name == name).map(|p| p.max).unwrap_or(0);
        if *n > max {
            errors.push(format!("{n} x {name} exceeds the limit of {max}"));
        }
    }
    let n = players.len() as u32;
    if n < rules.min_players || n > rules.max_players {
        errors.push(format!("team has {n} players; must have {}..={}", rules.min_players, rules.max_players));
    }
    if tf.rerolls > rules.max_rerolls {
        errors.push(format!("{} rerolls exceeds the limit of {}", tf.rerolls, rules.max_rerolls));
    }
    if cost > rules.starting_budget {
        errors.push(format!("team costs {}k, over the {}k budget", cost / 1000, rules.starting_budget / 1000));
    }
    let def = TeamDef { name: tf.name, race: race.name.clone(), rerolls: tf.rerolls as i32, players, value: cost };
    (Some(def), Report { errors, warnings })
}
