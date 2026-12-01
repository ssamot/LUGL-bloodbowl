//! tqdm-style progress output. In a terminal: live bars with counts, rates and ETA. Otherwise
//! (e.g. piped to a file): plain periodic / final lines with the same rates.

use indicatif::{ProgressBar, ProgressState, ProgressStyle};

/// Whole-number rate with thousands separators, e.g. "64,192/s".
fn rate_key(state: &ProgressState, w: &mut dyn std::fmt::Write) {
    let r = state.per_sec();
    let s = if r >= 100.0 { group(r.round() as u64) } else { format!("{r:.1}") };
    let _ = write!(w, "{s}/s");
}

fn group(n: u64) -> String {
    let d = n.to_string();
    let mut out = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}
use std::io::IsTerminal;
use std::time::Instant;

pub fn is_tty() -> bool {
    std::io::stderr().is_terminal()
}

const TICKS: [&str; 9] = ["⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷", "✓"];

/// A bar over a known number of items.
pub fn bar(len: u64, prefix: &str, unit: &str) -> ProgressBar {
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::with_template(&format!(
            "{{spinner:.magenta.bold}} {{prefix:>14.cyan.bold}} ▐{{elapsed_precise:.dim}}▌ {{bar:32.green/black}} {{human_pos:.bold.white}}/{{human_len:.dim}} {unit} ⚡{{rate:.yellow.bold}} ⏳{{eta:.cyan}} │ {{msg:.bright.white}}"
        ))
        .unwrap()
        .with_key("rate", rate_key)
        .tick_strings(&TICKS)
        .progress_chars("█▓▒░·"),
    );
    pb.set_prefix(prefix.to_string());
    if is_tty() {
        pb.enable_steady_tick(std::time::Duration::from_millis(90));
    }
    pb
}

/// A counter for an open-ended amount of work (e.g. positions solved).
pub fn counter(prefix: &str, unit: &str) -> ProgressBar {
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template(&format!(
            "{{spinner:.magenta.bold}} {{prefix:>12.cyan.bold}} ▐{{elapsed_precise:.dim}}▌ {{human_pos:.bold.white}} {unit} ⚡{{rate:.yellow.bold}} │ {{msg:.bright.white}}"
        ))
        .unwrap()
        .with_key("rate", rate_key)
        .tick_strings(&TICKS),
    );
    pb.set_prefix(prefix.to_string());
    pb.enable_steady_tick(std::time::Duration::from_millis(90));
    pb
}

/// ANSI colour for log lines (plain text when not on a terminal), e.g. paint("1;35", "SWAP").
pub fn paint(code: &str, text: &str) -> String {
    if is_tty() { format!("\x1b[{code}m{text}\x1b[0m") } else { text.to_string() }
}

/// Finish a bar, leaving it on screen (terminal) or printing a summary line (otherwise).
pub fn finish(pb: &ProgressBar, what: &str, unit: &str) {
    // a run stopped early (--max-minutes) keeps its real count; finish() would fill the bar
    let n = pb.position();
    if pb.length().is_some_and(|l| n < l) {
        pb.abandon();
    } else {
        pb.finish();
    }
    let secs = pb.elapsed().as_secs_f64().max(1e-9);
    if !is_tty() {
        eprintln!("{what}: {n} {unit} in {:.1}s ({:.1} {unit}/s)", secs, n as f64 / secs);
    }
}

/// Throughput helper for plain progress lines.
pub struct Rate {
    start: Instant,
}
impl Rate {
    pub fn new() -> Self {
        Rate { start: Instant::now() }
    }
    pub fn line(&self, n: usize, unit: &str) -> String {
        let s = self.start.elapsed().as_secs_f64().max(1e-9);
        format!("{} {unit} in {:.1}s ({:.0} {unit}/s)", n, s, n as f64 / s)
    }
}
