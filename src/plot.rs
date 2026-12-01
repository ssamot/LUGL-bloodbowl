//! Charts: the data is saved as JSON and drawn into a PDF by `scripts/plot.py` (matplotlib).
//! The JSON stays next to the PDF, so a chart can be redrawn with `python scripts/plot.py X.json`.

use serde_json::json;

pub struct Series {
    pub name: String,
    pub pts: Vec<(f64, f64)>,
    /// Optional error bars (one per point).
    pub err: Option<Vec<f64>>,
    pub line: bool,
}

impl Series {
    pub fn line(name: impl Into<String>, pts: Vec<(f64, f64)>) -> Self {
        Series { name: name.into(), pts, err: None, line: true }
    }
}

pub struct Chart<'a> {
    pub title: &'a str,
    pub xlabel: &'a str,
    pub ylabel: &'a str,
    pub series: Vec<Series>,
    pub refs: Vec<(String, f64)>,
    pub logx: bool,
    pub logy: bool,
}

/// Python used for charts: $BB_PYTHON, else the project's .venv, else python3.
pub fn python() -> String {
    if let Ok(p) = std::env::var("BB_PYTHON") {
        return p;
    }
    if std::path::Path::new(".venv/bin/python").exists() {
        return ".venv/bin/python".into();
    }
    "python3".into()
}

/// Write `pdf_path` (and its .json); returns an error message if the chart could not be drawn
/// (the .json is written regardless).
pub fn draw(pdf_path: &str, c: &Chart) -> Result<(), String> {
    let series: Vec<_> = c
        .series
        .iter()
        .map(|s| {
            let mut v = json!({"name": s.name, "x": s.pts.iter().map(|p| p.0).collect::<Vec<_>>(), "y": s.pts.iter().map(|p| p.1).collect::<Vec<_>>(), "line": s.line});
            if let Some(e) = &s.err {
                v["err"] = json!(e);
            }
            v
        })
        .collect();
    let refs: Vec<_> = c.refs.iter().map(|(n, y)| json!({"name": n, "y": y})).collect();
    let spec = json!({"title": c.title, "xlabel": c.xlabel, "ylabel": c.ylabel, "logx": c.logx, "logy": c.logy, "series": series, "refs": refs});
    let json_path = pdf_path.strip_suffix(".pdf").unwrap_or(pdf_path).to_string() + ".json";
    std::fs::write(&json_path, serde_json::to_string_pretty(&spec).unwrap()).map_err(|e| format!("{json_path}: {e}"))?;
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/plot.py");
    let out = std::process::Command::new(python()).arg(&script).arg(&json_path).arg(pdf_path).output().map_err(|e| format!("cannot run {}: {e}", python()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("plot.py failed for {pdf_path} (needs matplotlib: uv pip install --python .venv/bin/python matplotlib): {}", err.lines().last().unwrap_or("")));
    }
    Ok(())
}

/// Run `scripts/<name>` with `args` (charts drawn by Python from data files Rust saved).
pub fn script(name: &str, args: &[&str]) -> Result<(), String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts").join(name);
    let out = std::process::Command::new(python()).arg(&path).args(args).output().map_err(|e| format!("cannot run {}: {e}", python()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{name} failed (needs matplotlib: uv pip install --python .venv/bin/python matplotlib): {}", err.lines().last().unwrap_or("")));
    }
    Ok(())
}

/// `draw`, printing a warning instead of failing.
pub fn draw_or_warn(pdf_path: &str, c: &Chart) {
    if let Err(e) = draw(pdf_path, c) {
        eprintln!("warning: {e}");
    }
}

/// Line chart from (name, points) series and horizontal reference lines.
#[allow(clippy::too_many_arguments)]
pub fn lines(pdf_path: &str, title: &str, xlabel: &str, ylabel: &str, series: &[(String, Vec<(f64, f64)>)], refs: &[(String, f64)], logx: bool, logy: bool) {
    let c = Chart {
        title,
        xlabel,
        ylabel,
        series: series.iter().map(|(n, p)| Series::line(n.clone(), p.clone())).collect(),
        refs: refs.to_vec(),
        logx,
        logy,
    };
    draw_or_warn(pdf_path, &c);
}
