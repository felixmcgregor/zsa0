//! `zs-verify settings`: the settings binding corpora (files with `"settings_cases"` under
//! `tests/scenarios`, recorded by `engine-fix/gen_settings_corpus.py`). Every case's overlay is
//! given to the live oracle (`game --seed 1 --settings FILE`, stdin closed), whose result must
//! be the recorded one, and to the Rust binding (`Settings::with_layers`), whose result must be
//! the oracle's. `cargo test --test settings_binding` checks the Rust side offline.

use crate::lockstep::{binding_refusals_agree, is_engine_refusal};
use crate::oracle::{Oracle, OracleEnd};
use crate::util::{base64_decode, json_diff, repo_root, strict_eq};
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use zooscape::engine::game::Game;
use zooscape::engine::settings::{Settings, SettingsLayer};

pub struct BindingReport {
    pub label: String,
    pub cases: usize,
    pub settings: usize,
    pub refused: usize,
    pub exceptions: usize,
    pub mismatches: Vec<String>,
    pub errors: Vec<String>,
    pub seconds: f64,
}

impl BindingReport {
    pub fn ok(&self) -> bool {
        self.mismatches.is_empty() && self.errors.is_empty() && self.cases > 0
    }

    pub fn line(&self) -> String {
        let mut line = format!(
            "{:<5} {:<28} cases {:>4} (bound {}, refused {}, exceptions {})  mismatches {}  errors {}  {:.1}s",
            if self.ok() { "PASS" } else { "FAIL" },
            self.label,
            self.cases,
            self.settings,
            self.refused,
            self.exceptions,
            self.mismatches.len(),
            self.errors.len(),
            self.seconds
        );
        for problem in self.mismatches.iter().chain(&self.errors).take(10) {
            line.push_str(&format!("\n      {problem}"));
        }
        line
    }
}

/// What one side made of an overlay.
#[derive(Debug)]
enum Result_ {
    Settings(Value),
    Refused(String),
    Exception(String),
}

fn recorded(case: &Value, base: &Value) -> Result<Result_, String> {
    let oracle = &case["oracle"];
    if let Some(changes) = oracle.get("settings").and_then(Value::as_object) {
        let mut settings = base.clone();
        for (key, value) in changes {
            settings[key] = value.clone();
        }
        return Ok(Result_::Settings(settings));
    }
    if let Some(message) = oracle.get("refused").and_then(Value::as_str) {
        return Ok(Result_::Refused(message.to_string()));
    }
    if let Some(message) = oracle.get("exception").and_then(Value::as_str) {
        return Ok(Result_::Exception(message.to_string()));
    }
    Err(format!("case {}: no recorded oracle result", case["name"]))
}

fn case_bytes(case: &Value) -> Result<Vec<u8>, String> {
    if let Some(text) = case.get("text").and_then(Value::as_str) {
        return Ok(text.as_bytes().to_vec());
    }
    if let Some(data) = case.get("base64").and_then(Value::as_str) {
        return base64_decode(data).ok_or_else(|| format!("case {}: bad base64", case["name"]));
    }
    Err(format!("case {}: no text or base64", case["name"]))
}

fn run_oracle(oracle_path: &Path, file: &Path) -> Result<Result_, String> {
    let args = vec![
        "game".to_string(),
        "--seed".into(),
        "1".into(),
        "--settings".into(),
        file.display().to_string(),
    ];
    let mut oracle = Oracle::spawn(&oracle_path.to_path_buf(), &args).map_err(|e| e.to_string())?;
    let first = oracle.read_line().map_err(|e| e.to_string())?;
    let (code, stderr) = oracle.finish().map_err(|e| e.to_string())?;
    match first {
        Some(line) => {
            let init: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if code != Some(0) {
                return Err(format!("oracle exit {code:?} after its init line"));
            }
            Ok(Result_::Settings(init["settings"].clone()))
        }
        None => match OracleEnd::classify(code, &stderr) {
            OracleEnd::Refused(message) => Ok(Result_::Refused(message)),
            OracleEnd::Exception(message) => Ok(Result_::Exception(message)),
            OracleEnd::Other(code, text) => Err(format!("oracle exit {code:?}: {text}")),
        },
    }
}

/// The Rust binding of `bytes` (the overlay file) and the command-line layer.
fn rust_result(bytes: &[u8], command_line: &SettingsLayer) -> (Result<Settings, String>, Result_) {
    let bound = SettingsLayer::from_json_bytes(bytes)
        .and_then(|layer| Settings::competition().with_layers(&[layer, command_line.clone()]));
    match bound {
        Ok(settings) => {
            let value = serde_json::to_value(&settings).unwrap_or(Value::Null);
            (Ok(settings), Result_::Settings(value))
        }
        Err(e) => {
            let result = match e.0.strip_prefix("unexpected failure: ") {
                Some(rest) => Result_::Exception(rest.to_string()),
                None => Result_::Refused(e.0.clone()),
            };
            (Err(e.0), result)
        }
    }
}

/// Oracle settings in the Rust representation (doubles as doubles), for comparing with a
/// Rust binding.
fn normalized(oracle_settings: &Value) -> Result<Value, String> {
    let settings: Settings =
        serde_json::from_value(oracle_settings.clone()).map_err(|e| e.to_string())?;
    serde_json::to_value(&settings).map_err(|e| e.to_string())
}

fn describe(result: &Result_) -> String {
    match result {
        Result_::Settings(_) => "binds".to_string(),
        Result_::Refused(m) => format!("refuses: {m}"),
        Result_::Exception(m) => format!("throws: {m}"),
    }
}

/// Whether the Rust result agrees with the oracle's (see `lockstep::agree_on_refusal`).
pub fn agrees_with_oracle(
    oracle: &Value,
    oracle_refusal: Option<&str>,
    oracle_exception: Option<&str>,
    rust: &Result<Settings, String>,
) -> Result<(), String> {
    match (rust, oracle_refusal, oracle_exception) {
        (Ok(settings), None, None) => {
            let expected = normalized(oracle)?;
            let actual = serde_json::to_value(settings).map_err(|e| e.to_string())?;
            if !strict_eq(&expected, &actual) {
                let diff = json_diff(&expected, &actual, 6)
                    .into_iter()
                    .map(|(path, o, r)| format!("{path}: oracle {o}, rust {r}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(format!("bound settings differ: {diff}"));
            }
            Game::try_new(settings, 1)
                .map(|_| ())
                .map_err(|e| format!("the oracle starts the game, Game::try_new refuses: {e}"))
        }
        (Ok(settings), Some(refusal), None) if is_engine_refusal(refusal) => {
            match Game::try_new(settings, 1) {
                Err(_) => Ok(()),
                Ok(_) => Err(format!(
                    "the oracle refuses ({refusal}), the Rust engine starts"
                )),
            }
        }
        (Err(message), Some(refusal), None) if binding_refusals_agree(refusal, message) => Ok(()),
        (Err(message), None, Some(exception))
            if message.strip_prefix("unexpected failure: ") == Some(exception) =>
        {
            Ok(())
        }
        (rust, refusal, exception) => Err(format!(
            "oracle {}, rust {}",
            match (refusal, exception) {
                (Some(m), _) => format!("refuses: {m}"),
                (_, Some(m)) => format!("throws: {m}"),
                _ => "binds".to_string(),
            },
            match rust {
                Ok(_) => "binds".to_string(),
                Err(m) => format!("refuses: {m}"),
            }
        )),
    }
}

pub fn check(oracle_path: &Path, corpus_path: &Path, jobs: usize) -> BindingReport {
    let started = Instant::now();
    let label = format!(
        "binding/{}",
        corpus_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default()
    );
    let mut report = BindingReport {
        label,
        cases: 0,
        settings: 0,
        refused: 0,
        exceptions: 0,
        mismatches: Vec::new(),
        errors: Vec::new(),
        seconds: 0.0,
    };
    let corpus: Value = match std::fs::read_to_string(corpus_path)
        .map_err(|e| e.to_string())
        .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
    {
        Ok(corpus) => corpus,
        Err(e) => {
            report
                .errors
                .push(format!("{}: {e}", corpus_path.display()));
            return report;
        }
    };
    let mut command_line = SettingsLayer::new();
    for (key, value) in corpus["command_line"].as_object().into_iter().flatten() {
        command_line.set(key, value.as_str().unwrap_or_default());
    }
    let base = corpus["base_settings"].clone();
    let cases: Vec<Value> = corpus["settings_cases"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    report.cases = cases.len();
    let directory = repo_root().join("runs/verify/tmp");
    if let Err(e) = std::fs::create_dir_all(&directory) {
        report.errors.push(format!("{}: {e}", directory.display()));
        return report;
    }

    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..jobs.max(1) {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(case) = cases.get(k) else { break };
                let name = case["name"].as_str().unwrap_or("?").to_string();
                let outcome = (|| -> Result<(Result_, Result<(), String>), String> {
                    let bytes = case_bytes(case)?;
                    let expected = recorded(case, &base)?;
                    let file = directory.join(format!("binding-{}-{k}.json", std::process::id()));
                    std::fs::write(&file, &bytes).map_err(|e| e.to_string())?;
                    let live = run_oracle(oracle_path, &file);
                    let _ = std::fs::remove_file(&file);
                    let live = live?;
                    // 1. The oracle still gives the recorded result.
                    let same = match (&expected, &live) {
                        (Result_::Settings(e), Result_::Settings(l)) => strict_eq(e, l),
                        (Result_::Refused(e), Result_::Refused(l)) => e == l,
                        (Result_::Exception(e), Result_::Exception(l)) => e == l,
                        _ => false,
                    };
                    if !same {
                        return Ok((
                            live,
                            Err(format!(
                                "the oracle no longer gives the recorded result ({})",
                                describe(&expected)
                            )),
                        ));
                    }
                    // 2. The Rust binding gives the oracle's result.
                    let (rust, rust_view) = rust_result(&bytes, &command_line);
                    let agreement = match &live {
                        Result_::Settings(settings) => {
                            agrees_with_oracle(settings, None, None, &rust)
                        }
                        Result_::Refused(m) => {
                            agrees_with_oracle(&Value::Null, Some(m), None, &rust)
                        }
                        Result_::Exception(m) => {
                            agrees_with_oracle(&Value::Null, None, Some(m), &rust)
                        }
                    }
                    .map_err(|e| format!("{e} [rust {}]", describe(&rust_view)));
                    Ok((live, agreement))
                })();
                results.lock().unwrap().push((k, name, outcome));
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(k, _, _)| *k);
    for (_, name, outcome) in results {
        match outcome {
            Err(e) => report.errors.push(format!("{name}: {e}")),
            Ok((live, agreement)) => {
                match live {
                    Result_::Settings(_) => report.settings += 1,
                    Result_::Refused(_) => report.refused += 1,
                    Result_::Exception(_) => report.exceptions += 1,
                }
                if let Err(e) = agreement {
                    report.mismatches.push(format!("{name}: {e}"));
                }
            }
        }
    }
    report.seconds = started.elapsed().as_secs_f64();
    report
}
