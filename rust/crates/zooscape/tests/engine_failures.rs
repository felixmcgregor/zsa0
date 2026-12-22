//! Exceptions the real engine throws while playing (settings or maps no competition uses), and
//! the settings binding corpus, checked without dotnet against what the oracle did (recorded
//! from `oracle game` runs of the `tests/scenarios/engine-fix` files; `zs-verify scenarios`
//! re-checks them in lockstep).

use serde_json::Value;
use std::path::{Path, PathBuf};
use zooscape::engine::game::{EngineFailure, Game};
use zooscape::engine::settings::{PowerUpType, Settings, SettingsLayer};

fn scenarios() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/scenarios")
}

/// The oracle's command-line layer for `game --seed SEED`.
fn command_line(seed: i32) -> SettingsLayer {
    let mut layer = SettingsLayer::new();
    layer.set("Seed", &seed.to_string());
    layer.set("TickDuration", "1");
    layer
}

fn bind(overlay_bytes: &[u8], seed: i32) -> Settings {
    let layer = SettingsLayer::from_json_bytes(overlay_bytes).expect("overlay parses");
    Settings::competition()
        .with_layers(&[layer, command_line(seed)])
        .expect("overlay binds")
}

/// Plays `ticks` (commands per tick) and returns the game when it ends or the ticks run out.
fn play(settings: &Settings, seed: i32, ticks: &[Vec<(usize, u8)>], extra_ticks: usize) -> Game {
    let mut game = Game::try_new(settings, seed).expect("the engine starts");
    let empty = Vec::new();
    for t in 0..ticks.len() + extra_ticks {
        for &(animal, action) in ticks.get(t).unwrap_or(&empty) {
            game.enqueue(animal, action);
        }
        if game.tick() {
            break;
        }
    }
    game
}

fn script(name: &str) -> (Settings, i32, Vec<Vec<(usize, u8)>>) {
    let path = scenarios().join("engine-fix").join(name);
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let seed = value["seed"].as_i64().unwrap() as i32;
    // zs-verify writes the script's settings to a file as serde_json prints them.
    let settings = bind(value["settings"].to_string().as_bytes(), seed);
    let ticks = value["ticks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tick| {
            tick.as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    (
                        c[0].as_u64().unwrap() as usize,
                        c[1].as_u64().unwrap() as u8,
                    )
                })
                .collect()
        })
        .collect();
    (settings, seed, ticks)
}

const KEY_NOT_FOUND: &str = "System.Collections.Generic.KeyNotFoundException";

#[test]
fn scavenger_lookups_happen_per_cell_in_scan_order() {
    // (script, oracle's exception) — all thrown in tick 2, when the scavenger is used.
    let cases = [
        (
            "sc_fail_scavenger_power_pellet_first.json",
            EngineFailure::MissingPowerUpType(PowerUpType::PowerPellet),
            "The given key 'PowerPellet' was not present in the dictionary.",
        ),
        (
            "sc_fail_scavenger_power_pellet_bmj.json",
            EngineFailure::MissingPowerUpType(PowerUpType::BigMooseJuice),
            "The given key 'BigMooseJuice' was not present in the dictionary.",
        ),
        (
            "sc_fail_scavenger_pellet_first.json",
            EngineFailure::MissingPowerUpType(PowerUpType::BigMooseJuice),
            "The given key 'BigMooseJuice' was not present in the dictionary.",
        ),
    ];
    for (name, failure, message) in cases {
        let (settings, seed, ticks) = script(name);
        let game = play(&settings, seed, &ticks, 0);
        assert_eq!(game.failure, Some(failure), "{name}");
        assert_eq!(game.tick, 2, "{name}");
        assert!(game.game_over, "{name}");
        assert_eq!(failure.to_string(), format!("{KEY_NOT_FOUND}: {message}"));
    }
    let (settings, seed, ticks) = script("sc_scavenger_blocked_control.json");
    let game = play(&settings, seed, &ticks, 0);
    assert_eq!(game.failure, None);
    assert_eq!(game.tick, 4);
}

#[test]
fn using_a_power_up_missing_from_the_types_throws() {
    let (settings, seed, ticks) = script("sc_fail_unknown_active_power_up.json");
    assert!(!settings
        .power_ups
        .types
        .iter()
        .any(|(t, _)| *t == PowerUpType::Scavenger));
    let game = play(&settings, seed, &ticks, 0);
    assert_eq!(game.failure, Some(EngineFailure::UnknownActivePowerUp));
    assert_eq!(game.tick, 2);
    assert_eq!(
        game.failure.unwrap().to_string(),
        "System.ArgumentException: Unknown power up type: type"
    );
}

#[test]
fn spawning_failures_happen_in_the_tick_the_oracle_throws() {
    // (overlay, exception, tick of the throw) from `oracle game --seed 5 --search-cap 240` with
    // empty commands (240 = DEFAULT_SEARCH_CAP; without a cap the real engine's 10 ms search
    // limit can make the first search fail and move the throw to a later spawn).
    let cases = [
        (
            "engine-fix/ov_fail_no_spawn_cells_powerup.json",
            EngineFailure::NoSpawnCells,
            1,
        ),
        (
            "engine-fix/ov_fail_no_spawn_cells_obstacle.json",
            EngineFailure::NoSpawnCells,
            1,
        ),
        (
            "review-spawning/ov_rej_weights_none.json",
            EngineFailure::NoPositiveWeights,
            2,
        ),
        (
            "review-spawning/ov_rej_weights_overflow.json",
            EngineFailure::WeightSumOverflow,
            2,
        ),
    ];
    for (name, failure, tick) in cases {
        let bytes = std::fs::read(scenarios().join(name)).unwrap();
        let settings = bind(&bytes, 5);
        let game = play(&settings, 5, &[], 40);
        assert_eq!((game.failure, game.tick), (Some(failure), tick), "{name}");
    }
    assert_eq!(
        EngineFailure::NoSpawnCells.to_string(),
        "System.ArgumentOutOfRangeException: Index was out of range. Must be non-negative and less than the size of the collection. (Parameter 'index')"
    );
    assert_eq!(
        EngineFailure::WeightSumOverflow.to_string(),
        "System.OverflowException: Arithmetic operation resulted in an overflow."
    );
    let bytes = std::fs::read(scenarios().join("engine-fix/ov_no_spawn_cells_ends.json")).unwrap();
    let game = play(&bind(&bytes, 5), 5, &[], 40);
    assert_eq!((game.failure, game.tick, game.game_over), (None, 1, true));
    // An empty spawn-cell list draws once before throwing.
    let bytes =
        std::fs::read(scenarios().join("engine-fix/ov_fail_no_spawn_cells_powerup.json")).unwrap();
    let settings = bind(&bytes, 5);
    let fresh = Game::try_new(&settings, 5).unwrap();
    let played = play(&settings, 5, &[], 1);
    assert_eq!(played.rng.calls(), fresh.rng.calls() + 1);
}

#[test]
fn missing_big_moose_juice_fails_at_the_first_pellet() {
    let bytes = std::fs::read(scenarios().join("engine-fix/ov_fail_missing_bmj.json")).unwrap();
    let settings = bind(&bytes, 5);
    assert!(!settings
        .power_ups
        .types
        .iter()
        .any(|(t, _)| *t == PowerUpType::BigMooseJuice));
    // Without commands nothing is eaten (the oracle played 40 such ticks).
    let game = play(&settings, 5, &[], 40);
    assert_eq!((game.failure, game.tick), (None, 40));
}

#[test]
fn world_files_are_read_like_file_read_all_text() {
    let plain = scenarios().join("review-spawning/map_file_plain.txt");
    let mut settings = Settings::competition();
    settings.world_map = format!("file:{}", plain.display());
    let reference = Game::try_new(&settings, 70_000).unwrap().dump();
    for name in [
        "review-spawning/map_file_bom.txt",
        "engine-fix/map_utf16le_bom.txt",
        "engine-fix/map_utf8_bom_lf.txt",
    ] {
        settings.world_map = format!("file:{}", scenarios().join(name).display());
        let game = Game::try_new(&settings, 70_000).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(game.dump()["cells"], reference["cells"], "{name}");
    }
    settings.world_map = format!(
        "file:{}",
        scenarios()
            .join("engine-fix/map_starter_world1.txt")
            .display()
    );
    assert!(Game::try_new(&settings, 1).is_ok());
}

// ---- the settings binding corpus ------------------------------------------------------------

fn strict_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(l), Value::Number(r)) => match (l.is_f64(), r.is_f64()) {
            (true, true) => l.as_f64().map(f64::to_bits) == r.as_f64().map(f64::to_bits),
            (false, false) => l == r,
            _ => false,
        },
        (Value::Array(l), Value::Array(r)) => {
            l.len() == r.len() && l.iter().zip(r).all(|(a, b)| strict_eq(a, b))
        }
        (Value::Object(l), Value::Object(r)) => {
            l.len() == r.len()
                && l.iter()
                    .all(|(k, a)| r.get(k).is_some_and(|b| strict_eq(a, b)))
        }
        _ => left == right,
    }
}

fn base64(text: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let (mut buffer, mut bits) = (0u32, 0);
    for c in text.bytes().take_while(|&c| c != b'=') {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("bad base64"),
        } as u32;
        buffer = (buffer << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    out
}

/// Same rule as zs-verify's `binding_refusals_agree`: JSON syntax errors by kind only.
fn refusals_agree(oracle: &str, rust: &str) -> bool {
    const JSON: &str = "--settings file is not valid JSON configuration: ";
    match (oracle.strip_prefix(JSON), rust.strip_prefix(JSON)) {
        (Some(o), Some(r)) => {
            let exact = |m: &str| m.starts_with("A duplicate key") || m.starts_with("Top-level");
            !(exact(o) || exact(r)) || o == r
        }
        _ => oracle == rust,
    }
}

#[test]
fn settings_binding_matches_the_recorded_oracle_results() {
    let path = scenarios().join("engine-fix/settings_binding.json");
    let corpus: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut command_line = SettingsLayer::new();
    for (key, value) in corpus["command_line"].as_object().unwrap() {
        command_line.set(key, value.as_str().unwrap());
    }
    let normalized = |oracle: &Value| -> Value {
        let settings: Settings = serde_json::from_value(oracle.clone()).unwrap();
        serde_json::to_value(settings).unwrap()
    };
    let base = &corpus["base_settings"];
    let empty = Settings::competition()
        .with_layers(&[
            SettingsLayer::from_json_text("{}").unwrap(),
            command_line.clone(),
        ])
        .unwrap();
    assert!(strict_eq(
        &serde_json::to_value(&empty).unwrap(),
        &normalized(base)
    ));

    let cases = corpus["settings_cases"].as_array().unwrap();
    let mut failures = Vec::new();
    let mut counts = [0usize; 3];
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let bytes = match (case["text"].as_str(), case["base64"].as_str()) {
            (Some(text), _) => text.as_bytes().to_vec(),
            (None, Some(data)) => base64(data),
            _ => panic!("{name}: no overlay"),
        };
        let rust = SettingsLayer::from_json_bytes(&bytes)
            .and_then(|layer| Settings::competition().with_layers(&[layer, command_line.clone()]));
        let oracle = &case["oracle"];
        let verdict: Result<(), String> = if let Some(changes) = oracle["settings"].as_object() {
            counts[0] += 1;
            let mut expected = base.clone();
            for (key, value) in changes {
                expected[key] = value.clone();
            }
            match &rust {
                Ok(settings) => {
                    let actual = serde_json::to_value(settings).unwrap();
                    if !strict_eq(&actual, &normalized(&expected)) {
                        Err(format!("bound differently: {actual}"))
                    } else {
                        Game::try_new(settings, 1)
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    }
                }
                Err(e) => Err(format!("refused: {}", e.0)),
            }
        } else if let Some(refusal) = oracle["refused"].as_str() {
            counts[1] += 1;
            match &rust {
                Err(e) if refusals_agree(refusal, &e.0) => Ok(()),
                Ok(settings)
                    if refusal.starts_with("the engine cannot be constructed")
                        && Game::try_new(settings, 1).is_err() =>
                {
                    Ok(())
                }
                other => Err(format!("oracle refuses ({refusal}), rust: {other:?}")),
            }
        } else {
            counts[2] += 1;
            let exception = oracle["exception"].as_str().unwrap();
            match &rust {
                Err(e) if e.0.strip_prefix("unexpected failure: ") == Some(exception) => Ok(()),
                other => Err(format!("oracle throws ({exception}), rust: {other:?}")),
            }
        };
        if let Err(e) = verdict {
            failures.push(format!("{name}: {e}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
}
