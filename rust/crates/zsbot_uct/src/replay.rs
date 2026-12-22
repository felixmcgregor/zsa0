//! Rebuilding an engine [`Game`] from a replay line (the `<STATE>` dump of
//! `docs/ORACLE_PROTOCOL.md` that arena replays carry), for the `zs-uct-probe` debugging tool.

use serde_json::Value;
use std::collections::VecDeque;
use zooscape::engine::game::{ActivePowerUp, Command, Game, Respawn, Zookeeper};
use zooscape::engine::settings::{PowerUpType, Settings};

/// Reads a (possibly gzipped) replay into its JSON lines.
pub fn read_replay(path: &str) -> Result<Vec<Value>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let text = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let out = std::process::Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .output()
            .map_err(|e| format!("gzip: {e}"))?;
        String::from_utf8(out.stdout).map_err(|e| e.to_string())?
    } else {
        String::from_utf8(bytes).map_err(|e| e.to_string())?
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| e.to_string()))
        .collect()
}

fn i(v: &Value, k: &str) -> i32 {
    v.get(k).and_then(Value::as_i64).unwrap_or(0) as i32
}

/// The game of `seed` with its dynamic state replaced by `state`. Command stamps are
/// synthetic (queued commands and last commands in animal order, older than any new one).
pub fn game_from_state(settings: &Settings, seed: i32, state: &Value) -> Game {
    let mut g = Game::new(settings, seed);
    g.tick = i(state, "tick");
    let rows = state["cells"].as_array().expect("cells");
    let w = g.width() as usize;
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.as_str().unwrap_or("").bytes().enumerate() {
            let c = ch - b'0';
            let idx = y * w + x;
            if g.cells[idx] != c {
                g.set_cell(idx, c);
            }
        }
    }
    let mut seq = 0u64;
    for (k, a) in state["animals"].as_array().expect("animals").iter().enumerate() {
        let an = &mut g.animals[k];
        an.x = i(a, "x");
        an.y = i(a, "y");
        an.dir = i(a, "dir") as u8;
        an.score = i(a, "score");
        an.captured = i(a, "captured");
        an.distance = i(a, "distance");
        an.viable = a.get("viable").and_then(Value::as_bool).unwrap_or(false);
        an.ticks_on_spawn = i(a, "ticks_on_spawn");
        an.held = a.get("held").and_then(Value::as_u64).and_then(|h| PowerUpType::from_index(h as u8));
        an.active = a.get("active").and_then(|p| {
            if p.is_null() {
                return None;
            }
            let kind = PowerUpType::from_index(i(p, "type") as u8)?;
            Some(ActivePowerUp {
                kind,
                ticks_remaining: i(p, "ticks"),
                value: p.get("value").and_then(Value::as_f64).unwrap_or(0.0),
            })
        });
        an.streak_mult = a.get("streak_mult").and_then(Value::as_f64).unwrap_or(1.0);
        an.streak_missed = i(a, "streak_missed");
        an.power_ups_used = i(a, "power_ups_used");
        an.queue = VecDeque::new();
        if let Some(last) = a.get("last_cmd").and_then(Value::as_u64) {
            an.last_cmd = Some(Command { action: last as u8, seq });
            seq += 1;
        } else {
            an.last_cmd = None;
        }
        for c in a.get("queue").and_then(Value::as_array).into_iter().flatten() {
            an.queue.push_back(Command { action: c.as_u64().unwrap_or(0) as u8, seq });
            seq += 1;
        }
        an.first_cmd_seq = if a.get("has_first_cmd").and_then(Value::as_bool).unwrap_or(false) {
            Some(0)
        } else {
            None
        };
    }
    g.next_seq = seq + 16;
    g.zookeepers = state["zookeepers"]
        .as_array()
        .expect("zookeepers")
        .iter()
        .map(|z| Zookeeper {
            x: i(z, "x"),
            y: i(z, "y"),
            dir: i(z, "dir") as u8,
            target: z.get("target").and_then(Value::as_u64).map(|t| t as usize),
            ticks_since_target: i(z, "ticks_since_target"),
        })
        .collect();
    g.ticks_until_powerup = i(state, "ticks_until_powerup");
    g.ticks_until_obstacle = i(state, "ticks_until_obstacle");
    g.ticks_until_zookeeper = i(state, "ticks_until_zookeeper");
    g.respawn.clear();
    for entry in state.get("respawn").and_then(Value::as_array).into_iter().flatten() {
        let tick = entry[0].as_i64().unwrap_or(0) as i32;
        for p in entry[1].as_array().into_iter().flatten() {
            let (x, y) = (p[0].as_i64().unwrap_or(0) as i32, p[1].as_i64().unwrap_or(0) as i32);
            g.respawn.push(Respawn { tick, cell: (y * w as i32 + x) as u32 });
        }
    }
    let calls = state.get("rng_calls").and_then(Value::as_u64).unwrap_or(0);
    let mut rng = zooscape::engine::dotnet_random::DotNetRandom::new(seed);
    for _ in 0..calls {
        rng.next();
    }
    g.rng = rng;
    g.game_over = false;
    g.events = 0;
    g
}
