//! The oracle's `<STATE>` object for a [`Game`] (see `docs/ORACLE_PROTOCOL.md`): same keys, same
//! value encodings, so the two can be compared with plain JSON equality.

use super::dotnet_config::non_finite_name;
use super::game::Game;
use serde_json::{json, Map, Value};

impl Game {
    /// The complete internal state as the oracle prints it for the real engine.
    pub fn dump(&self) -> Value {
        let mut state = Map::new();
        state.insert("tick".into(), json!(self.tick));
        state.insert("cells".into(), json!(self.cell_rows()));
        state.insert(
            "animals".into(),
            Value::Array(
                self.animals
                    .iter()
                    .map(|a| {
                        json!({
                            "x": a.x,
                            "y": a.y,
                            "spawn_x": a.spawn_x,
                            "spawn_y": a.spawn_y,
                            "dir": a.dir,
                            "score": a.score,
                            "captured": a.captured,
                            "distance": a.distance,
                            "viable": a.viable,
                            "ticks_on_spawn": a.ticks_on_spawn,
                            "held": a.held.map(|kind| kind as u8),
                            "active": a.active.map(|active| json!({
                                "type": active.kind as u8,
                                "ticks": active.ticks_remaining,
                                // A double holding an integer; .NET prints it without a
                                // fractional part.
                                "value": integral_or_float(active.value),
                            })),
                            // Out.WriteDouble: a JSON number, or "NaN" / "Infinity" /
                            // "-Infinity" as a string.
                            "streak_mult": match non_finite_name(a.streak_mult) {
                                Some(name) => json!(name),
                                None => json!(a.streak_mult),
                            },
                            "streak_missed": a.streak_missed,
                            "power_ups_used": a.power_ups_used,
                            "queue": a.queue.iter().map(|c| c.action).collect::<Vec<u8>>(),
                            "last_cmd": a.last_cmd.map(|c| c.action),
                            "has_first_cmd": a.first_cmd_seq.is_some(),
                        })
                    })
                    .collect(),
            ),
        );
        state.insert(
            "zookeepers".into(),
            Value::Array(
                self.zookeepers
                    .iter()
                    .map(|z| {
                        json!({
                            "x": z.x,
                            "y": z.y,
                            "dir": z.dir,
                            "target": z.target,
                            "ticks_since_target": z.ticks_since_target,
                        })
                    })
                    .collect(),
            ),
        );
        state.insert("ticks_until_powerup".into(), json!(self.ticks_until_powerup));
        state.insert("ticks_until_obstacle".into(), json!(self.ticks_until_obstacle));
        state.insert("ticks_until_zookeeper".into(), json!(self.ticks_until_zookeeper));

        // PelletsToRespawn ordered by tick; `respawn` is kept in exactly that order.
        let mut respawn: Vec<Value> = Vec::new();
        let mut k = 0;
        while k < self.respawn.len() {
            let tick = self.respawn[k].tick;
            let mut pellets = Vec::new();
            while k < self.respawn.len() && self.respawn[k].tick == tick {
                let (x, y) = self.shared.coords(self.respawn[k].cell as usize);
                pellets.push(json!([x, y]));
                k += 1;
            }
            respawn.push(json!([tick, pellets]));
        }
        state.insert("respawn".into(), Value::Array(respawn));
        state.insert("rng_calls".into(), json!(self.rng.calls()));
        Value::Object(state)
    }

    /// The map as rows of `CellContents` digits (`cells[y]`, character `x`).
    pub fn cell_rows(&self) -> Vec<String> {
        let width = self.shared.width as usize;
        self.cells
            .chunks(width.max(1))
            .map(|row| row.iter().map(|&c| (b'0' + c) as char).collect())
            .collect()
    }

    /// The current map in the engine's map-string format (rows joined by `\n`).
    pub fn map_string(&self) -> String {
        self.cell_rows().join("\n")
    }
}

fn integral_or_float(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 9.0e15 {
        json!(value as i64)
    } else {
        json!(value)
    }
}

/// A 64-bit FNV-1a hash (16 hex digits) of a JSON value in a canonical form (object keys
/// sorted, no whitespace). Recorded lockstep traces store one per tick instead of the full
/// state (`zs-verify game --record`, `tests/engine_game.rs`).
pub fn state_hash(value: &Value) -> String {
    let mut text = String::new();
    write_canonical(value, &mut text);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in text.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (k, item) in items.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(object) => {
            let mut keys: Vec<&String> = object.keys().collect();
            keys.sort();
            out.push('{');
            for (k, key) in keys.into_iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                write_canonical(&object[key], out);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}
