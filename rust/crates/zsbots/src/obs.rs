//! What a bot sees: exactly the engine's `GameState` SignalR payload, in the JSON shape of
//! `docs/BOT_PROTOCOL.md` ("state" message). Nothing hidden (no streaks, queues, zookeeper
//! targets, timers, RNG) is ever put in here.

use serde_json::{json, Value};
use zooscape::engine::game::Game;

/// A power-up that is currently active on an animal (`ActivePowerUp` on the wire).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObsActive {
    /// `PowerUpType` integer: 0 PowerPellet, 1 ChameleonCloak, 2 Scavenger, 3 BigMooseJuice.
    pub kind: u8,
    /// `TicksRemaining`.
    pub ticks: i32,
    /// `Value` (a double on the wire).
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObsAnimal {
    pub id: String,
    pub nickname: String,
    pub x: i32,
    pub y: i32,
    pub spawn_x: i32,
    pub spawn_y: i32,
    pub score: i32,
    pub captured: i32,
    pub distance: i32,
    pub viable: bool,
    /// Held power-up type (`PowerUpType` integer) or `None`.
    pub held: Option<u8>,
    pub active: Option<ObsActive>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObsZookeeper {
    pub id: String,
    pub nickname: String,
    pub x: i32,
    pub y: i32,
    pub spawn_x: i32,
    pub spawn_y: i32,
}

/// One published game state: the state *after* engine tick `tick` was processed.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub tick: i32,
    pub width: i32,
    pub height: i32,
    /// Cell contents (`CellContents` integers), row-major: `cells[y * width + x]`.
    pub cells: Vec<u8>,
    /// Animals in the order the engine sends them (its dictionary enumeration order).
    pub animals: Vec<ObsAnimal>,
    /// Zookeepers in the order the engine sends them (spawn order).
    pub zookeepers: Vec<ObsZookeeper>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObsError(pub String);

impl std::fmt::Display for ObsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bad observation: {}", self.0)
    }
}

impl std::error::Error for ObsError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ObsError> {
    Err(ObsError(msg.into()))
}

fn get_i32(v: &Value, key: &str) -> Result<i32, ObsError> {
    match v.get(key).and_then(Value::as_i64) {
        Some(n) => Ok(n as i32),
        None => err(format!("missing integer '{key}'")),
    }
}

fn get_str(v: &Value, key: &str) -> String {
    v.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

impl Observation {
    /// Index into [`Observation::cells`].
    #[inline]
    pub fn index(&self, x: i32, y: i32) -> usize {
        (y * self.width + x) as usize
    }

    #[inline]
    pub fn cell(&self, x: i32, y: i32) -> u8 {
        self.cells[self.index(x, y)]
    }

    /// The animal with this id, if present.
    pub fn animal(&self, id: &str) -> Option<&ObsAnimal> {
        self.animals.iter().find(|a| a.id == id)
    }

    /// Parses a protocol "state" message (the `type` key is not checked).
    pub fn from_json(v: &Value) -> Result<Observation, ObsError> {
        let tick = get_i32(v, "tick")?;
        let rows = match v.get("cells").and_then(Value::as_array) {
            Some(rows) if !rows.is_empty() => rows,
            _ => return err("missing 'cells'"),
        };
        let height = rows.len() as i32;
        let width = rows[0].as_str().map(|r| r.len()).unwrap_or(0) as i32;
        if width == 0 {
            return err("empty cell row");
        }
        let mut cells = Vec::with_capacity((width * height) as usize);
        for (y, row) in rows.iter().enumerate() {
            let row = match row.as_str() {
                Some(r) if r.len() as i32 == width => r,
                _ => return err(format!("cell row {y} is not a string of width {width}")),
            };
            for b in row.bytes() {
                if !b.is_ascii_digit() {
                    return err(format!("non-digit in cell row {y}"));
                }
                cells.push(b - b'0');
            }
        }
        let mut animals = Vec::new();
        for a in v.get("animals").and_then(Value::as_array).into_iter().flatten() {
            let active = match a.get("active") {
                Some(Value::Object(o)) => Some(ObsActive {
                    kind: o.get("type").and_then(Value::as_u64).unwrap_or(0) as u8,
                    ticks: o.get("ticks").and_then(Value::as_i64).unwrap_or(0) as i32,
                    value: o.get("value").and_then(Value::as_f64).unwrap_or(0.0),
                }),
                _ => None,
            };
            animals.push(ObsAnimal {
                id: get_str(a, "id"),
                nickname: get_str(a, "nickname"),
                x: get_i32(a, "x")?,
                y: get_i32(a, "y")?,
                spawn_x: get_i32(a, "spawn_x")?,
                spawn_y: get_i32(a, "spawn_y")?,
                score: get_i32(a, "score")?,
                captured: get_i32(a, "captured")?,
                distance: get_i32(a, "distance")?,
                viable: a.get("viable").and_then(Value::as_bool).unwrap_or(false),
                held: a.get("held").and_then(Value::as_u64).map(|h| h as u8),
                active,
            });
        }
        let mut zookeepers = Vec::new();
        for z in v.get("zookeepers").and_then(Value::as_array).into_iter().flatten() {
            zookeepers.push(ObsZookeeper {
                id: get_str(z, "id"),
                nickname: get_str(z, "nickname"),
                x: get_i32(z, "x")?,
                y: get_i32(z, "y")?,
                spawn_x: get_i32(z, "spawn_x").unwrap_or(0),
                spawn_y: get_i32(z, "spawn_y").unwrap_or(0),
            });
        }
        Ok(Observation { tick, width, height, cells, animals, zookeepers })
    }

    /// The protocol "state" message for this observation.
    pub fn to_json(&self) -> Value {
        let rows: Vec<String> = (0..self.height)
            .map(|y| {
                let start = (y * self.width) as usize;
                self.cells[start..start + self.width as usize]
                    .iter()
                    .map(|&c| (b'0' + c) as char)
                    .collect()
            })
            .collect();
        let animals: Vec<Value> = self
            .animals
            .iter()
            .map(|a| {
                json!({
                    "id": a.id, "nickname": a.nickname, "x": a.x, "y": a.y,
                    "spawn_x": a.spawn_x, "spawn_y": a.spawn_y, "score": a.score,
                    "captured": a.captured, "distance": a.distance, "viable": a.viable,
                    "held": a.held,
                    "active": a.active.map(|p| json!({"type": p.kind, "ticks": p.ticks, "value": p.value})),
                })
            })
            .collect();
        let zookeepers: Vec<Value> = self
            .zookeepers
            .iter()
            .map(|z| {
                json!({"id": z.id, "nickname": z.nickname, "x": z.x, "y": z.y,
                       "spawn_x": z.spawn_x, "spawn_y": z.spawn_y})
            })
            .collect();
        json!({"type": "state", "tick": self.tick, "cells": rows,
               "animals": animals, "zookeepers": zookeepers})
    }

    /// What the engine would publish to bots right now for `game` (call it after
    /// [`Game::tick`]): cells, animals in the engine's enumeration order
    /// (`shared.animal_order`), zookeepers in spawn order.
    ///
    /// `ids` / `nicknames` are indexed by *registration* index (the index into `game.animals`).
    /// Zookeeper ids are synthetic and stable (`zookeeper_id(i)`).
    pub fn from_game(game: &Game, ids: &[String], nicknames: &[String]) -> Observation {
        let width = game.width();
        let height = game.height();
        let animals = game
            .shared
            .animal_order
            .iter()
            .map(|&i| {
                let a = &game.animals[i];
                ObsAnimal {
                    id: ids[i].clone(),
                    nickname: nicknames[i].clone(),
                    x: a.x,
                    y: a.y,
                    spawn_x: a.spawn_x,
                    spawn_y: a.spawn_y,
                    score: a.score,
                    captured: a.captured,
                    distance: a.distance,
                    viable: a.viable,
                    held: a.held.map(|k| k as u8),
                    active: a.active.map(|p| ObsActive {
                        kind: p.kind as u8,
                        ticks: p.ticks_remaining,
                        value: p.value,
                    }),
                }
            })
            .collect();
        let (zx, zy) = game.shared.zookeeper_spawn;
        let zookeepers = game
            .zookeepers
            .iter()
            .enumerate()
            .map(|(i, z)| ObsZookeeper {
                id: zookeeper_id(i),
                nickname: format!("zookeeper{i}"),
                x: z.x,
                y: z.y,
                spawn_x: zx,
                spawn_y: zy,
            })
            .collect();
        Observation { tick: game.tick, width, height, cells: game.cells.clone(), animals, zookeepers }
    }
}

/// The fixed GUID the arena gives seat/registration index `i` (same scheme as the oracle).
pub fn animal_guid(i: usize) -> String {
    format!("00000000-0000-0000-0000-{:012x}", i + 1)
}

/// Synthetic, stable zookeeper id for spawn index `i`.
pub fn zookeeper_id(i: usize) -> String {
    format!("00000000-0000-0000-0001-{:012x}", i + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::settings::Settings;

    #[test]
    fn json_round_trip_and_from_game() {
        let game = Game::new(&Settings::competition(), 42);
        let ids: Vec<String> = (0..4).map(animal_guid).collect();
        let names: Vec<String> = (0..4).map(|i| format!("bot{i}")).collect();
        let obs = Observation::from_game(&game, &ids, &names);
        assert_eq!(obs.width, game.width());
        assert_eq!(obs.animals.len(), 4);
        let back = Observation::from_json(&obs.to_json()).unwrap();
        assert_eq!(back, obs);
        for a in &obs.animals {
            assert_eq!(obs.cell(a.spawn_x, a.spawn_y), zooscape::engine::game::cell::ANIMAL_SPAWN);
        }
    }
}
