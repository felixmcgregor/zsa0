//! Mirror of the engine's `GameSettings` (`EC2025/Application/Config/GameSettings.cs`).
//!
//! The JSON shape is the one `System.Text.Json` gives the C# object (PascalCase property names),
//! which is also what the oracle prints as `"settings"` on its init line, so the verifier can
//! build a [`Settings`] from exactly what the real engine ran with.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;

/// `Zooscape.Domain.Enums.PowerUpType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum PowerUpType {
    PowerPellet = 0,
    ChameleonCloak = 1,
    Scavenger = 2,
    BigMooseJuice = 3,
}

impl PowerUpType {
    pub const ALL: [PowerUpType; 4] = [
        PowerUpType::PowerPellet,
        PowerUpType::ChameleonCloak,
        PowerUpType::Scavenger,
        PowerUpType::BigMooseJuice,
    ];

    /// `PowerUpTypeExtensions.ToName`.
    pub fn name(self) -> &'static str {
        match self {
            PowerUpType::PowerPellet => "PowerPellet",
            PowerUpType::ChameleonCloak => "ChameleonCloak",
            PowerUpType::Scavenger => "Scavenger",
            PowerUpType::BigMooseJuice => "BigMooseJuice",
        }
    }

    /// `PowerUpTypeExtensions.FromName` (case-sensitive; the C# throws for anything else).
    pub fn from_name(name: &str) -> Option<PowerUpType> {
        PowerUpType::ALL.into_iter().find(|t| t.name() == name)
    }

    pub fn from_index(index: u8) -> Option<PowerUpType> {
        PowerUpType::ALL.get(index as usize).copied()
    }

    /// `ExtensionMethods.ToCellContents`: the `CellContents` value of this power-up on the map.
    #[inline]
    pub fn cell(self) -> u8 {
        5 + self as u8
    }

    /// `ExtensionMethods.ToPowerUpType` for the four power-up cell values.
    #[inline]
    pub fn from_cell(cell: u8) -> Option<PowerUpType> {
        match cell {
            5..=8 => PowerUpType::from_index(cell - 5),
            _ => None,
        }
    }
}

/// `SpawnIntervals`: parameters of a clamped normal distribution (in ticks).
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
pub struct SpawnIntervals {
    pub mean: i32,
    pub std_dev: f64,
    pub min: i32,
    pub max: i32,
}

impl SpawnIntervals {
    pub const fn new(mean: i32, std_dev: f64, min: i32, max: i32) -> Self {
        SpawnIntervals {
            mean,
            std_dev,
            min,
            max,
        }
    }
}

/// `ScoreStreak` (settings part).
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
pub struct ScoreStreakSettings {
    pub multiplier_growth_factor: f64,
    pub max: f64,
    pub reset_grace: i32,
}

/// `Zookeepers`.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
pub struct ZookeeperSettings {
    pub spawn_interval: SpawnIntervals,
    pub max: i32,
}

/// `PowerUpParameters`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
pub struct PowerUpParameters {
    pub rarity_weight: i32,
    pub value: i32,
    pub duration: i32,
}

/// `PowerUps`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PowerUpSettings {
    pub spawn_interval: SpawnIntervals,
    pub distance_from_players: i32,
    pub distance_from_other_power_ups: i32,
    /// `PowerUps.Types` in the **enumeration order of the engine's dictionary**. The order
    /// decides ties between equal `RarityWeight`s when a power-up type is drawn. When the engine
    /// binds its settings from configuration the order is the sorted key order
    /// (`BigMooseJuice, ChameleonCloak, PowerPellet, Scavenger`), not the file order.
    pub types: Vec<(PowerUpType, PowerUpParameters)>,
}

impl PowerUpSettings {
    pub fn get(&self, kind: PowerUpType) -> Option<&PowerUpParameters> {
        self.types.iter().find(|(t, _)| *t == kind).map(|(_, p)| p)
    }

    pub fn get_mut(&mut self, kind: PowerUpType) -> Option<&mut PowerUpParameters> {
        self.types
            .iter_mut()
            .find(|(t, _)| *t == kind)
            .map(|(_, p)| p)
    }
}

/// `Obstacles`. Obstacles are never placed by the engine, but their spawn timer and their
/// spawn-cell search still run and consume random numbers.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
pub struct ObstacleSettings {
    pub spawn_interval: SpawnIntervals,
    pub distance_from_players: i32,
    pub distance_from_player_spawn_points: i32,
    pub distance_from_other_obstacles: i32,
}

/// `PelletRespawn`.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
pub struct PelletRespawnSettings {
    pub spawn_interval: SpawnIntervals,
}

/// `GameSettings`, plus the one machine-dependent input of the engine ([`animal_order`]).
///
/// [`animal_order`]: Settings::animal_order
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SettingsWire", into = "SettingsWire")]
pub struct Settings {
    /// `file:<path>`, `string:<map string>` or `generate:<size>|<teleports>|<smoothness>|<openness>`.
    pub world_map: String,
    /// Unused by the simulation (host start-up only).
    pub start_game_timeout: i32,
    /// Milliseconds per tick; unused by the simulation.
    pub tick_duration: i32,
    pub max_ticks: i32,
    pub number_of_bots: i32,
    /// The queue accepts `command_queue_size + 1` commands (the engine checks `Count > max`).
    pub command_queue_size: i32,
    /// NOTE: the engine's appsettings.json calls this `TicksBetweenZookeeperRecalculate`, which
    /// the configuration binder ignores, so the class default 20 is what the engine uses.
    pub ticks_between_zookeeper_retarget: i32,
    pub points_per_pellet: i32,
    pub score_loss_percentage: i32,
    pub score_streak: ScoreStreakSettings,
    pub zookeepers: ZookeeperSettings,
    pub power_ups: PowerUpSettings,
    pub obstacles: ObstacleSettings,
    pub pellet_respawn: PelletRespawnSettings,
    /// `GameSettings.Seed`. Informational: [`Game::new`](super::game::Game::new) takes the seed
    /// of the global randomizer explicitly, like the engine host does.
    pub seed: i32,
    /// The order in which the engine enumerates its animals (indices in registration order),
    /// i.e. the enumeration order of a `ConcurrentDictionary<Guid, IAnimal>`. It depends on the
    /// bots' GUIDs and on the machine's CPU count, so it is an input here (the oracle reports
    /// it as `engine_animal_order`). Empty = [`default_animal_order`]. It only shows in the
    /// order of equal scores in the final ranking.
    pub animal_order: Vec<usize>,
}

/// The order the oracle gets with its default GUIDs (`...-00000000000{i+1}`) on a machine with
/// at most 37 logical CPUs: the hash of GUID `i+1` is `(i+1) << 24`, bucket `hash % 37`.
pub fn default_animal_order(number_of_bots: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..number_of_bots).collect();
    order.sort_by_key(|&i| (((i as u64 + 1) << 24) % 37, std::cmp::Reverse(i)));
    order
}

impl Default for Settings {
    /// `new GameSettings()`: the C# class defaults (all nested values zero, no power-up types).
    /// `Seed` is random in C#; here it is 0.
    fn default() -> Self {
        Settings {
            world_map: "file:StarterWorlds/World1.txt".to_string(),
            start_game_timeout: 30,
            tick_duration: 100,
            max_ticks: 1000,
            number_of_bots: 4,
            command_queue_size: 10,
            ticks_between_zookeeper_retarget: 20,
            points_per_pellet: 1,
            score_loss_percentage: 10,
            score_streak: ScoreStreakSettings::default(),
            zookeepers: ZookeeperSettings::default(),
            power_ups: PowerUpSettings::default(),
            obstacles: ObstacleSettings::default(),
            pellet_respawn: PelletRespawnSettings::default(),
            seed: 0,
            animal_order: Vec::new(),
        }
    }
}

impl Settings {
    /// The competition settings: `EC2025/Zooscape/appsettings.json` as the engine binds it.
    pub fn competition() -> Settings {
        let p = |rarity_weight, value, duration| PowerUpParameters {
            rarity_weight,
            value,
            duration,
        };
        Settings {
            world_map: "generate:51|6|0.0|0.5".to_string(),
            start_game_timeout: 120,
            tick_duration: 200,
            max_ticks: 2000,
            number_of_bots: 4,
            command_queue_size: 10,
            // appsettings.json has "TicksBetweenZookeeperRecalculate": 20, which is not a
            // GameSettings property; the class default applies (also 20).
            ticks_between_zookeeper_retarget: 20,
            points_per_pellet: 64,
            score_loss_percentage: 10,
            score_streak: ScoreStreakSettings {
                multiplier_growth_factor: 1.1,
                max: 4.0,
                reset_grace: 3,
            },
            zookeepers: ZookeeperSettings {
                spawn_interval: SpawnIntervals::new(250, 5.0, 225, 275),
                max: 4,
            },
            power_ups: PowerUpSettings {
                spawn_interval: SpawnIntervals::new(50, 7.5, 25, 75),
                distance_from_players: 10,
                distance_from_other_power_ups: 20,
                types: vec![
                    (PowerUpType::BigMooseJuice, p(4, 3, 5)),
                    (PowerUpType::ChameleonCloak, p(6, 0, 20)),
                    (PowerUpType::PowerPellet, p(10, 10, 0)),
                    (PowerUpType::Scavenger, p(2, 5, 5)),
                ],
            },
            obstacles: ObstacleSettings {
                spawn_interval: SpawnIntervals::new(50, 7.5, 25, 75),
                distance_from_players: 10,
                distance_from_player_spawn_points: 5,
                distance_from_other_obstacles: 10,
            },
            pellet_respawn: PelletRespawnSettings {
                spawn_interval: SpawnIntervals::new(100, 10.0, 50, 150),
            },
            seed: 0,
            animal_order: Vec::new(),
        }
    }

    /// These settings with a partial settings object (same JSON shape, e.g. the files in
    /// `tests/settings/`) laid on top, like the oracle's `--settings` overlay: objects are
    /// merged key by key, everything else is replaced.
    ///
    /// Unlike the .NET configuration binder this is case-sensitive and does not know the
    /// binder's string conversions; use the oracle's init line when exactness matters.
    pub fn with_overlay(&self, overlay: &Value) -> Result<Settings, SettingsError> {
        fn merge(base: &mut Value, overlay: &Value) {
            match (base, overlay) {
                (Value::Object(base), Value::Object(overlay)) => {
                    for (key, value) in overlay {
                        merge(base.entry(key.clone()).or_insert(Value::Null), value);
                    }
                }
                (base, overlay) => *base = overlay.clone(),
            }
        }
        let overlay = match overlay.get("GameSettings") {
            Some(section) if section.is_object() => section,
            _ => overlay,
        };
        let mut merged = serde_json::to_value(self).map_err(|e| SettingsError(e.to_string()))?;
        // Settings bound from configuration always have their `Types` in sorted key order.
        if overlay
            .pointer("/PowerUps/Types")
            .is_some_and(|types| types.is_object())
            && overlay.get(TYPES_ORDER_KEY).is_none()
        {
            if let Some(object) = merged.as_object_mut() {
                object.remove(TYPES_ORDER_KEY);
            }
        }
        merge(&mut merged, overlay);
        serde_json::from_value(merged).map_err(|e| SettingsError(e.to_string()))
    }

    /// The effective animal order: [`animal_order`](Self::animal_order), or the default one.
    pub fn effective_animal_order(&self) -> Vec<usize> {
        if self.animal_order.is_empty() {
            default_animal_order(self.number_of_bots.max(0) as usize)
        } else {
            self.animal_order.clone()
        }
    }
}

/// A settings object that cannot be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsError(pub String);

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid settings: {}", self.0)
    }
}

impl std::error::Error for SettingsError {}

const TYPES_ORDER_KEY: &str = "power_up_types_order";

// ---- JSON representation ----------------------------------------------------------------------

#[derive(Serialize, Deserialize, Default)]
#[serde(rename_all = "PascalCase", default)]
struct PowerUpsWire {
    spawn_interval: SpawnIntervals,
    distance_from_players: i32,
    distance_from_other_power_ups: i32,
    /// Keyed by type name. A JSON object carries no reliable order (and the engine does not
    /// use the file order either), hence `power_up_types_order` next to it.
    types: BTreeMap<String, PowerUpParameters>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct SettingsWire {
    world_map: String,
    start_game_timeout: i32,
    tick_duration: i32,
    max_ticks: i32,
    number_of_bots: i32,
    command_queue_size: i32,
    ticks_between_zookeeper_retarget: i32,
    points_per_pellet: i32,
    score_loss_percentage: i32,
    score_streak: ScoreStreakSettings,
    zookeepers: ZookeeperSettings,
    power_ups: PowerUpsWire,
    obstacles: ObstacleSettings,
    pellet_respawn: PelletRespawnSettings,
    seed: i32,
    /// Enumeration order of `PowerUps.Types` (the oracle's extra key). Without it the types
    /// are taken in sorted name order, which is what the .NET configuration binder produces.
    #[serde(rename = "power_up_types_order", skip_serializing_if = "Option::is_none")]
    power_up_types_order: Option<Vec<String>>,
    #[serde(rename = "engine_animal_order", skip_serializing_if = "Vec::is_empty")]
    engine_animal_order: Vec<usize>,
}

impl Default for SettingsWire {
    fn default() -> Self {
        Settings::default().into()
    }
}

impl From<Settings> for SettingsWire {
    fn from(s: Settings) -> Self {
        SettingsWire {
            world_map: s.world_map,
            start_game_timeout: s.start_game_timeout,
            tick_duration: s.tick_duration,
            max_ticks: s.max_ticks,
            number_of_bots: s.number_of_bots,
            command_queue_size: s.command_queue_size,
            ticks_between_zookeeper_retarget: s.ticks_between_zookeeper_retarget,
            points_per_pellet: s.points_per_pellet,
            score_loss_percentage: s.score_loss_percentage,
            score_streak: s.score_streak,
            zookeepers: s.zookeepers,
            power_ups: PowerUpsWire {
                spawn_interval: s.power_ups.spawn_interval,
                distance_from_players: s.power_ups.distance_from_players,
                distance_from_other_power_ups: s.power_ups.distance_from_other_power_ups,
                types: s
                    .power_ups
                    .types
                    .iter()
                    .map(|(t, p)| (t.name().to_string(), *p))
                    .collect(),
            },
            obstacles: s.obstacles,
            pellet_respawn: s.pellet_respawn,
            seed: s.seed,
            power_up_types_order: Some(
                s.power_ups
                    .types
                    .iter()
                    .map(|(t, _)| t.name().to_string())
                    .collect(),
            ),
            engine_animal_order: s.animal_order,
        }
    }
}

impl TryFrom<SettingsWire> for Settings {
    type Error = SettingsError;

    fn try_from(w: SettingsWire) -> Result<Self, SettingsError> {
        let mut names: Vec<&String> = w.power_ups.types.keys().collect();
        if let Some(order) = &w.power_up_types_order {
            let position = |name: &String| order.iter().position(|o| o == name).unwrap_or(usize::MAX);
            names.sort_by_key(|name| position(name)); // stable: unlisted names stay sorted
        }
        let mut types = Vec::with_capacity(names.len());
        for name in names {
            // The engine's PowerUpService constructor throws for any other name.
            let kind = PowerUpType::from_name(name)
                .ok_or_else(|| SettingsError(format!("invalid power up name: {name}")))?;
            types.push((kind, w.power_ups.types[name]));
        }
        Ok(Settings {
            world_map: w.world_map,
            start_game_timeout: w.start_game_timeout,
            tick_duration: w.tick_duration,
            max_ticks: w.max_ticks,
            number_of_bots: w.number_of_bots,
            command_queue_size: w.command_queue_size,
            ticks_between_zookeeper_retarget: w.ticks_between_zookeeper_retarget,
            points_per_pellet: w.points_per_pellet,
            score_loss_percentage: w.score_loss_percentage,
            score_streak: w.score_streak,
            zookeepers: w.zookeepers,
            power_ups: PowerUpSettings {
                spawn_interval: w.power_ups.spawn_interval,
                distance_from_players: w.power_ups.distance_from_players,
                distance_from_other_power_ups: w.power_ups.distance_from_other_power_ups,
                types,
            },
            obstacles: w.obstacles,
            pellet_respawn: w.pellet_respawn,
            seed: w.seed,
            animal_order: w.engine_animal_order,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn default_animal_order_matches_the_oracle() {
        assert_eq!(default_animal_order(4), vec![3, 0, 1, 2]);
        assert_eq!(default_animal_order(3), vec![0, 1, 2]);
        assert_eq!(default_animal_order(0), Vec::<usize>::new());
    }

    #[test]
    fn json_round_trip_keeps_the_type_order() {
        let mut s = Settings::competition();
        s.power_ups.types.reverse();
        s.animal_order = vec![2, 0, 3, 1];
        let value = serde_json::to_value(&s).unwrap();
        assert_eq!(serde_json::from_value::<Settings>(value).unwrap(), s);
        let text = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<Settings>(&text).unwrap(), s);
    }

    #[test]
    fn types_without_an_explicit_order_are_sorted_like_the_binder() {
        // File order of the engine's appsettings.json; the bound dictionary is sorted.
        let text = r#"{"PowerUps": {"Types": {
            "PowerPellet": {"RarityWeight": 10, "Value": 10, "Duration": 0},
            "ChameleonCloak": {"RarityWeight": 6, "Value": 0, "Duration": 20},
            "Scavenger": {"RarityWeight": 2, "Value": 5, "Duration": 5},
            "BigMooseJuice": {"RarityWeight": 4, "Value": 3, "Duration": 5}}}}"#;
        let s: Settings = serde_json::from_str(text).unwrap();
        assert_eq!(s.power_ups.types, Settings::competition().power_ups.types);
    }

    #[test]
    fn overlay_merges_nested_objects() {
        let overlay = json!({
            "MaxTicks": 300,
            "TicksBetweenZookeeperRecalculate": 3,
            "PowerUps": {"SpawnInterval": {"Mean": 5}, "Types": {"Scavenger": {"RarityWeight": 9}}}
        });
        let s = Settings::competition().with_overlay(&overlay).unwrap();
        let mut expected = Settings::competition();
        expected.max_ticks = 300;
        expected.power_ups.spawn_interval.mean = 5;
        expected
            .power_ups
            .get_mut(PowerUpType::Scavenger)
            .unwrap()
            .rarity_weight = 9;
        assert_eq!(s, expected);
        assert_eq!(s.ticks_between_zookeeper_retarget, 20);
    }
}
