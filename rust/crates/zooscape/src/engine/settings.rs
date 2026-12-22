//! Mirror of the engine's `GameSettings` (`EC2025/Application/Config/GameSettings.cs`).
//!
//! The JSON shape is the one `System.Text.Json` gives the C# object (PascalCase property names),
//! which is also what the oracle prints as `"settings"` on its init line, so the verifier can
//! build a [`Settings`] from exactly what the real engine ran with.

use super::dotnet_config::{
    as_enumerable, child_keys, convert_double, convert_int32, non_finite_name,
    parse_json_configuration, read_all_text, value as config_value, JsonConfigError, ProviderData,
};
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
    #[serde(with = "named_f64")]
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
    #[serde(with = "named_f64")]
    pub multiplier_growth_factor: f64,
    #[serde(with = "named_f64")]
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

    /// These settings with a partial settings object laid on top, exactly like the oracle's
    /// `--settings` overlay (and the engine host's configuration binder): see
    /// [`with_layers`](Self::with_layers). The value is rendered as JSON text first, so numbers
    /// are seen the way `serde_json` prints them (`5.0` stays a double, `1e3` was already turned
    /// into `1000.0`); use [`with_overlay_text`](Self::with_overlay_text) for files, which keeps
    /// their raw number text, comments and duplicate-key errors.
    pub fn with_overlay(&self, overlay: &Value) -> Result<Settings, SettingsError> {
        self.with_layers(&[SettingsLayer::from_value(overlay)?, SettingsLayer::new()])
    }

    /// These settings with a JSON settings file (its text) laid on top, exactly like the
    /// oracle's `--settings FILE`: `with_layers(&[SettingsLayer::from_json_text(text)?, empty])`
    /// (the empty layer stands for the oracle's command-line provider, which sorts the
    /// `PowerUps.Types` keys once more).
    pub fn with_overlay_text(&self, text: &str) -> Result<Settings, SettingsError> {
        self.with_layers(&[SettingsLayer::from_json_text(text)?, SettingsLayer::new()])
    }

    /// The .NET configuration binder (`ConfigurationBinder.Bind`, binder 8.0.2) on a
    /// `GameSettings` whose configuration has these settings as its first provider (the
    /// engine's `appsettings.json`) and `layers` as the later ones, in order:
    ///
    /// * keys are case-insensitive, the last provider with a value wins;
    /// * a value is converted like `Int32Converter` / `DoubleConverter` do it (trimmed;
    ///   hexadecimal `#`, `0x`, `&h` for ints; `NaN`/`Infinity` for doubles; trailing `'\0'`s
    ///   allowed), and one that does not convert fails the whole binding (first failure in
    ///   property declaration order);
    /// * a scalar for an object, children of a scalar, and unknown keys are ignored;
    /// * `PowerUps.Types` gets one entry per key in the binder's order (each provider's keys
    ///   sorted with `ConfigurationKeyComparer` by .NET's unstable `List.Sort`, case variants
    ///   merged keeping the first): an entry with a value that does not convert is dropped
    ///   silently, a key without children gives an all-zero entry, and a key that is not
    ///   exactly a `PowerUpType` name makes the engine refuse to start.
    ///
    /// Errors carry the oracle's messages (`docs/ORACLE_PROTOCOL.md`; exit code 2, or 1 for
    /// those starting with `unexpected failure`).
    pub fn with_layers(&self, layers: &[SettingsLayer]) -> Result<Settings, SettingsError> {
        let layer_data: Vec<&ProviderData> = layers.iter().map(|layer| &layer.data).collect();
        let mut s = self.clone();
        let binder = Binder {
            layers: &layer_data,
        };
        binder.string("WorldMap", &mut s.world_map);
        binder.int("StartGameTimeout", &mut s.start_game_timeout)?;
        binder.int("TickDuration", &mut s.tick_duration)?;
        binder.int("MaxTicks", &mut s.max_ticks)?;
        binder.int("NumberOfBots", &mut s.number_of_bots)?;
        binder.int("CommandQueueSize", &mut s.command_queue_size)?;
        binder.int(
            "TicksBetweenZookeeperRetarget",
            &mut s.ticks_between_zookeeper_retarget,
        )?;
        binder.int("PointsPerPellet", &mut s.points_per_pellet)?;
        binder.int("ScoreLossPercentage", &mut s.score_loss_percentage)?;
        binder.double(
            "ScoreStreak:MultiplierGrowthFactor",
            &mut s.score_streak.multiplier_growth_factor,
        )?;
        binder.double("ScoreStreak:Max", &mut s.score_streak.max)?;
        binder.int("ScoreStreak:ResetGrace", &mut s.score_streak.reset_grace)?;
        binder.intervals("Zookeepers:SpawnInterval", &mut s.zookeepers.spawn_interval)?;
        binder.int("Zookeepers:Max", &mut s.zookeepers.max)?;
        binder.intervals("PowerUps:SpawnInterval", &mut s.power_ups.spawn_interval)?;
        binder.int(
            "PowerUps:DistanceFromPlayers",
            &mut s.power_ups.distance_from_players,
        )?;
        binder.int(
            "PowerUps:DistanceFromOtherPowerUps",
            &mut s.power_ups.distance_from_other_power_ups,
        )?;
        let types = bind_power_up_types(self, &layer_data);
        binder.intervals("Obstacles:SpawnInterval", &mut s.obstacles.spawn_interval)?;
        binder.int(
            "Obstacles:DistanceFromPlayers",
            &mut s.obstacles.distance_from_players,
        )?;
        binder.int(
            "Obstacles:DistanceFromPlayerSpawnPoints",
            &mut s.obstacles.distance_from_player_spawn_points,
        )?;
        binder.int(
            "Obstacles:DistanceFromOtherObstacles",
            &mut s.obstacles.distance_from_other_obstacles,
        )?;
        binder.intervals(
            "PelletRespawn:SpawnInterval",
            &mut s.pellet_respawn.spawn_interval,
        )?;
        binder.int("Seed", &mut s.seed)?;
        // PowerUpService constructor: PowerUpTypeExtensions.FromName(kv.Key) for every entry.
        let mut bound = Vec::with_capacity(types.len());
        for (name, params) in types {
            let kind = PowerUpType::from_name(&name).ok_or_else(|| {
                SettingsError(format!(
                    "the engine cannot be constructed with these settings: ArgumentException: Invalid power up name: {name}"
                ))
            })?;
            bound.push((kind, params));
        }
        s.power_ups.types = bound;
        Ok(s)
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

/// A settings object that cannot be read, or settings the engine refuses. The messages of
/// [`Settings::with_layers`] are the oracle's (without its `oracle: game: ` prefix).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsError(pub String);

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid settings: {}", self.0)
    }
}

impl std::error::Error for SettingsError {}

/// One configuration provider for [`Settings::with_layers`]: keys relative to the
/// `GameSettings` section (`PowerUps:SpawnInterval:StdDev`, any case) with string values, in
/// insertion order (which can matter for the order of `PowerUps.Types`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SettingsLayer {
    data: ProviderData,
}

impl SettingsLayer {
    pub fn new() -> SettingsLayer {
        SettingsLayer::default()
    }

    /// What the oracle makes of its `--settings` file: the JSON configuration file is parsed
    /// like `AddJsonStream` does (comments, trailing commas, raw number text, case-insensitive
    /// duplicate keys are an error); if it has a `GameSettings` object with at least one key
    /// below it, that object is the overlay, else the whole file; its keys and non-null values
    /// are taken in `AsEnumerable` order.
    pub fn from_json_text(text: &str) -> Result<SettingsLayer, SettingsError> {
        let parsed = parse_json_configuration(text).map_err(|e| match e {
            JsonConfigError::Format(message) => SettingsError(format!(
                "--settings file is not valid JSON configuration: {message}"
            )),
            JsonConfigError::InvalidOperation(message) => SettingsError(format!(
                "unexpected failure: System.InvalidOperationException: {message}"
            )),
        })?;
        let wrapped = !child_keys(&[&parsed], Some(SECTION)).is_empty();
        let root = wrapped.then_some(SECTION);
        let mut data = ProviderData::new();
        for (key, value) in as_enumerable(&parsed, root) {
            if let Some(value) = value {
                data.set(&key, Some(value));
            }
        }
        Ok(SettingsLayer { data })
    }

    /// [`from_json_text`](Self::from_json_text) of a file's bytes decoded like
    /// `File.ReadAllText` (byte order marks, invalid UTF-8 as U+FFFD).
    pub fn from_json_bytes(bytes: &[u8]) -> Result<SettingsLayer, SettingsError> {
        SettingsLayer::from_json_text(&read_all_text(bytes))
    }

    /// [`from_json_text`](Self::from_json_text) of the value as `serde_json` prints it.
    pub fn from_value(value: &Value) -> Result<SettingsLayer, SettingsError> {
        let text = serde_json::to_string(value).map_err(|e| SettingsError(e.to_string()))?;
        SettingsLayer::from_json_text(&text)
    }

    /// Sets `key` (relative to `GameSettings`, e.g. `Seed`) like an in-memory provider entry.
    pub fn set(&mut self, key: &str, value: &str) {
        self.data.set(key, Some(value.to_string()));
    }

    /// The value of `key` (case-insensitive) in this layer.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.data.get(key).and_then(|value| value.as_deref())
    }

    /// The entries in insertion order.
    pub fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.data
            .entries()
            .iter()
            .filter_map(|(key, value)| Some((key.as_str(), value.as_deref()?)))
    }
}

const SECTION: &str = "GameSettings";

/// Property lookups of [`Settings::with_layers`]. A property no layer has a value for keeps
/// the base value (the base provider has every scalar property).
struct Binder<'a> {
    layers: &'a [&'a ProviderData],
}

impl Binder<'_> {
    fn value(&self, path: &str) -> Option<&str> {
        config_value(self.layers, path)
    }

    fn fail(path: &str, type_name: &str) -> SettingsError {
        SettingsError(format!(
            "settings cannot be bound to GameSettings: Failed to convert configuration value at '{SECTION}:{path}' to type '{type_name}'."
        ))
    }

    fn string(&self, path: &str, target: &mut String) {
        if let Some(value) = self.value(path) {
            *target = value.to_string();
        }
    }

    fn int(&self, path: &str, target: &mut i32) -> Result<(), SettingsError> {
        if let Some(value) = self.value(path) {
            *target = convert_int32(value).ok_or_else(|| Binder::fail(path, "System.Int32"))?;
        }
        Ok(())
    }

    fn double(&self, path: &str, target: &mut f64) -> Result<(), SettingsError> {
        if let Some(value) = self.value(path) {
            *target =
                convert_double(value).ok_or_else(|| Binder::fail(path, "System.Double"))?;
        }
        Ok(())
    }

    fn intervals(&self, path: &str, target: &mut SpawnIntervals) -> Result<(), SettingsError> {
        self.int(&format!("{path}:Mean"), &mut target.mean)?;
        self.double(&format!("{path}:StdDev"), &mut target.std_dev)?;
        self.int(&format!("{path}:Min"), &mut target.min)?;
        self.int(&format!("{path}:Max"), &mut target.max)
    }
}

/// `BindDictionary` for `PowerUps.Types` (`Dictionary<string, PowerUpParameters>`, initially
/// empty): one entry per child key in `GetChildren` order. The base settings provide the keys
/// `PowerUps:Types:<name>:RarityWeight|Value|Duration` of their types.
fn bind_power_up_types(
    base: &Settings,
    layers: &[&ProviderData],
) -> Vec<(String, PowerUpParameters)> {
    const PATH: &str = "PowerUps:Types";
    let mut base_data = ProviderData::new();
    for (kind, p) in &base.power_ups.types {
        let name = kind.name();
        for (property, value) in [
            ("RarityWeight", p.rarity_weight),
            ("Value", p.value),
            ("Duration", p.duration),
        ] {
            base_data.set(&format!("{PATH}:{name}:{property}"), Some(value.to_string()));
        }
    }
    let mut providers: Vec<&ProviderData> = vec![&base_data];
    providers.extend_from_slice(layers);
    let mut entries = Vec::new();
    'entries: for key in child_keys(&providers, Some(PATH)) {
        let path = format!("{PATH}:{key}");
        let mut params = PowerUpParameters::default();
        // With children: a new PowerUpParameters bound property by property, and a conversion
        // error is swallowed by BindDictionary (the entry is not added). Without children (a
        // scalar value): a default instance.
        if !child_keys(&providers, Some(&path)).is_empty() {
            for (property, field) in [
                ("RarityWeight", &mut params.rarity_weight),
                ("Value", &mut params.value),
                ("Duration", &mut params.duration),
            ] {
                if let Some(value) = config_value(&providers, &format!("{path}:{property}")) {
                    match convert_int32(value) {
                        Some(v) => *field = v,
                        None => continue 'entries,
                    }
                }
            }
        }
        entries.push((key, params));
    }
    entries
}

/// Doubles as System.Text.Json writes them with `AllowNamedFloatingPointLiterals` (what the
/// oracle prints): numbers, or the strings `NaN`, `Infinity`, `-Infinity`.
mod named_f64 {
    use super::non_finite_name;
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        match non_finite_name(*value) {
            Some(name) => serializer.serialize_str(name),
            None => serializer.serialize_f64(*value),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        struct NamedF64;
        impl Visitor<'_> for NamedF64 {
            type Value = f64;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a number or \"NaN\", \"Infinity\", \"-Infinity\"")
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
                Ok(v)
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
                Ok(v as f64)
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
                Ok(v as f64)
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<f64, E> {
                match v {
                    "NaN" => Ok(f64::NAN),
                    "Infinity" => Ok(f64::INFINITY),
                    "-Infinity" => Ok(f64::NEG_INFINITY),
                    _ => Err(E::invalid_value(de::Unexpected::Str(v), &self)),
                }
            }
        }
        deserializer.deserialize_any(NamedF64)
    }
}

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
    fn overlay_keys_are_case_insensitive_and_values_are_converted() {
        let s = Settings::competition()
            .with_overlay_text(
                r#"{"maxTicks": 333, "powerUps": {"distanceFromPlayers": "  7 "},
                "PowerUps:SpawnInterval:StdDev": "NaN", "Seed": "0x10"}"#,
            )
            .unwrap();
        assert_eq!(s.max_ticks, 333);
        assert_eq!(s.power_ups.distance_from_players, 7);
        assert!(s.power_ups.spawn_interval.std_dev.is_nan());
        assert_eq!(s.seed, 16);
        let s = Settings::competition()
            .with_overlay_text(r#"{"gamesettings": {"MaxTicks": 7}, "MaxTicks": 9}"#)
            .unwrap();
        assert_eq!(s.max_ticks, 7);
        let s = Settings::competition()
            .with_overlay_text(r#"{"GameSettings": {"MaxTicks": {}}, "MaxTicks": 9}"#)
            .unwrap();
        assert_eq!(s.max_ticks, 2000);
        let s = Settings::competition()
            .with_overlay_text(r#"{"GameSettings": 5, "MaxTicks": 9, "PowerUps": 5}"#)
            .unwrap();
        assert_eq!(s.max_ticks, 9);
    }

    #[test]
    fn overlay_errors_carry_the_oracle_messages() {
        let err = |text: &str| Settings::competition().with_overlay_text(text).unwrap_err().0;
        let max_ticks = "settings cannot be bound to GameSettings: Failed to convert configuration value at 'GameSettings:MaxTicks' to type 'System.Int32'.";
        assert_eq!(err(r#"{"MaxTicks": 1e3}"#), max_ticks);
        // The first failing property in declaration order is reported.
        assert_eq!(
            err(r#"{"PowerUps": {"SpawnInterval": {"StdDev": "&h2.5"}}, "MaxTicks": null}"#),
            max_ticks
        );
        assert_eq!(
            err(r#"{"MaxTicks": 1, "maxTicks": 2}"#),
            "--settings file is not valid JSON configuration: A duplicate key 'maxTicks' was found."
        );
        assert_eq!(
            err(r#"{"PowerUps": {"Types": {"powerPellet": {"RarityWeight": 1}}}}"#),
            "the engine cannot be constructed with these settings: ArgumentException: Invalid power up name: powerPellet"
        );
        assert_eq!(
            err(r#"{"PowerUps": {"Types": [{"RarityWeight": 1}]}}"#),
            "the engine cannot be constructed with these settings: ArgumentException: Invalid power up name: 0"
        );
        assert!(err("{\"WorldMap\": \"\\ud800\"}")
            .starts_with("unexpected failure: System.InvalidOperationException"));
    }

    #[test]
    fn power_up_entries_with_bad_values_are_dropped() {
        let s = Settings::competition()
            .with_overlay_text(
                r#"{"PowerUps": {"Types": {"Scavenger": {"RarityWeight": "x"},
                "Foo": {"RarityWeight": "y"}, "PowerPellet": "", "ChameleonCloak": {"Value": {"a": 1}}}}}"#,
            )
            .unwrap();
        let names: Vec<&str> = s.power_ups.types.iter().map(|(t, _)| t.name()).collect();
        assert_eq!(names, ["BigMooseJuice", "ChameleonCloak", "PowerPellet"]);
        assert_eq!(
            s.power_ups.types[..],
            Settings::competition().power_ups.types[..3]
        );
        // A key without children gives an all-zero entry (and a non-canonical name refuses).
        let err = Settings::competition()
            .with_overlay_text(r#"{"PowerUps": {"Types": {"Foo": 5}}}"#)
            .unwrap_err();
        assert!(err.0.ends_with("Invalid power up name: Foo"));
    }

    #[test]
    fn non_finite_doubles_round_trip_as_named_literals() {
        let mut s = Settings::competition();
        s.score_streak.max = f64::INFINITY;
        s.score_streak.multiplier_growth_factor = f64::NEG_INFINITY;
        s.power_ups.spawn_interval.std_dev = f64::NAN;
        let value = serde_json::to_value(&s).unwrap();
        assert_eq!(value["ScoreStreak"]["Max"], "Infinity");
        assert_eq!(value["ScoreStreak"]["MultiplierGrowthFactor"], "-Infinity");
        assert_eq!(value["PowerUps"]["SpawnInterval"]["StdDev"], "NaN");
        let back: Settings = serde_json::from_value(value).unwrap();
        assert_eq!(back.score_streak.max, f64::INFINITY);
        assert!(back.power_ups.spawn_interval.std_dev.is_nan());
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
