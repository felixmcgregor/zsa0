//! Baseline in-process bots and the registry that builds bots from spec strings.
//!
//! Built-in bots (all use only the [`Observation`](crate::obs::Observation) and the
//! [`BotContext`](crate::bot::BotContext), never the true engine state):
//!
//! | name     | what it does |
//! |----------|--------------|
//! | `random` | a uniformly random legal direction every tick |
//! | `greedy` | BFS (wrapping through the map edges) to the nearest pellet / power pellet / power-up, uses a held power-up at once, never steps next to a zookeeper |
//! | `refbot` | exact port of the engine's `ReferenceBot` (`EC2025/ReferenceBot`), including its `static Random(21)` |
//! | `idle`   | never sends a command |
//! | `slow`   | another builtin with an artificial delay (for timing tests) |
//!
//! A spec is `<name>[:key=value,...]`, optionally prefixed with `builtin:`, e.g.
//! `builtin:slow:ms=300,base=greedy`.

pub mod greedy;
pub mod grid;
pub mod random;
pub mod refbot;
pub mod simple;

use crate::bot::Bot;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Arguments a bot factory gets: the spec's `key=value` parameters and a seed that is unique per
/// game and seat (reproducible: derived from the game seed, the seat and the spec).
#[derive(Clone, Debug, Default)]
pub struct BotArgs {
    /// The builtin name (without parameters).
    pub name: String,
    pub params: BTreeMap<String, String>,
    pub seed: u64,
}

impl BotArgs {
    pub fn new(name: &str, seed: u64) -> BotArgs {
        BotArgs {
            name: name.to_string(),
            params: BTreeMap::new(),
            seed,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.params.get(key).map(String::as_str)
    }

    pub fn get_u64(&self, key: &str, default: u64) -> Result<u64, String> {
        match self.params.get(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("{}: '{key}={v}' is not a non-negative integer", self.name)),
        }
    }

    pub fn get_i64(&self, key: &str, default: i64) -> Result<i64, String> {
        match self.params.get(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("{}: '{key}={v}' is not an integer", self.name)),
        }
    }

    pub fn get_f64(&self, key: &str, default: f64) -> Result<f64, String> {
        match self.params.get(key) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| format!("{}: '{key}={v}' is not a number", self.name)),
        }
    }

    pub fn get_bool(&self, key: &str, default: bool) -> Result<bool, String> {
        match self.params.get(key).map(String::as_str) {
            None => Ok(default),
            Some("1" | "true" | "yes" | "on") => Ok(true),
            Some("0" | "false" | "no" | "off") => Ok(false),
            Some(v) => Err(format!("{}: '{key}={v}' is not a boolean", self.name)),
        }
    }

    /// The seed: the `seed` parameter if given, else the per-game/seat one.
    pub fn seed(&self) -> Result<u64, String> {
        self.get_u64("seed", self.seed)
    }

    /// Errors out on parameters outside `allowed` (`seed` is always allowed).
    pub fn only(&self, allowed: &[&str]) -> Result<(), String> {
        for key in self.params.keys() {
            if key != "seed" && !allowed.contains(&key.as_str()) {
                return Err(format!(
                    "{}: unknown parameter '{key}' (known: {})",
                    self.name,
                    if allowed.is_empty() {
                        "none".to_string()
                    } else {
                        allowed.join(", ")
                    }
                ));
            }
        }
        Ok(())
    }
}

/// Splits `name[:k=v,k=v]` (an optional `builtin:` prefix is removed) into name and parameters.
pub fn parse_builtin_spec(spec: &str) -> Result<(String, BTreeMap<String, String>), String> {
    let spec = spec.strip_prefix("builtin:").unwrap_or(spec);
    let (name, rest) = match spec.split_once(':') {
        Some((name, rest)) => (name, Some(rest)),
        None => (spec, None),
    };
    if name.is_empty() {
        return Err(format!("'{spec}': empty bot name"));
    }
    let mut params = BTreeMap::new();
    if let Some(rest) = rest {
        for item in rest.split(',').filter(|s| !s.is_empty()) {
            let Some((k, v)) = item.split_once('=') else {
                return Err(format!("'{spec}': parameter '{item}' is not key=value"));
            };
            if params.insert(k.trim().to_string(), v.trim().to_string()).is_some() {
                return Err(format!("'{spec}': parameter '{k}' given twice"));
            }
        }
    }
    Ok((name.to_string(), params))
}

/// Builds a bot from its [`BotArgs`].
pub type Factory = Arc<dyn Fn(&BotArgs) -> Result<Box<dyn Bot>, String> + Send + Sync>;

#[derive(Clone)]
struct Entry {
    help: String,
    factory: Factory,
}

/// Maps builtin names to bot factories. Other crates extend it with their own bots and pass it
/// to [`crate::arena::run`] / [`crate::stdio::cli_main`].
#[derive(Clone, Default)]
pub struct Registry {
    entries: BTreeMap<String, Entry>,
}

impl Registry {
    /// A registry without any bots.
    pub fn empty() -> Registry {
        Registry::default()
    }

    /// The baseline bots of this crate (see the module docs).
    pub fn with_builtins() -> Registry {
        let mut r = Registry::empty();
        r.register(
            "random",
            "uniformly random legal direction every tick [seed=N]",
            |a| {
                a.only(&[])?;
                Ok(Box::new(random::RandomBot::new(a.seed()?)))
            },
        );
        r.register(
            "greedy",
            "BFS (with wrap) to the nearest pellet/power-up, uses held power-ups, avoids zookeepers [avoid=1 items=true]",
            |a| {
                a.only(&["avoid", "items"])?;
                Ok(Box::new(greedy::Greedy::new(
                    a.get_i64("avoid", 1)? as i32,
                    a.get_bool("items", true)?,
                )))
            },
        );
        r.register(
            "refbot",
            "exact port of EC2025/ReferenceBot (static Random(21), content-weighted A*)",
            |a| {
                a.only(&[])?;
                Ok(Box::new(refbot::RefBot::new()))
            },
        );
        r.register("idle", "never sends a command", |a| {
            a.only(&[])?;
            Ok(Box::new(simple::Idle))
        });
        r.register(
            "slow",
            "another builtin with an artificial delay: ms=N on every state, first_ms=N on the first one, jitter=N (uniform extra), base=greedy|random|refbot|idle",
            |a| {
                a.only(&["ms", "first_ms", "jitter", "base"])?;
                let base_name = a.get_str("base").unwrap_or("greedy");
                let base: Box<dyn Bot> = match base_name {
                    "greedy" => Box::new(greedy::Greedy::new(1, true)),
                    "random" => Box::new(random::RandomBot::new(a.seed()?)),
                    "refbot" => Box::new(refbot::RefBot::new()),
                    "idle" => Box::new(simple::Idle),
                    other => return Err(format!("slow: unknown base '{other}'")),
                };
                Ok(Box::new(simple::Slow::new(
                    base,
                    a.get_u64("ms", 0)?,
                    a.get_u64("first_ms", 0)?,
                    a.get_u64("jitter", 0)?,
                    a.seed()?,
                )))
            },
        );
        r
    }

    /// Adds (or replaces) a bot.
    pub fn register<F>(&mut self, name: &str, help: &str, factory: F)
    where
        F: Fn(&BotArgs) -> Result<Box<dyn Bot>, String> + Send + Sync + 'static,
    {
        self.entries.insert(
            name.to_string(),
            Entry {
                help: help.to_string(),
                factory: Arc::new(factory),
            },
        );
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// `(name, help)` of every bot, sorted by name.
    pub fn list(&self) -> Vec<(String, String)> {
        self.entries
            .iter()
            .map(|(k, e)| (k.clone(), e.help.clone()))
            .collect()
    }

    /// Builds the bot named in `args.name`.
    pub fn make(&self, args: &BotArgs) -> Result<Box<dyn Bot>, String> {
        match self.entries.get(&args.name) {
            Some(entry) => (entry.factory)(args),
            None => Err(format!(
                "unknown builtin bot '{}' (known: {})",
                args.name,
                self.entries.keys().cloned().collect::<Vec<_>>().join(", ")
            )),
        }
    }

    /// Builds a bot from a spec string `[builtin:]name[:k=v,...]` with the given default seed.
    pub fn make_spec(&self, spec: &str, seed: u64) -> Result<Box<dyn Bot>, String> {
        let (name, params) = parse_builtin_spec(spec)?;
        self.make(&BotArgs { name, params, seed })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_parsing() {
        let (n, p) = parse_builtin_spec("builtin:slow:ms=300,base=random").unwrap();
        assert_eq!(n, "slow");
        assert_eq!(p.get("ms").unwrap(), "300");
        assert_eq!(p.get("base").unwrap(), "random");
        let (n, p) = parse_builtin_spec("greedy").unwrap();
        assert_eq!(n, "greedy");
        assert!(p.is_empty());
        assert!(parse_builtin_spec("greedy:x").is_err());
        assert!(parse_builtin_spec("builtin:").is_err());
    }

    #[test]
    fn registry_builds_builtins_and_rejects_unknown_params() {
        let r = Registry::with_builtins();
        for name in ["random", "greedy", "refbot", "idle", "slow:ms=1"] {
            r.make_spec(name, 1).unwrap();
        }
        assert!(r.make_spec("greedy:bogus=1", 1).is_err());
        assert!(r.make_spec("nosuchbot", 1).is_err());
    }
}
