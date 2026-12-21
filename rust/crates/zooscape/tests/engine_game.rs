//! The Rust engine against recorded lockstep traces of the real C# engine, plus determinism and
//! clone-isolation checks. Needs no dotnet.
//!
//! `tests/golden/lockstep/*.trace.jsonl` were written by
//! `zs-verify game ... --trace DIR --trace-states K` while the oracle and the Rust engine agreed
//! on every tick: a header (settings, engine animal order, hash of the initial state), then per
//! tick the commands in arrival order (`c`), the draw counts of the spawn-cell searches the real
//! engine made (`caps`, only when non-empty), the enqueue results (`e`, only when one was
//! rejected), the FNV-1a hash of the full state (`h`), now and then the full state (`state`),
//! and on the last tick the ranking and winners.

use serde_json::Value;
use std::path::{Path, PathBuf};
use zooscape::engine::dump::state_hash;
use zooscape::engine::game::{cell, Game};
use zooscape::engine::settings::Settings;

struct Trace {
    name: String,
    settings: Settings,
    seed: i32,
    init_hash: String,
    init_state: Option<Value>,
    ticks: Vec<TraceTick>,
}

struct TraceTick {
    tick: i32,
    commands: Vec<(usize, u8)>,
    caps: Vec<u32>,
    enqueue: Option<Vec<i64>>,
    hash: String,
    state: Option<Value>,
    end: Option<(Value, Value)>,
}

fn trace_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/lockstep")
}

fn load_traces() -> Vec<Trace> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(trace_dir())
        .expect("tests/golden/lockstep exists")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(".trace.jsonl"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no traces in {}", trace_dir().display());
    paths.iter().map(|path| load_trace(path)).collect()
}

fn load_trace(path: &Path) -> Trace {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Value = serde_json::from_str(lines.next().expect("header")).unwrap();
    assert_eq!(header["type"], "header");
    let mut settings: Settings = serde_json::from_value(header["settings"].clone()).unwrap();
    settings.animal_order = serde_json::from_value(header["engine_animal_order"].clone()).unwrap();
    let ticks = lines
        .map(|line| {
            let v: Value = serde_json::from_str(line).unwrap();
            TraceTick {
                tick: v["t"].as_i64().unwrap() as i32,
                commands: v["c"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| (c[0].as_u64().unwrap() as usize, c[1].as_u64().unwrap() as u8))
                    .collect(),
                caps: v["caps"]
                    .as_array()
                    .map(|caps| caps.iter().map(|c| c.as_u64().unwrap() as u32).collect())
                    .unwrap_or_default(),
                enqueue: v["e"]
                    .as_array()
                    .map(|e| e.iter().map(|n| n.as_i64().unwrap()).collect()),
                hash: v["h"].as_str().unwrap().to_string(),
                state: v.get("state").cloned(),
                end: v
                    .get("end")
                    .map(|_| (v["ranking"].clone(), v["winners"].clone())),
            }
        })
        .collect();
    Trace {
        name: path.file_name().unwrap().to_string_lossy().to_string(),
        settings,
        seed: header["seed"].as_i64().unwrap() as i32,
        init_hash: header["h"].as_str().unwrap().to_string(),
        init_state: header.get("state").cloned(),
        ticks,
    }
}

/// `==` plus: integers never equal floats, floats compare by bit pattern.
fn strict_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(l), Value::Number(r)) => match (l.is_f64(), r.is_f64()) {
            (true, true) => l.as_f64().map(f64::to_bits) == r.as_f64().map(f64::to_bits),
            (false, false) => l.as_i64() == r.as_i64() && l.as_u64() == r.as_u64(),
            _ => false,
        },
        (Value::Array(l), Value::Array(r)) => {
            l.len() == r.len() && l.iter().zip(r).all(|(a, b)| strict_eq(a, b))
        }
        (Value::Object(l), Value::Object(r)) => {
            l.len() == r.len() && l.iter().all(|(k, a)| r.get(k).is_some_and(|b| strict_eq(a, b)))
        }
        _ => left == right,
    }
}

fn enqueue_all(game: &mut Game, commands: &[(usize, u8)]) -> Vec<i64> {
    commands
        .iter()
        .map(|&(animal, action)| game.enqueue(animal, action).map_or(-1, |n| n as i64))
        .collect()
}

/// Plays `trace` on `game` (which must be at the trace's initial state) and checks every tick.
fn check_trace(trace: &Trace, mut game: Game) {
    let name = &trace.name;
    for step in &trace.ticks {
        assert!(!game.game_over, "{name}: game over before tick {}", step.tick);
        let enqueued = enqueue_all(&mut game, &step.commands);
        match &step.enqueue {
            Some(expected) => assert_eq!(&enqueued, expected, "{name}: enqueue at tick {}", step.tick),
            None => assert!(enqueued.iter().all(|&n| n >= 0), "{name}: rejected at tick {}", step.tick),
        }
        let over = game.tick_replay(&step.caps);
        assert_eq!(game.tick, step.tick, "{name}");
        let dump = game.dump();
        if let Some(state) = &step.state {
            assert!(strict_eq(state, &dump), "{name}: state differs at tick {}", step.tick);
        }
        assert_eq!(state_hash(&dump), step.hash, "{name}: state hash differs at tick {}", step.tick);
        match &step.end {
            Some((ranking, winners)) => {
                assert!(over, "{name}: the trace ends the game at tick {}", step.tick);
                assert!(strict_eq(ranking, &serde_json::json!(game.ranking())), "{name}: ranking");
                assert!(
                    strict_eq(winners, &serde_json::json!(game.ordered_winners())),
                    "{name}: winners"
                );
            }
            None => assert!(!over, "{name}: game over at tick {}", step.tick),
        }
    }
}

#[test]
fn golden_lockstep_traces_replay_exactly() {
    let traces = load_traces();
    let mut ticks = 0;
    for trace in &traces {
        let game = Game::try_new(&trace.settings, trace.seed).unwrap();
        let dump = game.dump();
        if let Some(state) = &trace.init_state {
            assert!(strict_eq(state, &dump), "{}: initial state", trace.name);
        }
        assert_eq!(state_hash(&dump), trace.init_hash, "{}: initial state hash", trace.name);
        check_trace(trace, game);
        ticks += trace.ticks.len();
    }
    eprintln!("{} traces, {ticks} ticks replayed", traces.len());
}

#[test]
fn games_are_deterministic() {
    for trace in load_traces().iter().take(3) {
        let run = || {
            let mut game = Game::new(&trace.settings, trace.seed);
            let mut hashes = Vec::new();
            for step in &trace.ticks {
                enqueue_all(&mut game, &step.commands);
                game.tick_replay(&step.caps);
                hashes.push(state_hash(&game.dump()));
            }
            hashes
        };
        assert_eq!(run(), run(), "{}", trace.name);
    }
}

/// Clones must not share mutable state: advancing a clone with other commands leaves the
/// original exactly on its recorded path, and a clone given the recorded commands follows it too.
#[test]
fn clones_are_isolated() {
    let traces = load_traces();
    for trace in &traces {
        let mut game = Game::new(&trace.settings, trace.seed);
        // A scratch game on a different map, overwritten with clone_from below.
        let other = traces.iter().find(|t| t.settings.world_map != trace.settings.world_map);
        let mut scratch = other.map_or_else(|| game.clone(), |t| Game::new(&t.settings, t.seed + 1));
        let every = (trace.ticks.len() / 6).max(1);
        for (k, step) in trace.ticks.iter().enumerate() {
            if k % every == every / 2 {
                // A diverging future for a clone.
                let mut fork = game.clone();
                for t in 0..40 {
                    for animal in 0..fork.animals.len() {
                        fork.enqueue(animal, 1 + ((t + animal + k) % 5) as u8);
                    }
                    if fork.tick() {
                        break;
                    }
                }
                // The same future through clone() and clone_from().
                let mut same = game.clone();
                scratch.clone_from(&game);
                assert_eq!(state_hash(&scratch.dump()), state_hash(&game.dump()), "{}", trace.name);
                for later in trace.ticks[k..].iter().take(30) {
                    for g in [&mut same, &mut scratch] {
                        enqueue_all(g, &later.commands);
                        g.tick_replay(&later.caps);
                        assert_eq!(state_hash(&g.dump()), later.hash, "{}: fork at {k}", trace.name);
                    }
                }
            }
            enqueue_all(&mut game, &step.commands);
            game.tick_replay(&step.caps);
            assert_eq!(state_hash(&game.dump()), step.hash, "{}: original at tick {}", trace.name, step.tick);
        }
    }
}

/// The search's two box checks (blocker list, prefix sums) against the literal C# predicates,
/// for every spawn cell of many states along the traces.
#[test]
fn spawn_predicates_match_the_literal_ones() {
    let mut states = 0;
    for trace in load_traces() {
        let mut game = Game::new(&trace.settings, trace.seed);
        for (k, step) in trace.ticks.iter().enumerate() {
            if k % 37 == 0 {
                states += 1;
                for obstacle in [false, true] {
                    let literal: Vec<usize> = game
                        .shared
                        .spawn_cells
                        .iter()
                        .map(|&i| i as usize)
                        .filter(|&i| {
                            let (x, y) = game.shared.coords(i);
                            if obstacle {
                                game.is_valid_obstacle_spawn_point_literal(x, y)
                            } else {
                                game.is_valid_power_up_spawn_point_literal(x, y)
                            }
                        })
                        .collect();
                    for prefix in [false, true] {
                        assert_eq!(
                            game.valid_spawn_cells_with(obstacle, prefix),
                            literal,
                            "{} tick {}: obstacle {obstacle} prefix {prefix}",
                            trace.name,
                            game.tick
                        );
                    }
                }
            }
            enqueue_all(&mut game, &step.commands);
            game.tick_replay(&step.caps);
        }
    }
    assert!(states > 50);
}

/// The memoised zookeeper step equals a fresh A* run, for every pair of walkable cells of a
/// small map, queried twice (the second answer comes from the memo).
#[test]
fn zookeeper_step_memo_matches_astar() {
    let mut settings = Settings::competition();
    settings.world_map = "generate:21|2|0.5|0.5".into();
    let game = Game::new(&settings, 7);
    let shared = &game.shared;
    let walkable: Vec<(i32, i32)> = (0..shared.width * shared.height)
        .map(|i| shared.coords(i as usize))
        .filter(|&(x, y)| shared.traversable[shared.index(x, y)])
        .collect();
    let pairs: Vec<((i32, i32), (i32, i32))> = walkable
        .iter()
        .step_by(2)
        .flat_map(|&from| walkable.iter().step_by(5).map(move |&to| (from, to)))
        .collect();
    let expected: Vec<Option<u8>> =
        pairs.iter().map(|&(from, to)| shared.zookeeper_step_uncached(from, to)).collect();
    assert!(expected.iter().any(|s| s.is_some()));
    for round in 0..2 {
        for (&(from, to), &step) in pairs.iter().zip(&expected) {
            assert_eq!(shared.zookeeper_step(from, to), step, "round {round}: {from:?} -> {to:?}");
        }
    }
    // Cages are not walkable for zookeepers: no path to an animal at home.
    for &from in walkable.iter().step_by(17) {
        for &spawn in &shared.animal_spawns {
            assert_eq!(shared.zookeeper_step(from, spawn), None);
        }
    }
}

#[test]
fn enqueue_rules() {
    let mut game = Game::new(&Settings::competition(), 3);
    assert_eq!(game.enqueue(0, 0), None, "undefined action");
    assert_eq!(game.enqueue(0, 6), None, "undefined action");
    assert_eq!(game.enqueue(9, 1), None, "unknown animal");
    assert!(game.animals[0].first_cmd_seq.is_none(), "dropped commands leave no trace");
    // CommandQueueSize 10: the queue takes 11 commands ("Count > max").
    for n in 1..=11 {
        assert_eq!(game.enqueue(0, 4), Some(n));
    }
    assert_eq!(game.enqueue(0, 4), None);
    assert_eq!(game.animals[0].queue.len(), 11);
    assert!(game.animals[0].first_cmd_seq.is_some());
}

#[test]
fn ticks_after_the_end_do_nothing() {
    let mut settings = Settings::competition();
    settings.max_ticks = 3;
    let mut game = Game::new(&settings, 11);
    assert!(!game.tick());
    assert!(!game.tick());
    assert!(game.tick());
    let dump = game.dump();
    assert!(game.tick());
    assert!(strict_eq(&dump, &game.dump()));
    assert_eq!(game.tick, 3);
}

#[test]
fn pellet_count_is_kept_incrementally() {
    for trace in load_traces().iter().take(4) {
        let mut game = Game::new(&trace.settings, trace.seed);
        for step in &trace.ticks {
            enqueue_all(&mut game, &step.commands);
            game.tick_replay(&step.caps);
            let counted = game.cells.iter().filter(|&&c| c == cell::PELLET).count() as u32;
            assert_eq!(game.pellet_count, counted, "{} tick {}", trace.name, game.tick);
        }
    }
}
