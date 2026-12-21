//! One lockstep game: the real engine (oracle) and the Rust port get the same commands, and the
//! complete internal state is compared after every tick.

use crate::drivers::Drivers;
use crate::oracle::Oracle;
use crate::util::{json_diff, repo_root, strict_eq, SplitMix};
use serde_json::{json, Value};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use zooscape::engine::dump::state_hash;
use zooscape::engine::game::{events, Game};
use zooscape::engine::settings::Settings;

/// Seconds without a line from the oracle before it is considered hung and killed.
const ORACLE_TIMEOUT_SECS: u64 = 120;

/// An explicit command list per tick (`zs-verify game --script FILE`):
/// `{"settings": {...overlay...}|null, "map": "<WorldMap>"|null, "seed": n,
///   "ticks": [[[animal, action], ...], ...]}`, optionally `"guids": ["...", ...]`.
#[derive(Debug)]
pub struct Script {
    pub path: PathBuf,
    pub settings: Option<Value>,
    pub map: Option<String>,
    pub seed: i32,
    pub guids: Option<Vec<String>>,
    pub ticks: Vec<Vec<(usize, u8)>>,
}

impl Script {
    pub fn load(path: &Path) -> Result<Script, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read script {}: {e}", path.display()))?;
        let mut value: Value = serde_json::from_str(&text)
            .map_err(|e| format!("script {} is not JSON: {e}", path.display()))?;
        // A repro file from runs/verify/failures carries its script in "script".
        if value["script"].is_object() {
            value = value["script"].take();
        }
        let bad = |what: &str| format!("script {}: {what}", path.display());
        let settings = match &value["settings"] {
            Value::Null => None,
            object @ Value::Object(_) => Some(object.clone()),
            _ => return Err(bad("\"settings\" must be an object or null")),
        };
        let map = match &value["map"] {
            Value::Null => None,
            Value::String(map) => Some(map.clone()),
            _ => return Err(bad("\"map\" must be a string or null")),
        };
        let seed = value["seed"]
            .as_i64()
            .and_then(|s| i32::try_from(s).ok())
            .ok_or_else(|| bad("\"seed\" must be a 32-bit integer"))?;
        let guids = match &value["guids"] {
            Value::Null => None,
            Value::Array(items) => Some(
                items
                    .iter()
                    .map(|g| g.as_str().map(str::to_string))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| bad("\"guids\" must be strings"))?,
            ),
            _ => return Err(bad("\"guids\" must be an array or null")),
        };
        let ticks = value["ticks"]
            .as_array()
            .ok_or_else(|| bad("\"ticks\" must be an array"))?
            .iter()
            .enumerate()
            .map(|(t, tick)| {
                tick.as_array()
                    .ok_or_else(|| bad(&format!("ticks[{t}] must be an array")))?
                    .iter()
                    .map(|command| {
                        let pair = command.as_array().filter(|p| p.len() == 2);
                        let animal = pair.and_then(|p| p[0].as_u64());
                        let action = pair.and_then(|p| p[1].as_u64());
                        match (animal, action) {
                            (Some(animal), Some(action @ 1..=5)) => {
                                Ok((animal as usize, action as u8))
                            }
                            _ => Err(bad(&format!(
                                "ticks[{t}]: {command} is not [animal, action 1..5]"
                            ))),
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Script {
            path: path.to_path_buf(),
            settings,
            map,
            seed,
            guids,
            ticks,
        })
    }
}

/// Where a game's commands come from.
#[derive(Clone, Debug)]
pub enum CommandSource {
    /// A driver spec (see [`Drivers::new`]).
    Driver(String),
    Script(Arc<Script>),
}

#[derive(Clone, Debug)]
pub struct GameJob {
    /// Name of the configuration this game belongs to (summary rows, failure file names).
    pub label: String,
    pub seed: i32,
    pub source: CommandSource,
    pub settings_file: Option<PathBuf>,
    pub map: Option<String>,
    pub max_ticks: Option<i32>,
    /// Register the animals under random GUIDs (varies the engine's animal enumeration order).
    pub random_guids: bool,
    /// `--search-cap N` for the oracle; the Rust game then runs `tick()` with `search_cap = N`
    /// (instead of replaying the draw counts) except in ticks where the real 10 ms timeout cut
    /// a search short.
    pub search_cap: Option<u32>,
    /// Write the Rust states as a replay (`docs/REPLAY_FORMAT.md`) into this directory.
    pub replay_dir: Option<PathBuf>,
    /// Write a compact golden trace (commands, draw caps, state hashes) into this directory.
    pub trace_dir: Option<PathBuf>,
    /// With `trace_dir`: store the full state every this many ticks (0 = never).
    pub trace_state_every: i32,
}

#[derive(Debug)]
pub enum Status {
    Ok,
    /// The two engines disagreed; the text is the report that was printed.
    Mismatch(String),
    /// The comparison could not be carried out (oracle died, bad output, ...).
    Error(String),
}

#[derive(Debug)]
pub struct GameOutcome {
    pub label: String,
    pub seed: i32,
    pub drivers: String,
    pub status: Status,
    /// Ticks whose state was compared and found equal.
    pub ticks: u64,
    pub commands: u64,
    pub enqueue_rejected: u64,
    /// Per [`events`] flag: number of ticks in which it was raised.
    pub event_ticks: [u64; 64],
    /// Spawn-cell searches (power-up and obstacle) and the largest draw count of one.
    pub searches: u64,
    pub max_search_draws: u32,
    /// Ticks run with `Game::tick()` under `--search-cap`, and ticks that still had to be
    /// replayed because the engine's wall-clock timeout ended a search before the cap.
    pub capped_ticks: u64,
    pub real_timeouts: u64,
    pub max_zookeepers: usize,
    pub animal_order: Vec<usize>,
    /// How the game ended (`None`: stopped before the end, e.g. a script ran out).
    pub ended: Option<&'static str>,
    /// Animals that never sent a command in the whole game.
    pub never_commanded: usize,
    pub wall: Duration,
}

/// The draw counts of this tick's spawn-cell searches: the lengths of the `r<spawn_cells>` runs
/// in the oracle's RNG log, in order.
pub fn parse_search_caps(rng_log: &str, spawn_cells: usize) -> Vec<u32> {
    let wanted = format!("r{spawn_cells}");
    rng_log
        .split_whitespace()
        .filter_map(|token| {
            let (kind, count) = match token.split_once('*') {
                Some((kind, count)) => (kind, count.parse().ok()?),
                None => (token, 1),
            };
            (kind == wanted).then_some(count)
        })
        .collect()
}

fn random_guids(rng: &mut SplitMix, count: usize) -> String {
    (0..count)
        .map(|_| {
            let (a, b) = (rng.next_u64(), rng.next_u64());
            format!(
                "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
                a >> 32,
                (a >> 16) & 0xffff,
                a & 0xffff,
                b >> 48,
                b & 0xffff_ffff_ffff
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

struct Failure {
    tick: i64,
    kind: &'static str,
    differences: Vec<(String, Value, Value)>,
}

/// Plays one game in lockstep. Never panics on oracle trouble; see [`Status`].
pub fn run_game(oracle_path: &Path, job: &GameJob) -> GameOutcome {
    let started = Instant::now();
    let mut outcome = GameOutcome {
        label: job.label.clone(),
        seed: job.seed,
        drivers: match &job.source {
            CommandSource::Driver(spec) => spec.clone(),
            CommandSource::Script(script) => format!("script {}", script.path.display()),
        },
        status: Status::Ok,
        ticks: 0,
        commands: 0,
        enqueue_rejected: 0,
        event_ticks: [0; 64],
        searches: 0,
        max_search_draws: 0,
        capped_ticks: 0,
        real_timeouts: 0,
        max_zookeepers: 0,
        animal_order: Vec::new(),
        ended: None,
        never_commanded: 0,
        wall: Duration::ZERO,
    };
    if let Err(status) = play(oracle_path, job, &mut outcome) {
        outcome.status = status;
    }
    outcome.wall = started.elapsed();
    outcome
}

fn sanitize(text: &str) -> String {
    text.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_")
}

fn play(oracle_path: &Path, job: &GameJob, outcome: &mut GameOutcome) -> Result<(), Status> {
    let error = |message: String| Status::Error(message);
    let mut driver_rng = SplitMix::new(((job.seed as u32 as u64) << 20) ^ 0x00c0_ffee);

    let mut args: Vec<String> = vec!["game".into(), "--seed".into(), job.seed.to_string()];
    let mut settings_file = job.settings_file.clone();
    let mut map = job.map.clone();
    let mut guids = None;
    let mut temp_file = None;
    if let CommandSource::Script(script) = &job.source {
        if let Some(overlay) = &script.settings {
            let directory = repo_root().join("runs/verify/tmp");
            std::fs::create_dir_all(&directory)
                .map_err(|e| error(format!("cannot create {}: {e}", directory.display())))?;
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let path = directory.join(format!(
                "script_{}_{}.json",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::write(&path, overlay.to_string())
                .map_err(|e| error(format!("cannot write {}: {e}", path.display())))?;
            settings_file = Some(path.clone());
            temp_file = Some(path);
        }
        if script.map.is_some() {
            map = script.map.clone();
        }
        guids = script.guids.as_ref().map(|g| g.join(","));
    }
    if let Some(path) = &settings_file {
        args.push("--settings".into());
        args.push(path.display().to_string());
    }
    if let Some(map) = &map {
        args.push("--map".into());
        args.push(map.clone());
    }
    if let Some(max_ticks) = job.max_ticks {
        args.push("--max-ticks".into());
        args.push(max_ticks.to_string());
    }
    if let Some(cap) = job.search_cap {
        args.push("--search-cap".into());
        args.push(cap.to_string());
    }
    if guids.is_none() && job.random_guids {
        // The oracle wants exactly NumberOfBots GUIDs: the overlay's value, else the
        // competition's four.
        let bots = settings_file
            .as_ref()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|overlay| overlay["NumberOfBots"].as_u64())
            .unwrap_or(4) as usize;
        guids = Some(random_guids(&mut driver_rng, bots));
    }
    if let Some(guids) = guids {
        args.push("--guids".into());
        args.push(guids);
    }

    let mut oracle = Oracle::spawn(&oracle_path.to_path_buf(), &args)
        .map_err(|e| error(format!("cannot start the oracle: {e}")))?;

    // Watchdog: a hung oracle must not stall the whole run.
    let heartbeat = Arc::new(AtomicU64::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let watchdog = {
        let (heartbeat, finished) = (heartbeat.clone(), finished.clone());
        let killer = oracle.killer();
        let clock = Instant::now();
        std::thread::spawn(move || {
            while !finished.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(250));
                let idle = clock
                    .elapsed()
                    .as_secs()
                    .saturating_sub(heartbeat.load(Ordering::Relaxed));
                if idle > ORACLE_TIMEOUT_SECS {
                    killer.kill();
                    return;
                }
            }
        })
    };
    let clock = Instant::now();
    let beat = || heartbeat.store(clock.elapsed().as_secs(), Ordering::Relaxed);

    let result = lockstep(job, &mut oracle, outcome, &mut driver_rng, &beat);
    finished.store(true, Ordering::Relaxed);
    let result = match result {
        Ok(()) => match oracle.wait() {
            Ok(Some(0)) => Ok(()),
            code => Err(error(format!("oracle exit code {code:?} after the game"))),
        },
        Err(status) => {
            oracle.kill();
            Err(status)
        }
    };
    let _ = watchdog.join();
    if let Some(path) = temp_file {
        let _ = std::fs::remove_file(path);
    }
    result
}

/// Optional per-game output files.
struct Recorder {
    replay: Option<BufWriter<std::fs::File>>,
    trace: Option<BufWriter<std::fs::File>>,
    trace_state_every: i32,
}

impl Recorder {
    fn open(job: &GameJob) -> Result<Recorder, Status> {
        let name = format!("{}_seed{}", sanitize(&job.label), job.seed);
        let create = |directory: &Option<PathBuf>, suffix: &str| -> Result<_, Status> {
            let Some(directory) = directory else {
                return Ok(None);
            };
            std::fs::create_dir_all(directory).map_err(|e| {
                Status::Error(format!("cannot create {}: {e}", directory.display()))
            })?;
            let path = directory.join(format!("{name}{suffix}"));
            let file = std::fs::File::create(&path)
                .map_err(|e| Status::Error(format!("cannot create {}: {e}", path.display())))?;
            Ok(Some(BufWriter::new(file)))
        };
        Ok(Recorder {
            replay: create(&job.replay_dir, ".replay.jsonl")?,
            trace: create(&job.trace_dir, ".trace.jsonl")?,
            trace_state_every: job.trace_state_every,
        })
    }

    fn replay_line(&mut self, line: &Value) {
        if let Some(writer) = &mut self.replay {
            let _ = writeln!(writer, "{line}");
        }
    }

    fn trace_line(&mut self, line: &Value) {
        if let Some(writer) = &mut self.trace {
            let _ = writeln!(writer, "{line}");
        }
    }

    fn finish(&mut self) -> Result<(), Status> {
        for writer in [self.replay.as_mut(), self.trace.as_mut()].into_iter().flatten() {
            writer
                .flush()
                .map_err(|e| Status::Error(format!("writing a record file: {e}")))?;
        }
        Ok(())
    }
}

enum Commands {
    Drivers(Drivers),
    Script(Arc<Script>),
}

fn lockstep(
    job: &GameJob,
    oracle: &mut Oracle,
    outcome: &mut GameOutcome,
    driver_rng: &mut SplitMix,
    beat: &dyn Fn(),
) -> Result<(), Status> {
    let error = |message: String| Status::Error(message);
    let read = |oracle: &mut Oracle, what: &str| -> Result<Value, Status> {
        let line = oracle
            .read_line()
            .map_err(|e| error(format!("reading the oracle's {what} line: {e}")))?
            .ok_or_else(|| error(format!("the oracle closed its output before the {what} line")))?;
        serde_json::from_str(&line)
            .map_err(|e| error(format!("the oracle's {what} line is not JSON ({e}): {line:.300}")))
    };

    // ---- init ----
    let init = read(oracle, "init")?;
    beat();
    if init["type"] != "init" {
        return Err(error(format!("expected an init line, got type {}", init["type"])));
    }
    let mut settings: Settings = serde_json::from_value(init["settings"].clone())
        .map_err(|e| error(format!("cannot read the oracle's settings: {e}")))?;
    settings.animal_order = serde_json::from_value(init["engine_animal_order"].clone())
        .map_err(|e| error(format!("cannot read engine_animal_order: {e}")))?;
    outcome.animal_order = settings.animal_order.clone();
    let mut game = Game::try_new(&settings, job.seed)
        .map_err(|e| error(format!("the Rust engine rejects settings the oracle accepted: {e}")))?;
    if let Some(cap) = job.search_cap {
        game.search_cap = cap;
    }
    let spawn_cells = game.shared.spawn_cells.len();
    let animal_count = game.animals.len();

    let mut commands_source = match &job.source {
        CommandSource::Driver(spec) => {
            let drivers =
                Drivers::new(spec, animal_count, driver_rng.next_u64()).map_err(error)?;
            outcome.drivers = drivers.describe();
            Commands::Drivers(drivers)
        }
        CommandSource::Script(script) => {
            if let Some(bad) = script
                .ticks
                .iter()
                .flatten()
                .find(|(animal, _)| *animal >= animal_count)
            {
                return Err(error(format!(
                    "script command {bad:?}: the game has {animal_count} animals"
                )));
            }
            Commands::Script(script.clone())
        }
    };

    let mut recorder = Recorder::open(job)?;

    // History for the failure report: per tick the commands and the RNG log.
    let mut history: Vec<Value> = Vec::new();
    let mut previous_state = init["state"].clone();

    let rust_init = game.dump();
    let mut init_differences = json_diff(&init["state"], &rust_init, 12);
    if init["map"] != Value::String(game.map_string()) {
        init_differences.push((
            ".map".into(),
            init["map"].clone(),
            Value::String(game.map_string()),
        ));
    }
    if init["spawn_cells"] != json!(spawn_cells) {
        init_differences.push((
            ".spawn_cells".into(),
            init["spawn_cells"].clone(),
            json!(spawn_cells),
        ));
    }
    if !init_differences.is_empty() {
        let failure = Failure {
            tick: 0,
            kind: "initial state",
            differences: init_differences,
        };
        let _ = recorder.finish();
        return Err(report(job, outcome, &init, &failure, &history, &previous_state, &init["state"], &game));
    }
    recorder.replay_line(&json!({
        "type": "header",
        "seed": job.seed,
        "settings": init["settings"],
        "players": match &job.source {
            // describe() gives one space-free token per animal
            CommandSource::Driver(_) => outcome.drivers.split(' ').map(|d| json!({"name": d, "kind": "driver"})).collect::<Vec<_>>(),
            CommandSource::Script(_) => vec![json!({"name": "script", "kind": "script"}); animal_count],
        },
        "source": "rust",
    }));
    recorder.replay_line(&json!({"type": "tick", "state": rust_init}));
    let mut trace_header = json!({
        "type": "header",
        "label": job.label,
        "seed": job.seed,
        "settings": init["settings"],
        "engine_animal_order": init["engine_animal_order"],
        "drivers": outcome.drivers,
        "h": state_hash(&init["state"]),
    });
    if recorder.trace_state_every > 0 {
        trace_header["state"] = init["state"].clone();
    }
    recorder.trace_line(&trace_header);

    // ---- ticks ----
    let mut tick_index = 0usize;
    loop {
        outcome.max_zookeepers = outcome.max_zookeepers.max(game.zookeepers.len());
        let commands: Vec<(usize, u8)> = match &mut commands_source {
            Commands::Drivers(drivers) => drivers.commands(&game),
            Commands::Script(script) => match script.ticks.get(tick_index) {
                Some(commands) => commands.clone(),
                None => {
                    // The script is over before the game: stop here (EOF ends the oracle).
                    outcome.never_commanded =
                        game.animals.iter().filter(|a| a.first_cmd_seq.is_none()).count();
                    recorder.finish()?;
                    return Ok(());
                }
            },
        };
        tick_index += 1;
        let enqueued: Vec<i64> = commands
            .iter()
            .map(|&(animal, action)| game.enqueue(animal, action).map_or(-1, |n| n as i64))
            .collect();
        outcome.commands += commands.len() as u64;
        outcome.enqueue_rejected += enqueued.iter().filter(|&&n| n < 0).count() as u64;

        let wire = json!({ "cmds": commands });
        oracle
            .send_line(&wire.to_string())
            .map_err(|e| error(format!("writing commands to the oracle: {e}")))?;
        let line = read(oracle, "tick")?;
        beat();

        let rng_log = line["rng_log"].as_str().unwrap_or("");
        let caps = parse_search_caps(rng_log, spawn_cells);
        outcome.searches += caps.len() as u64;
        outcome.max_search_draws = outcome
            .max_search_draws
            .max(caps.iter().copied().max().unwrap_or(0));
        history.push(json!({ "cmds": commands, "caps": caps, "rng_log": rng_log }));

        // With --search-cap the Rust game runs on its own cap, unless the real timeout cut a
        // failed search short of the cap in the oracle (then the draw counts are replayed).
        let replay = match job.search_cap {
            None => true,
            Some(cap) => {
                let failed = line["failed_searches"].as_array().cloned().unwrap_or_default();
                let power_due = game.ticks_until_powerup <= 1;
                let obstacle_due = game.ticks_until_obstacle <= 1;
                let mut kinds = Vec::new();
                if power_due {
                    kinds.push("powerup");
                }
                if obstacle_due {
                    kinds.push("obstacle");
                }
                let cut_short = kinds.len() != caps.len()
                    || kinds.iter().zip(&caps).any(|(kind, &draws)| {
                        draws < cap.max(1) && failed.iter().any(|f| f == kind)
                    });
                if cut_short {
                    outcome.real_timeouts += 1;
                } else {
                    outcome.capped_ticks += 1;
                }
                cut_short
            }
        };
        let over = if replay {
            game.tick_replay(&caps)
        } else {
            game.tick()
        };
        let tick = game.tick as i64;
        for (bit, counter) in outcome.event_ticks.iter_mut().enumerate() {
            *counter += (game.events >> bit) & 1;
        }

        let rust_state = game.dump();
        let mut differences = json_diff(&line["state"], &rust_state, 12);
        let mut kind = "state";
        if differences.is_empty() {
            if !strict_eq(&line["enqueue"], &json!(enqueued)) {
                kind = "enqueue results";
                differences.push((".enqueue".into(), line["enqueue"].clone(), json!(enqueued)));
            }
            // Which searches gave up (the oracle sees the engine's log messages).
            let mut failed: Vec<&str> = Vec::new();
            if game.events & events::POWER_UP_SEARCH_FAILED != 0 {
                failed.push("powerup");
            }
            if game.events & events::OBSTACLE_SEARCH_FAILED != 0 {
                failed.push("obstacle");
            }
            if !strict_eq(&line["failed_searches"], &json!(failed)) {
                kind = "failed searches";
                differences.push((
                    ".failed_searches".into(),
                    line["failed_searches"].clone(),
                    json!(failed),
                ));
            }
            let oracle_over = match line["type"].as_str() {
                Some("end") => true,
                Some("tick") => false,
                other => return Err(error(format!("unexpected line type {other:?}"))),
            };
            if oracle_over != over {
                kind = "game over";
                differences.push((".game_over".into(), json!(oracle_over), json!(over)));
            } else if over {
                let ranking = json!(game.ranking());
                if !strict_eq(&line["ranking"], &ranking) {
                    kind = "final ranking";
                    differences.push((".ranking".into(), line["ranking"].clone(), ranking));
                }
                let winners = json!(game.ordered_winners());
                if !strict_eq(&line["winners"], &winners) {
                    kind = "ordered winners";
                    differences.push((".winners".into(), line["winners"].clone(), winners));
                }
            }
        }
        recorder.replay_line(&json!({"type": "tick", "state": rust_state}));
        if !differences.is_empty() {
            let failure = Failure {
                tick,
                kind,
                differences,
            };
            let _ = recorder.finish();
            return Err(report(job, outcome, &init, &failure, &history, &previous_state, &line["state"], &game));
        }
        outcome.ticks += 1;

        let mut entry = json!({ "t": tick, "c": commands, "h": state_hash(&line["state"]) });
        if !caps.is_empty() {
            entry["caps"] = json!(caps);
        }
        if enqueued.iter().any(|&n| n < 0) {
            entry["e"] = json!(enqueued);
        }
        if recorder.trace_state_every > 0 && tick % recorder.trace_state_every as i64 == 0 {
            entry["state"] = line["state"].clone();
        }
        if over {
            entry["ranking"] = line["ranking"].clone();
            entry["winners"] = line["winners"].clone();
            entry["end"] = json!(true);
        }
        recorder.trace_line(&entry);

        if over {
            outcome.ended = Some(if game.events & events::ENDED_NO_PELLETS != 0 {
                "no_pellets"
            } else {
                "max_ticks"
            });
            outcome.never_commanded =
                game.animals.iter().filter(|a| a.first_cmd_seq.is_none()).count();
            recorder.finish()?;
            return Ok(());
        }
        previous_state = line["state"].clone();
    }
}

/// Prints a mismatch and writes the repro file; returns the status to store.
#[allow(clippy::too_many_arguments)]
fn report(
    job: &GameJob,
    outcome: &GameOutcome,
    init: &Value,
    failure: &Failure,
    history: &[Value],
    previous_state: &Value,
    oracle_state: &Value,
    game: &Game,
) -> Status {
    let mut text = String::new();
    text.push_str(&format!(
        "MISMATCH [{}] seed {} tick {}: {}\n  drivers: {}\n",
        job.label, job.seed, failure.tick, failure.kind, outcome.drivers
    ));
    for (path, oracle, rust) in &failure.differences {
        text.push_str(&format!("  {path}\n      oracle: {oracle:.300}\n      rust:   {rust:.300}\n"));
    }
    let recent = history.len().saturating_sub(5);
    for (offset, entry) in history[recent..].iter().enumerate() {
        text.push_str(&format!(
            "  tick {} commands {} rng_log \"{}\"\n",
            recent + offset + 1,
            entry["cmds"],
            entry["rng_log"].as_str().unwrap_or("")
        ));
    }

    let directory = repo_root().join("runs/verify/failures");
    let file = directory.join(format!(
        "{}_seed{}_tick{}.json",
        sanitize(&job.label),
        job.seed,
        failure.tick
    ));
    // Everything needed to replay the game as a script (settings overlay = the full effective
    // settings, commands per tick) plus both states at the failing tick.
    let script_ticks: Vec<&Value> = history.iter().map(|entry| &entry["cmds"]).collect();
    let repro = json!({
        "label": job.label,
        "seed": job.seed,
        "source": outcome.drivers,
        "settings_file": job.settings_file,
        "map": job.map,
        "max_ticks": job.max_ticks,
        "search_cap": job.search_cap,
        "tick": failure.tick,
        "kind": failure.kind,
        "differences": failure.differences.iter().map(|(path, oracle, rust)| {
            json!({"path": path, "oracle": oracle, "rust": rust})
        }).collect::<Vec<_>>(),
        "engine_animal_order": init["engine_animal_order"],
        "guids": init["guids"],
        "script": {
            "settings": init["settings"],
            "map": Value::Null,
            "seed": job.seed,
            "guids": init["guids"],
            "ticks": script_ticks,
        },
        "history": history,
        "previous_oracle_state": previous_state,
        "oracle_state": oracle_state,
        "rust_state": game.dump(),
    });
    match std::fs::create_dir_all(&directory)
        .and_then(|()| std::fs::write(&file, format!("{repro:#}\n")))
    {
        Ok(()) => text.push_str(&format!("  repro: {}\n", file.display())),
        Err(e) => text.push_str(&format!("  (could not write {}: {e})\n", file.display())),
    }
    eprint!("{text}");
    Status::Mismatch(text)
}
