//! Training-data generation: AlphaZero self-play and teacher games (behaviour cloning).
//!
//! # Self-play
//!
//! Every tick of a game, **one** decoupled search ([`crate::search`]) runs from the true state
//! (with a fresh RNG: the engine's RNG is never used for planning) for all network-controlled
//! seats at once, which gives four improved policies per search. Each animal plays a move
//! sampled from its root visits (temperature `temperature` for the first `temperature_ticks`
//! ticks, then `temperature_late`), sent through [`crate::search::command_for`] ("continue" is
//! sent as nothing, as at play time). Commands of all seats are enqueued in random order before
//! the tick, like the arena's `--timing fixed`.
//!
//! * Playout-cap randomisation (KataGo): with probability `full_prob` a full search (`sims`,
//!   Dirichlet noise at the roots); otherwise a fast one (`fast_sims`, no noise). Only full
//!   searches give policy targets; fast-search ticks may still be recorded with
//!   `fast_record_prob` for value/aux targets (`policy_weight = 0`).
//! * The policy target of a full search is its root visits after **policy-target pruning**
//!   ([`policy_target`], [`RootStats::pruned_visits`]): the visits the root noise bought are
//!   removed with the un-noised PUCT bound, so the noise explores without being learned.
//!   Measured on the smoke net (`tests/review_ml_parity.rs::policy_target_composition`, 392
//!   positions, 32 simulations): unpruned, the noise moved the targets by total variation
//!   0.129 while the search itself moved them 0.039 from the prior, and 8.6% of the target mass
//!   sat on actions the net gives < 5% (0.33% without noise). Pruned: 0.030 and 0.85%. At 64
//!   simulations: 0.103 -> 0.024 (search 0.028), 7.0% -> 0.88% (0.56%). The moves themselves
//!   are still sampled from the raw (noised) visits.
//! * The **inputs** of a recorded sample are computed from that animal's own [`Tracker`] fed
//!   with the observations it would get, exactly as at play time; only the search root uses the
//!   true state. That is an approximation (the search knows zookeeper targets, streaks and spawn
//!   timers that the bot must estimate) chosen because one shared root is what makes four
//!   targets per search possible; the tracker's estimates of those are good (see
//!   `runs/reports/tracker.json`) and the network never sees the truth.
//! * Opponent mixture: each seat is, with probability `opponent_prob`, given to a bot from
//!   `opponents` (any registry or `stdio:` spec). Those seats are not recorded; inside the
//!   search they follow the cheap greedy policy ([`crate::evaluator::greedy_action`]).
//!
//! # Teacher mode
//!
//! With `teacher` set every seat is played by that bot spec and every seat is recorded: the
//! policy target is the teacher's action as a one-hot (a command of `null` is mapped to
//! "continue the current direction"; samples whose action is unknown or illegal get
//! `policy_weight = 0`). Value and aux targets come from the teacher games.
//!
//! # Targets
//!
//! At the end of the game every recorded sample gets its animal's final place (engine ranking:
//! score, then the engine's tie order) and the aux targets: `symlog(gain / 500) / 5` of its
//! score gain over the next 20 and 100 ticks (clipped at the end of the game) and whether it is
//! captured within the next 20 ticks, and the discounted points still to come ([`returns`]), which
//! the search uses as its leaf value (`search`, "Points").

use std::fs::OpenOptions;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{action, Game};
use zooscape::engine::settings::Settings;
use zsbots::arena::PlayerSpec;
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::{BotArgs, Registry};
use zsbots::external::{ExternalBot, ExternalOptions};
use zsbots::obs::{animal_guid, Observation};
use zsbots::rng::{hash_str, Rng64};
use zstracker::Tracker;

use crate::evaluator::NetEvaluator;
use crate::features::{legal_mask, scalar_layout, symlog, Encoder, N_ACTIONS, N_SCALARS, USE};
use crate::net::{Net, N_AUX};
use crate::search::{command_for, Evaluator, RootStats, Search, SearchConfig, GAMMA, POINTS};
use crate::shard::{Samples, SHARD_FORMAT, SOURCE_SELFPLAY, SOURCE_TEACHER};

/// The policy target recorded for a searched root: the pruned visit distribution
/// ([`RootStats::pruned_visits`]) when the root priors were noised, the raw visit distribution
/// otherwise.
pub fn policy_target(root: &RootStats, noised: bool, c_puct: f32) -> [f32; N_ACTIONS] {
    if noised {
        root.pruned_policy(c_puct)
    } else {
        root.policy()
    }
}

/// The points return of every tick `t` of a score history: `sum_k GAMMA^k (score[t + k + 1] -
/// score[t + k]) / POINTS` to the end of the game (a capture counts as the 10 % it costs).
pub fn returns(scores: &[i64]) -> Vec<f32> {
    let mut out = vec![0.0f32; scores.len()];
    let mut ret = 0.0f64;
    for t in (0..scores.len().saturating_sub(1)).rev() {
        ret = (scores[t + 1] - scores[t]) as f64 / POINTS + GAMMA * ret;
        out[t] = ret as f32;
    }
    out
}

/// Generator configuration (`zs-az-selfplay --config FILE.json`; field names match
/// `zsa0.az.config.SelfPlayConfig`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct GenConfig {
    pub games: usize,
    /// Index of the first game (map seed = `seed_base + index`).
    pub first_game: usize,
    pub threads: usize,
    pub seed_base: i64,
    /// Network for self-play (required unless `teacher` is set).
    pub model: Option<String>,
    /// Teacher mode: every seat is this bot, every seat is recorded.
    pub teacher: Option<String>,
    /// Teacher mode: directory of command logs (`g000123.cmds.json`, written next to the shards of
    /// every teacher game). A game whose log is there is played back instead of asking the bots:
    /// the engine is deterministic given the seed and the commands, so the samples can be rebuilt
    /// (new features, other targets) without paying for a slow teacher again.
    pub replay_dir: Option<String>,
    /// Crop radius of the recorded features in teacher mode (self-play uses the model's).
    pub radius: usize,
    /// Self-play: chance that an animal's full-search tick is recorded. Teacher: per tick.
    pub record_prob: f64,
    /// Self-play: chance that an animal's fast-search tick is recorded (value/aux only).
    pub fast_record_prob: f64,
    pub sims: usize,
    pub fast_sims: usize,
    pub full_prob: f64,
    pub c_puct: f32,
    pub fpu: f32,
    pub fpu_visits: f32,
    pub dirichlet_alpha: f32,
    pub dirichlet_frac: f32,
    pub max_depth: usize,
    /// Weights of points and placement in the search (`search`, "Points").
    pub points_w: f32,
    pub place_w: f32,
    pub prior_temp: f32,
    pub temperature: f32,
    pub temperature_late: f32,
    pub temperature_ticks: i32,
    pub max_ticks: Option<i32>,
    pub opponents: Vec<String>,
    pub opponent_prob: f64,
    /// Think budget handed to opponent/teacher bots.
    pub budget_ms: u64,
}

impl Default for GenConfig {
    fn default() -> Self {
        GenConfig {
            games: 8,
            first_game: 0,
            threads: 4,
            seed_base: 1_000_000,
            model: None,
            teacher: None,
            replay_dir: None,
            radius: 5,
            record_prob: 1.0,
            fast_record_prob: 0.0,
            sims: 64,
            fast_sims: 16,
            full_prob: 0.25,
            c_puct: 1.5,
            fpu: 0.2,
            fpu_visits: 1.0,
            dirichlet_alpha: 0.5,
            dirichlet_frac: 0.25,
            max_depth: 64,
            points_w: 0.0,
            place_w: 1.0,
            prior_temp: 1.0,
            temperature: 1.0,
            temperature_late: 0.3,
            temperature_ticks: 50,
            max_ticks: None,
            opponents: Vec::new(),
            opponent_prob: 0.0,
            budget_ms: 150,
        }
    }
}

/// Builds a bot from a `builtin:` or `stdio:` spec.
pub fn make_bot(registry: &Registry, spec: &str, seed: u64) -> Result<Box<dyn Bot>, String> {
    match PlayerSpec::parse(spec)? {
        PlayerSpec::Builtin { name, params } => registry.make(&BotArgs { name, params, seed }),
        PlayerSpec::Stdio { label, command } => Ok(Box::new(ExternalBot::new(&label, &command, ExternalOptions::default()))),
    }
}

/// The network action a teacher's command amounts to (`None`: unknown).
pub fn teacher_action(game: &Game, i: usize, cmd: Option<u8>) -> Option<usize> {
    let a = &game.animals[i];
    let act = match cmd {
        Some(action::USE_ITEM) => return Some(USE),
        Some(d @ 1..=4) => d,
        Some(_) => return None,
        None => match a.queue.back().or(a.last_cmd.as_ref()).map(|c| c.action) {
            Some(d @ 1..=4) => d,
            // Nothing (or UseItem) repeated: the animal keeps its direction.
            Some(_) if (1..=4).contains(&a.dir) => a.dir as u8,
            _ => return None,
        },
    };
    Some(act as usize - 1)
}

/// What a finished game produced.
#[derive(Clone, Debug, Serialize)]
pub struct GameSummary {
    pub index: usize,
    pub seed: i32,
    pub ticks: i32,
    pub seats: Vec<String>,
    pub scores: Vec<i64>,
    /// Final place of each seat (0 = first).
    pub places: Vec<usize>,
    pub samples: usize,
    pub policy_samples: usize,
    pub searches: usize,
    pub sims: usize,
    pub evals: usize,
    pub mean_depth: f64,
    pub elapsed_s: f64,
    pub ms_per_tick: f64,
}

/// The commands of one teacher game, tick by tick in the order they were enqueued.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CommandLog {
    pub seed: i32,
    pub max_ticks: i32,
    pub seats: Vec<String>,
    /// `ticks[k]`: `[animal, command]` pairs enqueued before the `k`-th tick after the first.
    pub ticks: Vec<Vec<[u8; 2]>>,
    pub scores: Vec<i64>,
}

pub fn command_log_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("g{index:06}.cmds.json"))
}

struct Worker {
    ev: Option<Box<dyn Evaluator>>,
    search: Search,
    enc: Encoder,
    planes: Vec<f32>,
    scalars: Vec<f32>,
}

/// Plays game `index` and returns its samples (targets filled in).
fn play_game(cfg: &GenConfig, registry: &Registry, w: &mut Worker, index: usize) -> Result<(Samples, GameSummary, Option<CommandLog>), String> {
    let started = Instant::now();
    let seed = (cfg.seed_base + index as i64) as i32;
    let mut settings = Settings::competition();
    if let Some(m) = cfg.max_ticks {
        settings.max_ticks = m;
    }
    let mut rng = Rng64::from_parts(&[seed as u32 as u64, index as u64, 0x5e1f]);
    let mut game = Game::new(&settings, seed);
    let n = game.animals.len();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let teacher = cfg.teacher.is_some();
    // Seats: None = network, Some(spec) = a bot.
    let mut seat_spec: Vec<Option<String>> = vec![None; n];
    if let Some(t) = &cfg.teacher {
        seat_spec.iter_mut().for_each(|s| *s = Some(t.clone()));
    } else if !cfg.opponents.is_empty() && cfg.opponent_prob > 0.0 {
        for s in seat_spec.iter_mut() {
            if rng.next_f64() < cfg.opponent_prob {
                *s = Some(cfg.opponents[rng.below(cfg.opponents.len() as u64) as usize].clone());
            }
        }
        if seat_spec.iter().all(Option::is_some) {
            seat_spec[rng.below(n as u64) as usize] = None;
        }
    }
    // Playback of a recorded teacher game (`GenConfig::replay_dir`).
    let playback: Option<CommandLog> = match (&cfg.replay_dir, teacher) {
        (Some(dir), true) => {
            let path = command_log_path(Path::new(dir), index);
            let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let log: CommandLog = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            if log.seed != seed || log.max_ticks != settings.max_ticks {
                return Err(format!("{}: recorded with seed {} and {} ticks, not {seed} and {}", path.display(), log.seed, log.max_ticks, settings.max_ticks));
            }
            Some(log)
        }
        _ => None,
    };
    let mut command_log = CommandLog { seed, max_ticks: settings.max_ticks, ..CommandLog::default() };
    let seats: Vec<String> = seat_spec.iter().map(|s| s.clone().unwrap_or_else(|| "az".into())).collect();
    let mut bots: Vec<Option<Box<dyn Bot>>> = Vec::with_capacity(n);
    for (i, spec) in seat_spec.iter().enumerate() {
        bots.push(match spec {
            _ if playback.is_some() => None,
            Some(spec) => {
                let mut b = make_bot(registry, spec, Rng64::from_parts(&[seed as u32 as u64, i as u64, hash_str(spec)]).next_u64())?;
                b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() });
                Some(b)
            }
            None => None,
        });
    }
    let az: Vec<usize> = (0..n).filter(|&i| seat_spec[i].is_none()).collect();
    if !az.is_empty() && w.ev.is_none() {
        return Err("self-play needs a model".into());
    }
    let recorded: Vec<bool> = (0..n).map(|i| teacher || seat_spec[i].is_none()).collect();
    let mut trackers: Vec<Option<Tracker>> = (0..n)
        .map(|i| recorded[i].then(|| Tracker::new(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() })))
        .collect();
    let nicks = seats.clone();
    let mut score_hist: Vec<Vec<i64>> = vec![Vec::with_capacity(settings.max_ticks as usize + 2); n];
    let mut cap_hist: Vec<Vec<i32>> = vec![Vec::with_capacity(settings.max_ticks as usize + 2); n];
    let push_hist = |g: &Game, sh: &mut Vec<Vec<i64>>, ch: &mut Vec<Vec<i32>>| {
        for (i, a) in g.animals.iter().enumerate() {
            sh[i].push(a.score as i64);
            ch[i].push(a.captured);
        }
    };
    push_hist(&game, &mut score_hist, &mut cap_hist);
    // Like the arena: nothing is published before tick 1.
    game.tick();
    push_hist(&game, &mut score_hist, &mut cap_hist);
    let pl = w.enc.plane_len();
    let mut samples = Samples::new(pl);
    let mut last_sent: Vec<Option<u8>> = vec![None; n];
    let mut order: Vec<usize> = (0..n).collect();
    let budget = Duration::from_millis(cfg.budget_ms);
    let (mut searches, mut sims, mut evals, mut depth_sum) = (0usize, 0usize, 0usize, 0.0f64);
    let source = if teacher { SOURCE_TEACHER } else { SOURCE_SELFPLAY };
    while !game.game_over {
        let obs = Observation::from_game(&game, &ids, &nicks);
        for i in 0..n {
            if let Some(t) = trackers[i].as_mut() {
                t.update(&obs, last_sent[i]);
            }
        }
        let mut cmds: Vec<Option<u8>> = vec![None; n];
        let record = |w: &mut Worker, i: usize, policy: &[f32; N_ACTIONS], legal: u8, weight: f32, samples: &mut Samples| {
            let t = trackers[i].as_ref().expect("tracker");
            let root = t.root();
            let me = t.me();
            w.enc.prepare(&root);
            w.enc.encode(&root, me, &mut w.planes, &mut w.scalars);
            samples.push(&w.planes, &w.scalars, policy, legal, weight, [index as i32, game.tick, i as i32, source]);
        };
        if !az.is_empty() {
            let mut root = game.clone();
            root.rng = DotNetRandom::new(rng.next_u64() as i32);
            // The network sees the power-up countdown: the search must not know more about it than
            // the bots do (every tracker has the same estimate: it only depends on the map).
            root.ticks_until_powerup = trackers[az[0]].as_ref().expect("tracker").root().ticks_until_powerup;
            let full = rng.next_f64() < cfg.full_prob;
            // Visits to prune from the policy target: bought by root noise or by the temperature.
            let noised = full && (cfg.prior_temp > 1.0 || cfg.dirichlet_alpha > 0.0 && cfg.dirichlet_frac > 0.0);
            w.search.config.sims = if full { cfg.sims } else { cfg.fast_sims };
            let ev = w.ev.as_mut().expect("model");
            let res = w.search.run(&root, &az, ev.as_mut(), full);
            searches += 1;
            sims += res.sims;
            evals += res.evals;
            depth_sum += res.mean_depth as f64;
            let temp = if game.tick < cfg.temperature_ticks { cfg.temperature } else { cfg.temperature_late };
            for (k, &i) in az.iter().enumerate() {
                let r = &res.roots[k];
                let a = r.sample(temp, &mut rng);
                let p = if full { cfg.record_prob } else { cfg.fast_record_prob };
                if p > 0.0 && rng.next_f64() < p {
                    let policy = policy_target(r, noised, cfg.c_puct);
                    record(w, i, &policy, r.legal, if full { 1.0 } else { 0.0 }, &mut samples);
                }
                cmds[i] = command_for(&game, i, a);
            }
        }
        for i in 0..n {
            if bots[i].is_some() || playback.is_some() {
                let cmd = match (&playback, bots[i].as_mut()) {
                    (Some(log), _) => log.ticks.get(command_log.ticks.len()).and_then(|t| t.iter().find(|c| c[0] as usize == i)).map(|c| c[1]),
                    (None, Some(b)) => b.act(&obs, budget),
                    (None, None) => None,
                };
                if teacher && rng.next_f64() < cfg.record_prob {
                    let legal = legal_mask(&game, i);
                    let mut policy = [0.0f32; N_ACTIONS];
                    let mut weight = 0.0;
                    if let Some(a) = teacher_action(&game, i, cmd) {
                        if legal & (1 << a) != 0 {
                            policy[a] = 1.0;
                            weight = 1.0;
                        }
                    }
                    record(w, i, &policy, legal, weight, &mut samples);
                }
                cmds[i] = cmd;
            }
        }
        rng.shuffle(&mut order);
        let sent: Vec<[u8; 2]> = match &playback {
            Some(log) => log.ticks.get(command_log.ticks.len()).cloned().unwrap_or_default(),
            None => order.iter().filter_map(|&i| cmds[i].map(|c| [i as u8, c])).collect(),
        };
        for &[i, c] in &sent {
            game.enqueue(i as usize, c);
        }
        command_log.ticks.push(sent);
        game.tick();
        push_hist(&game, &mut score_hist, &mut cap_hist);
        last_sent = cmds;
    }
    for b in bots.iter_mut().flatten() {
        b.finish();
    }
    command_log.seats = seats.clone();
    command_log.scores = game.animals.iter().map(|a| a.score as i64).collect();
    if let Some(log) = &playback {
        if log.scores != command_log.scores {
            return Err(format!("playback of game {index} ended with scores {:?}, recorded {:?}", command_log.scores, log.scores));
        }
    }
    // Targets.
    let ranking = game.ranking();
    let mut place = vec![0usize; n];
    for (p, &i) in ranking.iter().enumerate() {
        place[i] = p;
    }
    let last = score_hist[0].len() - 1;
    let rets: Vec<Vec<f32>> = score_hist.iter().map(|h| returns(h)).collect();
    for k in 0..samples.len() {
        let [_, tick, i, _] = samples.meta_of(k);
        let (t, i) = (tick as usize, i as usize);
        let at = |h: usize| (t + h).min(last);
        let g20 = (score_hist[i][at(20)] - score_hist[i][t]) as f64;
        let g100 = (score_hist[i][at(100)] - score_hist[i][t]) as f64;
        let cap = cap_hist[i][at(20)] > cap_hist[i][t];
        let aux: [f32; N_AUX] = [(symlog(g20 / 500.0) / 5.0) as f32, (symlog(g100 / 500.0) / 5.0) as f32, cap as u8 as f32, rets[i][t]];
        samples.set_targets(k, place[i].min(3) as u8, aux);
    }
    let elapsed = started.elapsed().as_secs_f64();
    let summary = GameSummary {
        index,
        seed,
        ticks: game.tick,
        seats,
        scores: game.animals.iter().map(|a| a.score as i64).collect(),
        places: place,
        samples: samples.len(),
        policy_samples: samples.policy_weight.iter().filter(|&&w| w > 0.0).count(),
        searches,
        sims,
        evals,
        mean_depth: if searches > 0 { depth_sum / searches as f64 } else { 0.0 },
        elapsed_s: elapsed,
        ms_per_tick: elapsed * 1000.0 / game.tick.max(1) as f64,
    };
    Ok((samples, summary, (teacher && playback.is_none()).then_some(command_log)))
}

pub fn shard_path(out: &Path, index: usize) -> PathBuf {
    out.join(format!("g{index:06}.safetensors.gz"))
}

/// Most game threads of one run (more would only cost memory). `zsa0.az.backend.MAX_GAME_THREADS`
/// is the same number, so that the campaign logs what really runs.
pub const MAX_THREADS: usize = 256;

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    let text = payload.downcast_ref::<String>().cloned();
    text.or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into())
}

/// Runs the generator: games `first_game .. first_game + games` on `threads` threads, one shard
/// per game in `out` (existing shards are skipped, so an interrupted run can be resumed), one
/// summary line per game in `out/games.jsonl`. Returns the summaries of the games played now.
/// The network runs on each generator thread ([`NetEvaluator`], the bot's CPU inference).
/// When a game fails (or panics), the other threads finish the game they are playing, and the
/// error names the first failed game.
pub fn run(cfg: &GenConfig, out: &Path, registry_fn: fn() -> Registry) -> Result<Vec<GameSummary>, String> {
    run_with(cfg, out, registry_fn, &|_thread: usize, net: &Arc<Net>| -> Box<dyn Evaluator> { Box::new(NetEvaluator::new(net.clone())) })
}

/// [`run`] with the network evaluation supplied by the caller: `make(thread, net)` builds the
/// evaluator of each generator thread (the hook of the batched GPU self-play in
/// `rust/crates/zsbot_az_py`, which queues the evaluations of many games for one PyTorch
/// forward pass). Everything else (games, seeds, search, targets, shards) is the same code.
pub fn run_with(
    cfg: &GenConfig,
    out: &Path,
    registry_fn: fn() -> Registry,
    make: &(dyn Fn(usize, &Arc<Net>) -> Box<dyn Evaluator> + Sync),
) -> Result<Vec<GameSummary>, String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let net = match (&cfg.model, &cfg.teacher) {
        (Some(m), None) => Some(Arc::new(Net::load(Path::new(m))?)),
        (_, Some(_)) => None,
        (None, None) => return Err("give a model (self-play) or a teacher".into()),
    };
    let radius = net.as_ref().map_or(cfg.radius, |n| n.config.radius);
    let side = 2 * radius + 1;
    let layout = scalar_layout();
    let meta_base = json!({
        "format": SHARD_FORMAT,
        "radius": radius,
        "side": side,
        "scalars": N_SCALARS,
        "layout": layout,
        "config": serde_json::to_value(cfg).unwrap_or(Value::Null),
        "net": net.as_ref().map(|n| serde_json::to_value(&n.config).unwrap_or(Value::Null)),
    });
    let next = AtomicUsize::new(cfg.first_game);
    let end = cfg.first_game + cfg.games;
    let failed = AtomicBool::new(false);
    let summaries: Mutex<Vec<GameSummary>> = Mutex::new(Vec::new());
    let log = Mutex::new(OpenOptions::new().create(true).append(true).open(out.join("games.jsonl")).map_err(|e| e.to_string())?);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let threads = cfg.threads.clamp(1, MAX_THREADS);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (net, next, failed, summaries, log, errors, meta_base) = (net.clone(), &next, &failed, &summaries, &log, &errors, &meta_base);
            scope.spawn(move || {
                let registry = registry_fn();
                let scfg = SearchConfig {
                    sims: cfg.sims,
                    time: None,
                    c_puct: cfg.c_puct,
                    fpu: cfg.fpu,
                    fpu_visits: cfg.fpu_visits,
                    dirichlet_alpha: cfg.dirichlet_alpha,
                    dirichlet_frac: cfg.dirichlet_frac,
                    max_depth: cfg.max_depth,
                    points_w: cfg.points_w,
                    place_w: cfg.place_w,
                    prior_temp: cfg.prior_temp,
                    reroll: false,
                };
                let enc = Encoder::new(radius);
                let pl = enc.plane_len();
                let mut w = Worker {
                    ev: net.as_ref().map(|n| make(t, n)),
                    search: Search::new(scfg, 0x5e1f_0000 + t as u64),
                    enc,
                    planes: vec![0.0; pl],
                    scalars: vec![0.0; N_SCALARS],
                };
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= end {
                        return;
                    }
                    let path = shard_path(out, index);
                    if path.exists() {
                        continue;
                    }
                    w.search.reseed(Rng64::from_parts(&[cfg.seed_base as u64, index as u64, 0xa2]).next_u64());
                    // An evaluator can only report a failure by panicking (batched self-play).
                    let played = catch_unwind(AssertUnwindSafe(|| play_game(cfg, &registry, &mut w, index)));
                    match played.unwrap_or_else(|p| Err(panic_text(&*p))) {
                        Ok((samples, summary, commands)) => {
                            if let Some(log) = commands {
                                let text = serde_json::to_string(&log).unwrap_or_default();
                                if let Err(e) = std::fs::write(command_log_path(out, index), text) {
                                    errors.lock().unwrap().push(format!("game {index}: {e}"));
                                    failed.store(true, Ordering::Relaxed);
                                    return;
                                }
                            }
                            let mut meta = meta_base.clone();
                            meta["game"] = serde_json::to_value(&summary).unwrap_or(Value::Null);
                            if let Err(e) = samples.write(&path, side, &meta) {
                                errors.lock().unwrap().push(format!("game {index}: {e}"));
                                failed.store(true, Ordering::Relaxed);
                                return;
                            }
                            let line = serde_json::to_string(&summary).unwrap_or_default();
                            let _ = writeln!(log.lock().unwrap(), "{line}");
                            summaries.lock().unwrap().push(summary);
                        }
                        Err(e) => {
                            errors.lock().unwrap().push(format!("game {index}: {e}"));
                            failed.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    if let Some(first) = errors.first() {
        let more = errors.len() - 1;
        return Err(if more > 0 { format!("{first} (and {more} more failed games)") } else { first.clone() });
    }
    let mut s = summaries.into_inner().unwrap();
    s.sort_by_key(|g| g.index);
    Ok(s)
}
