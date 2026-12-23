//! Workloads that produce evaluation requests on their own threads, each run by a [`Runner`]:
//!
//! * [`search_bench`]: self-play without recording (one decoupled search per tick for all four
//!   animals, moves sampled from the root visits, playout-cap randomisation), either through the
//!   queue ([`Backend::Batched`]) or with the Rust CPU net ([`Backend::Cpu`]), so both backends
//!   are measured on the same work;
//! * [`parity_run`]: [`BatchedEvaluator`] against `NetEvaluator` on the same states (raw outputs,
//!   priors, values, and whole searches with the same seed);
//! * [`echo_producers`]: synthetic requests with known contents, for testing the queue through
//!   the Python bindings (the consumer must return `f(input)`, see [`echo_expected`]).
//!
//! A runner thread runs the workload (which starts its game threads), catches panics, and
//! closes the queue when the workload ends, so the consumer sees `Finished`.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::thread::JoinHandle;
use std::time::Instant;

use serde_json::{json, Value};
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_az::evaluator::NetEvaluator;
use zsbot_az::net::{Net, NetOut};
use zsbot_az::search::{command_for, Eval, Evaluator, Search, SearchConfig};
use zsbots::rng::Rng64;

use crate::evaluator::{panic_message, BatchedEvaluator};
use crate::positions::greedy_states;
use crate::queue::{EvalQueue, OUT_WIDTH};

/// Most game threads of a benchmark: the generator's limit (checked in `selfplay.rs`), so that
/// the benchmark never recommends a count that self-play does not use.
pub const MAX_THREADS: usize = 256;

/// Live counters of a workload.
pub struct Progress {
    pub ticks: AtomicU64,
    pub searches: AtomicU64,
    pub sims: AtomicU64,
    pub evals: AtomicU64,
    pub games: AtomicU64,
    /// Graceful stop: game threads finish their current tick and leave.
    pub stop: AtomicBool,
    pub started: Instant,
}

impl Progress {
    pub fn new() -> Arc<Progress> {
        Arc::new(Progress {
            ticks: AtomicU64::new(0),
            searches: AtomicU64::new(0),
            sims: AtomicU64::new(0),
            evals: AtomicU64::new(0),
            games: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            started: Instant::now(),
        })
    }

    pub fn to_json(&self) -> Value {
        let elapsed = self.started.elapsed().as_secs_f64();
        let sims = self.sims.load(Ordering::Relaxed);
        let ticks = self.ticks.load(Ordering::Relaxed);
        json!({
            "elapsed_s": elapsed,
            "ticks": ticks,
            "searches": self.searches.load(Ordering::Relaxed),
            "sims": sims,
            "evals": self.evals.load(Ordering::Relaxed),
            "games": self.games.load(Ordering::Relaxed),
            "sims_per_s": sims as f64 / elapsed.max(1e-9),
            "ticks_per_s": ticks as f64 / elapsed.max(1e-9),
        })
    }
}

/// Suppresses the generic "a scoped thread panicked" message of `std::thread::scope` (the
/// panicking thread has printed its own message already, and an aborted evaluation unwinds with
/// `resume_unwind`, which prints nothing).
pub fn install_quiet_scope_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if info.payload().downcast_ref::<&str>() == Some(&"a scoped thread panicked") {
                return;
            }
            prev(info)
        }));
    });
}

/// A workload on its own thread; see the module docs.
pub struct Runner {
    handle: Option<JoinHandle<Result<Value, String>>>,
    result: Option<Result<Value, String>>,
    pub queue: Option<Arc<EvalQueue>>,
    pub progress: Arc<Progress>,
    /// Extra progress (e.g. the self-play output directory) for [`Runner::progress_json`].
    pub games_log: Option<std::path::PathBuf>,
    games_log_start: usize,
}

fn count_lines(path: &Path) -> usize {
    std::fs::read_to_string(path).map(|s| s.lines().count()).unwrap_or(0)
}

impl Runner {
    pub fn spawn<F>(queue: Option<Arc<EvalQueue>>, progress: Arc<Progress>, work: F) -> Runner
    where
        F: FnOnce() -> Result<Value, String> + Send + 'static,
    {
        install_quiet_scope_hook();
        let q = queue.clone();
        let handle = std::thread::Builder::new()
            .name("zsaz-runner".into())
            .spawn(move || {
                let r = catch_unwind(AssertUnwindSafe(work));
                if let Some(q) = &q {
                    q.close();
                }
                match r {
                    Ok(x) => x,
                    Err(p) => Err(panic_message(&*p)),
                }
            })
            .expect("spawn runner thread");
        Runner { handle: Some(handle), result: None, queue, progress, games_log: None, games_log_start: 0 }
    }

    /// Counts self-play games from the generator's `games.jsonl` (lines added since now).
    pub fn watch_games_log(&mut self, path: std::path::PathBuf) {
        self.games_log_start = count_lines(&path);
        self.games_log = Some(path);
    }

    pub fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(|h| h.is_finished())
    }

    /// Live progress. The self-play generator does not update [`Progress`], so for self-play this
    /// is the finished games and, with a queue, the requests (one state each, about one per
    /// simulation).
    pub fn progress_json(&self) -> Value {
        let mut p = match &self.games_log {
            None => self.progress.to_json(),
            Some(path) => json!({
                "elapsed_s": self.progress.started.elapsed().as_secs_f64(),
                "games": count_lines(path).saturating_sub(self.games_log_start),
            }),
        };
        if let Some(q) = &self.queue {
            let s = q.stats();
            p["queue"] = json!({"requests": s.requests, "rows": s.rows, "batches": s.batches, "producers": s.producers,
                                "queued": s.queued, "in_flight": s.in_flight});
        }
        p["done"] = json!(self.is_finished());
        p
    }

    /// Graceful stop (finish the current tick).
    pub fn stop(&self) {
        self.progress.stop.store(true, Ordering::Relaxed);
    }

    /// Stops and fails every pending evaluation, so every game thread leaves at once.
    pub fn shutdown(&self, reason: &str) {
        self.stop();
        if let Some(q) = &self.queue {
            q.shutdown(reason);
        }
    }

    /// Waits for the workload (blocking). Repeated calls return the same result.
    pub fn join(&mut self) -> Result<Value, String> {
        if let Some(h) = self.handle.take() {
            let r = h.join().unwrap_or_else(|p| Err(panic_message(&*p)));
            self.result = Some(r);
        }
        self.result.clone().unwrap_or_else(|| Err("no result".into()))
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        if self.handle.is_some() {
            self.shutdown("driver dropped");
            let _ = self.join();
        }
    }
}

/// Where a workload's network runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Through the queue (the Python batcher evaluates).
    Batched,
    /// `NetEvaluator` on each game thread (the Rust AVX2 kernels; the queue is unused).
    Cpu,
}

/// [`search_bench`] parameters (the self-play search settings of `GenConfig`).
#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub threads: usize,
    pub sims: usize,
    pub fast_sims: usize,
    pub full_prob: f64,
    pub c_puct: f32,
    pub fpu: f32,
    pub dirichlet_alpha: f32,
    pub dirichlet_frac: f32,
    pub max_depth: usize,
    pub temperature: f32,
    pub temperature_late: f32,
    pub temperature_ticks: i32,
    /// Ticks per game (the engine's 2000 at most).
    pub max_ticks: i32,
    /// Games to play in total (0 = until `seconds` or a stop).
    pub games: usize,
    /// Wall-clock limit (0 = none).
    pub seconds: f64,
    pub seed: i64,
}

impl Default for BenchConfig {
    fn default() -> Self {
        BenchConfig {
            threads: 4,
            sims: 64,
            fast_sims: 16,
            full_prob: 0.25,
            c_puct: 1.5,
            fpu: 0.2,
            dirichlet_alpha: 0.5,
            dirichlet_frac: 0.25,
            max_depth: 64,
            temperature: 1.0,
            temperature_late: 0.3,
            temperature_ticks: 50,
            max_ticks: 2000,
            games: 0,
            seconds: 10.0,
            seed: 1,
        }
    }
}

/// Starts [`search_bench`] on a runner. `model` is the exported net (radius, and the weights
/// for [`Backend::Cpu`]).
pub fn spawn_search_bench(model: &Path, cfg: BenchConfig, backend: Backend) -> Result<Runner, String> {
    let net = Arc::new(Net::load(model)?);
    let queue = (backend == Backend::Batched).then(|| EvalQueue::new(net.config.radius));
    let progress = Progress::new();
    let (q, p) = (queue.clone(), progress.clone());
    Ok(Runner::spawn(queue, progress, move || search_bench(&cfg, &net, q.as_ref(), &p)))
}

/// Self-play games without recording; see the module docs. Returns the totals.
pub fn search_bench(cfg: &BenchConfig, net: &Arc<Net>, queue: Option<&Arc<EvalQueue>>, progress: &Progress) -> Result<Value, String> {
    let next = AtomicUsize::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let depth_sum = Mutex::new((0.0f64, 0u64));
    let started = Instant::now();
    let threads = cfg.threads.clamp(1, MAX_THREADS);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (next, errors, depth_sum) = (&next, &errors, &depth_sum);
            scope.spawn(move || {
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let mut ev: Box<dyn Evaluator> = match queue {
                        Some(q) => Box::new(BatchedEvaluator::new(q.client(), net.config.radius)),
                        None => Box::new(NetEvaluator::new(net.clone())),
                    };
                    let scfg = SearchConfig {
                        sims: cfg.sims,
                        time: None,
                        c_puct: cfg.c_puct,
                        fpu: cfg.fpu,
                        dirichlet_alpha: cfg.dirichlet_alpha,
                        dirichlet_frac: cfg.dirichlet_frac,
                        max_depth: cfg.max_depth,
                        ..SearchConfig::default()
                    };
                    let mut search = Search::new(scfg, 0xbe7c_0000 + t as u64);
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if cfg.games > 0 && index >= cfg.games {
                            return;
                        }
                        search.reseed(Rng64::from_parts(&[cfg.seed as u64, index as u64, 0xa2]).next_u64());
                        let (finished, d) = bench_game(cfg, &mut search, ev.as_mut(), index, progress, started);
                        let mut ds = depth_sum.lock().unwrap();
                        ds.0 += d.0;
                        ds.1 += d.1;
                        drop(ds);
                        if finished {
                            progress.games.fetch_add(1, Ordering::Relaxed);
                        } else {
                            return;
                        }
                    }
                }));
                if let Err(p) = r {
                    errors.lock().unwrap().push(panic_message(&*p));
                }
            });
        }
    });
    let elapsed = started.elapsed().as_secs_f64();
    let errors = errors.into_inner().unwrap();
    if !errors.is_empty() {
        return Err(errors[0].clone());
    }
    let (dsum, dn) = depth_sum.into_inner().unwrap();
    let mut out = progress.to_json();
    out["elapsed_s"] = json!(elapsed);
    out["sims_per_s"] = json!(progress.sims.load(Ordering::Relaxed) as f64 / elapsed.max(1e-9));
    out["ticks_per_s"] = json!(progress.ticks.load(Ordering::Relaxed) as f64 / elapsed.max(1e-9));
    out["mean_depth"] = json!(if dn > 0 { dsum / dn as f64 } else { 0.0 });
    out["threads"] = json!(threads);
    out["backend"] = json!(if queue.is_some() { "batched" } else { "cpu" });
    Ok(out)
}

/// One game; returns whether it finished (vs stopped) and (sum of mean depths, searches).
fn bench_game(cfg: &BenchConfig, search: &mut Search, ev: &mut dyn Evaluator, index: usize, progress: &Progress, started: Instant) -> (bool, (f64, u64)) {
    let seed = (cfg.seed + index as i64) as i32;
    let mut settings = Settings::competition();
    settings.max_ticks = settings.max_ticks.min(cfg.max_ticks.max(2));
    let mut rng = Rng64::from_parts(&[seed as u32 as u64, index as u64, 0xbe7c]);
    let mut game = Game::new(&settings, seed);
    let n = game.animals.len();
    let all: Vec<usize> = (0..n).collect();
    let mut order: Vec<usize> = (0..n).collect();
    let (mut dsum, mut dn) = (0.0f64, 0u64);
    game.tick();
    while !game.game_over {
        if progress.stop.load(Ordering::Relaxed) || (cfg.seconds > 0.0 && started.elapsed().as_secs_f64() >= cfg.seconds) {
            progress.stop.store(true, Ordering::Relaxed);
            return (false, (dsum, dn));
        }
        let mut root = game.clone();
        root.rng = DotNetRandom::new(rng.next_u64() as i32);
        let full = rng.next_f64() < cfg.full_prob;
        search.config.sims = if full { cfg.sims } else { cfg.fast_sims };
        let res = search.run(&root, &all, ev, full);
        progress.searches.fetch_add(1, Ordering::Relaxed);
        progress.sims.fetch_add(res.sims as u64, Ordering::Relaxed);
        progress.evals.fetch_add(res.evals as u64, Ordering::Relaxed);
        dsum += res.mean_depth as f64;
        dn += 1;
        let temp = if game.tick < cfg.temperature_ticks { cfg.temperature } else { cfg.temperature_late };
        let mut cmds: Vec<Option<u8>> = vec![None; n];
        for (k, &i) in all.iter().enumerate() {
            let a = res.roots[k].sample(temp, &mut rng);
            cmds[i] = command_for(&game, i, a);
        }
        rng.shuffle(&mut order);
        for &i in &order {
            if let Some(c) = cmds[i] {
                game.enqueue(i, c);
            }
        }
        game.tick();
        progress.ticks.fetch_add(1, Ordering::Relaxed);
    }
    (true, (dsum, dn))
}

/// [`parity_run`] parameters.
#[derive(Clone, Debug)]
pub struct ParityConfig {
    pub games: usize,
    pub every: usize,
    pub max_ticks: i32,
    pub seed: i32,
    pub threads: usize,
    /// Simulations of the paired searches (0 = no search comparison).
    pub search_sims: usize,
}

/// Starts [`parity_run`] on a runner.
pub fn spawn_parity(model: &Path, cfg: ParityConfig) -> Result<Runner, String> {
    let net = Arc::new(Net::load(model)?);
    let queue = EvalQueue::new(net.config.radius);
    let progress = Progress::new();
    let (q, p) = (queue.clone(), progress.clone());
    Ok(Runner::spawn(Some(queue), progress, move || parity_run(&cfg, &net, &q, &p)))
}

#[derive(Default)]
struct Diffs {
    states: u64,
    rows: u64,
    logit: f64,
    prior: f64,
    value: f64,
    searches: u64,
    identical_searches: u64,
    visit_l1: f64,
}

fn max_abs(a: &NetOut, b: &NetOut) -> f64 {
    let mut m = 0.0f64;
    for (x, y) in a.policy.iter().chain(&a.value).chain(&a.aux).zip(b.policy.iter().chain(&b.value).chain(&b.aux)) {
        m = m.max((x - y).abs() as f64);
    }
    m
}

/// `BatchedEvaluator` vs `NetEvaluator` on the states of greedy games (split over threads):
/// raw outputs, priors and values of all four animals, and, with `search_sims`, a decoupled
/// search from each state with both evaluators and the same seed (identical root visits unless
/// float noise flips a PUCT choice).
pub fn parity_run(cfg: &ParityConfig, net: &Arc<Net>, queue: &Arc<EvalQueue>, progress: &Progress) -> Result<Value, String> {
    let states = greedy_states(cfg.games, cfg.every, cfg.max_ticks, cfg.seed);
    let threads = cfg.threads.clamp(1, 64);
    let total = Mutex::new(Diffs::default());
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (states, total, errors) = (&states, &total, &errors);
            scope.spawn(move || {
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let mut cpu = NetEvaluator::new(net.clone());
                    let mut bat = BatchedEvaluator::new(queue.client(), net.config.radius);
                    let mut d = Diffs::default();
                    let mut e_cpu = [Eval::default(); 4];
                    let mut e_bat = [Eval::default(); 4];
                    for (k, game) in states.iter().enumerate().filter(|(k, _)| k % threads == t) {
                        if progress.stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let n = game.animals.len();
                        let all: Vec<usize> = (0..n).collect();
                        cpu.evaluate(game, &all, &mut e_cpu[..n]);
                        bat.evaluate(game, &all, &mut e_bat[..n]);
                        for j in 0..n {
                            d.logit = d.logit.max(max_abs(&cpu.last[j], &bat.last[j]));
                            for a in 0..e_cpu[j].prior.len() {
                                d.prior = d.prior.max((e_cpu[j].prior[a] - e_bat[j].prior[a]).abs() as f64);
                            }
                            d.value = d.value.max((e_cpu[j].value - e_bat[j].value).abs() as f64);
                        }
                        d.states += 1;
                        d.rows += n as u64;
                        progress.evals.fetch_add(1, Ordering::Relaxed);
                        if cfg.search_sims > 0 && !game.game_over {
                            let scfg = SearchConfig { sims: cfg.search_sims, ..SearchConfig::default() };
                            let seed = Rng64::from_parts(&[cfg.seed as u64, k as u64, 0x9a]).next_u64();
                            let mut root = game.clone();
                            root.rng = DotNetRandom::new(seed as i32);
                            let ra = Search::new(scfg.clone(), seed).run(&root, &all, &mut cpu, true);
                            let rb = Search::new(scfg, seed).run(&root, &all, &mut bat, true);
                            let same = ra.roots.iter().zip(&rb.roots).all(|(x, y)| x.visits == y.visits);
                            let l1: u32 = ra.roots.iter().zip(&rb.roots).map(|(x, y)| x.visits.iter().zip(&y.visits).map(|(a, b)| a.abs_diff(*b)).sum::<u32>()).sum();
                            d.searches += 1;
                            d.identical_searches += same as u64;
                            d.visit_l1 += l1 as f64 / (ra.sims.max(1) * n) as f64;
                            progress.searches.fetch_add(1, Ordering::Relaxed);
                            progress.sims.fetch_add((ra.sims + rb.sims) as u64, Ordering::Relaxed);
                        }
                    }
                    let mut tot = total.lock().unwrap();
                    tot.states += d.states;
                    tot.rows += d.rows;
                    tot.logit = tot.logit.max(d.logit);
                    tot.prior = tot.prior.max(d.prior);
                    tot.value = tot.value.max(d.value);
                    tot.searches += d.searches;
                    tot.identical_searches += d.identical_searches;
                    tot.visit_l1 += d.visit_l1;
                }));
                if let Err(p) = r {
                    errors.lock().unwrap().push(panic_message(&*p));
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    if !errors.is_empty() {
        return Err(errors[0].clone());
    }
    let d = total.into_inner().unwrap();
    Ok(json!({
        "states": d.states,
        "rows": d.rows,
        "threads": threads,
        "max_abs_logit_diff": d.logit,
        "max_abs_prior_diff": d.prior,
        "max_abs_value_diff": d.value,
        "searches": d.searches,
        "identical_searches": d.identical_searches,
        "mean_visit_l1_share": if d.searches > 0 { d.visit_l1 / d.searches as f64 } else { 0.0 },
        "search_sims": cfg.search_sims,
        "radius": net.config.radius,
    }))
}

/// The output row the echo consumer must return for an input row: column `c` is
/// `planes[0] + (c + 1) * scalars[0] + scalars[1]` (both inputs carry the request's identity).
pub fn echo_expected(planes_row: &[f32], scalars_row: &[f32], c: usize) -> f32 {
    planes_row[0] + (c as f32 + 1.0) * scalars_row[0] + scalars_row[1]
}

/// Starts [`echo_producers`] on a runner.
pub fn spawn_echo(queue: Arc<EvalQueue>, threads: usize, requests: usize, seed: u64) -> Runner {
    let progress = Progress::new();
    let (q, p) = (queue.clone(), progress.clone());
    Runner::spawn(Some(queue), progress, move || echo_producers(&q, threads, requests, seed, &p))
}

/// `threads` producers send `requests` requests each (1-4 rows, contents unique to thread,
/// request and row) and check every reply against [`echo_expected`].
pub fn echo_producers(queue: &Arc<EvalQueue>, threads: usize, requests: usize, seed: u64, progress: &Progress) -> Result<Value, String> {
    let mismatches = AtomicU64::new(0);
    let rows_sent = AtomicU64::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (mismatches, rows_sent, errors) = (&mismatches, &rows_sent, &errors);
            scope.spawn(move || {
                let mut client = queue.client();
                let (pl, ns) = (queue.plane_len, queue.n_scalars);
                let mut rng = Rng64::from_parts(&[seed, t as u64]);
                for k in 0..requests {
                    if progress.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let rows = 1 + rng.below(4) as usize;
                    {
                        let (planes, scalars) = client.buffers_mut();
                        for r in 0..rows {
                            planes[r * pl] = t as f32 * 1000.0 + r as f32;
                            planes[r * pl + pl - 1] = -1.0;
                            scalars[r * ns] = k as f32;
                            scalars[r * ns + 1] = rng.below(1 << 20) as f32;
                        }
                    }
                    // Inputs as they were sent (the buffers move into the queue and back).
                    let sent: Vec<(f32, f32, f32)> = {
                        let (planes, scalars) = client.buffers_mut();
                        (0..rows).map(|r| (planes[r * pl], scalars[r * ns], scalars[r * ns + 1])).collect()
                    };
                    match client.eval(rows) {
                        Ok(outs) => {
                            for (r, o) in outs.iter().enumerate() {
                                let (p0, s0, s1) = sent[r];
                                let mut row = [0.0f32; OUT_WIDTH];
                                crate::positions::write_row(o, &mut row);
                                for (c, &v) in row.iter().enumerate() {
                                    if v != echo_expected(&[p0], &[s0, s1], c) {
                                        mismatches.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            rows_sent.fetch_add(rows as u64, Ordering::Relaxed);
                            progress.evals.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            errors.lock().unwrap().push(e.to_string());
                            return;
                        }
                    }
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    Ok(json!({
        "threads": threads,
        "requests": progress.evals.load(Ordering::Relaxed),
        "rows": rows_sent.load(Ordering::Relaxed),
        "mismatches": mismatches.load(Ordering::Relaxed),
        "errors": errors,
    }))
}
