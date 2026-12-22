//! Many lockstep games in parallel, with a summary and event coverage.

use crate::lockstep::{run_game, GameJob, GameOutcome, Status};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use zooscape::engine::game::events;

/// Aggregate of a batch of games (one configuration, or a whole suite).
#[derive(Clone, Debug, Default)]
pub struct BatchSummary {
    pub label: String,
    pub games: u64,
    pub passed: u64,
    pub mismatches: Vec<String>,
    pub errors: Vec<String>,
    pub ticks: u64,
    pub commands: u64,
    pub enqueue_rejected: u64,
    pub searches: u64,
    pub max_search_draws: u32,
    pub capped_ticks: u64,
    pub real_timeouts: u64,
    /// Per events bit: ticks in which it fired, and games in which it fired at least once.
    pub event_ticks: Vec<u64>,
    pub event_games: Vec<u64>,
    pub max_zookeepers: usize,
    pub games_with_multiple_zookeepers: u64,
    pub ended_max_ticks: u64,
    pub ended_no_pellets: u64,
    /// Games both engines refused to start (same reason), and games both ended with the same
    /// engine exception at the same tick.
    pub ended_refused: u64,
    pub ended_exception: u64,
    pub games_with_silent_animal: u64,
    pub animal_orders: BTreeMap<String, u64>,
    pub wall: Duration,
    /// Summed per-game wall time (CPU-ish cost; `wall` is elapsed time of the batch).
    pub game_time: Duration,
}

impl BatchSummary {
    pub fn new(label: &str) -> BatchSummary {
        BatchSummary {
            label: label.to_string(),
            event_ticks: vec![0; 64],
            event_games: vec![0; 64],
            ..Default::default()
        }
    }

    pub fn ok(&self) -> bool {
        self.mismatches.is_empty() && self.errors.is_empty() && self.games > 0
    }

    pub fn add(&mut self, outcome: &GameOutcome) {
        self.games += 1;
        match &outcome.status {
            Status::Ok => self.passed += 1,
            Status::Mismatch(text) => self.mismatches.push(format!(
                "[{}] seed {}: {}",
                outcome.label,
                outcome.seed,
                text.lines().next().unwrap_or("")
            )),
            Status::Error(text) => self.errors.push(format!(
                "[{}] seed {}: {}",
                outcome.label, outcome.seed, text
            )),
        }
        self.ticks += outcome.ticks;
        self.commands += outcome.commands;
        self.enqueue_rejected += outcome.enqueue_rejected;
        self.searches += outcome.searches;
        self.max_search_draws = self.max_search_draws.max(outcome.max_search_draws);
        self.capped_ticks += outcome.capped_ticks;
        self.real_timeouts += outcome.real_timeouts;
        for bit in 0..64 {
            self.event_ticks[bit] += outcome.event_ticks[bit];
            self.event_games[bit] += (outcome.event_ticks[bit] > 0) as u64;
        }
        self.max_zookeepers = self.max_zookeepers.max(outcome.max_zookeepers);
        self.games_with_multiple_zookeepers += (outcome.max_zookeepers >= 2) as u64;
        match outcome.ended {
            Some("max_ticks") => self.ended_max_ticks += 1,
            Some("no_pellets") => self.ended_no_pellets += 1,
            Some("refused") => self.ended_refused += 1,
            Some("exception") => self.ended_exception += 1,
            _ => {}
        }
        self.games_with_silent_animal += (outcome.never_commanded > 0) as u64;
        if !outcome.animal_order.is_empty() {
            *self
                .animal_orders
                .entry(format!("{:?}", outcome.animal_order))
                .or_default() += 1;
        }
        self.game_time += outcome.wall;
    }

    pub fn merge(&mut self, other: &BatchSummary) {
        self.games += other.games;
        self.passed += other.passed;
        self.mismatches.extend(other.mismatches.iter().cloned());
        self.errors.extend(other.errors.iter().cloned());
        self.ticks += other.ticks;
        self.commands += other.commands;
        self.enqueue_rejected += other.enqueue_rejected;
        self.searches += other.searches;
        self.max_search_draws = self.max_search_draws.max(other.max_search_draws);
        self.capped_ticks += other.capped_ticks;
        self.real_timeouts += other.real_timeouts;
        for bit in 0..64 {
            self.event_ticks[bit] += other.event_ticks[bit];
            self.event_games[bit] += other.event_games[bit];
        }
        self.max_zookeepers = self.max_zookeepers.max(other.max_zookeepers);
        self.games_with_multiple_zookeepers += other.games_with_multiple_zookeepers;
        self.ended_max_ticks += other.ended_max_ticks;
        self.ended_no_pellets += other.ended_no_pellets;
        self.ended_refused += other.ended_refused;
        self.ended_exception += other.ended_exception;
        self.games_with_silent_animal += other.games_with_silent_animal;
        for (order, count) in &other.animal_orders {
            *self.animal_orders.entry(order.clone()).or_default() += count;
        }
        self.wall += other.wall;
        self.game_time += other.game_time;
    }

    /// One line per batch.
    pub fn line(&self) -> String {
        format!(
            "{:<5} {:<28} games {:>4}/{:<4} ticks {:>8}  mismatches {:>2}  errors {:>2}  searches {:>6} (max {} draws){}  {:>6.1}s",
            if self.ok() { "PASS" } else { "FAIL" },
            self.label,
            self.passed,
            self.games,
            self.ticks,
            self.mismatches.len(),
            self.errors.len(),
            self.searches,
            self.max_search_draws,
            if self.capped_ticks + self.real_timeouts > 0 {
                format!(
                    "  capped ticks {} (+{} replayed)",
                    self.capped_ticks, self.real_timeouts
                )
            } else {
                String::new()
            },
            self.wall.as_secs_f64()
        )
    }

    /// Coverage of the engine's rare branches over the batch.
    pub fn coverage(&self) -> String {
        let mut text = String::from("event coverage (ticks / games in which it fired):\n");
        let mut cells = Vec::new();
        for (flag, name) in events::NAMES {
            let bit = flag.trailing_zeros() as usize;
            cells.push(format!(
                "{name:<24}{:>8} /{:>5}",
                self.event_ticks[bit], self.event_games[bit]
            ));
        }
        cells.push(format!("{:<24}{:>8}", "enqueue_rejected", self.enqueue_rejected));
        cells.push(format!(
            "{:<24}{:>8}",
            "games_silent_animal", self.games_with_silent_animal
        ));
        cells.push(format!(
            "{:<24}{:>8}",
            "games_2+_zookeepers", self.games_with_multiple_zookeepers
        ));
        cells.push(format!("{:<24}{:>8}", "max_zookeepers", self.max_zookeepers));
        cells.push(format!("{:<24}{:>8}", "ended_max_ticks", self.ended_max_ticks));
        cells.push(format!("{:<24}{:>8}", "ended_no_pellets", self.ended_no_pellets));
        cells.push(format!("{:<24}{:>8}", "both_refused", self.ended_refused));
        cells.push(format!("{:<24}{:>8}", "same_engine_exception", self.ended_exception));
        for row in cells.chunks(3) {
            text.push_str("  ");
            text.push_str(&row.join("   "));
            text.push('\n');
        }
        let orders: Vec<String> = self
            .animal_orders
            .iter()
            .map(|(order, count)| format!("{order} x{count}"))
            .collect();
        text.push_str(&format!("  engine animal orders: {}\n", orders.join(", ")));
        let never: Vec<&str> = events::NAMES
            .iter()
            .filter(|(flag, _)| self.event_ticks[flag.trailing_zeros() as usize] == 0)
            .map(|(_, name)| *name)
            .collect();
        if !never.is_empty() {
            text.push_str(&format!("  never fired: {}\n", never.join(", ")));
        }
        text
    }
}

/// Runs `jobs` with up to `parallel` games at once. Progress goes to stderr.
pub fn run_batch(oracle: &Path, label: &str, jobs: &[GameJob], parallel: usize) -> BatchSummary {
    let started = Instant::now();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let summary = Mutex::new(BatchSummary::new(label));
    let workers = parallel.clamp(1, jobs.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(job) = jobs.get(k) else {
                    break;
                };
                let outcome = run_game(oracle, job);
                let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
                let mut summary = summary.lock().unwrap_or_else(|e| e.into_inner());
                summary.add(&outcome);
                if !matches!(outcome.status, Status::Ok) || finished.is_multiple_of(10) || finished == jobs.len() {
                    let status = match &outcome.status {
                        Status::Ok => "ok",
                        Status::Mismatch(_) => "MISMATCH",
                        Status::Error(_) => "ERROR",
                    };
                    eprintln!(
                        "  [{label}] {finished}/{} done ({} mismatches, {} errors); last: seed {} {} {} ticks {:.1}s",
                        jobs.len(),
                        summary.mismatches.len(),
                        summary.errors.len(),
                        outcome.seed,
                        status,
                        outcome.ticks,
                        outcome.wall.as_secs_f64()
                    );
                    if let Status::Error(text) = &outcome.status {
                        eprintln!("    error: {text}");
                    }
                    let _ = std::io::stderr().flush();
                }
            });
        }
    });
    let mut summary = summary.into_inner().unwrap_or_else(|e| e.into_inner());
    summary.wall = started.elapsed();
    summary
}
