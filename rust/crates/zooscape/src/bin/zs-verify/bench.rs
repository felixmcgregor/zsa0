//! `zs-verify bench`: speed of the Rust engine alone at competition settings.
//!
//! The command streams come from the greedy driver (BFS to the nearest pellet), recorded in a
//! first pass, so the timed passes measure only the engine: `Game::new`, `enqueue` and `tick`.

use crate::drivers::Drivers;
use std::hint::black_box;
use std::time::Instant;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;

struct Recorded {
    seed: i32,
    /// Commands per tick, in arrival order.
    ticks: Vec<Vec<(usize, u8)>>,
}

fn record(settings: &Settings, seed: i32) -> (Recorded, f64) {
    let mut game = Game::new(settings, seed);
    let mut drivers =
        Drivers::new("greedy", game.animals.len(), seed as u64 ^ 0xbe7c4).expect("greedy driver");
    let mut ticks = Vec::new();
    let started = Instant::now();
    loop {
        let commands = drivers.commands(&game);
        for &(animal, action) in &commands {
            game.enqueue(animal, action);
        }
        ticks.push(commands);
        if game.tick() {
            break;
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    (Recorded { seed, ticks }, elapsed)
}

/// Plays a recorded game on `game` (fresh or a clone of a fresh game); returns the ticks played.
fn replay(mut game: Game, recorded: &Recorded) -> (u64, Game) {
    let mut ticks = 0;
    for commands in &recorded.ticks {
        for &(animal, action) in commands {
            game.enqueue(animal, action);
        }
        ticks += 1;
        if game.tick() {
            break;
        }
    }
    (ticks, game)
}

pub fn run(seed: i32, games: usize) {
    let settings = Settings::competition();
    let games = games.max(1);
    println!(
        "zs-verify bench: competition settings, greedy driver, {games} games from seed {seed}"
    );

    // ---- record ----
    let mut recorded = Vec::new();
    let mut driver_seconds = 0.0;
    let mut driver_ticks = 0u64;
    for k in 0..games {
        let (r, seconds) = record(&settings, seed + k as i32);
        driver_seconds += seconds;
        driver_ticks += r.ticks.len() as u64;
        recorded.push(r);
    }
    println!(
        "  driver + engine (record pass):        {:>10.0} ticks/s",
        driver_ticks as f64 / driver_seconds
    );

    // ---- engine alone, cold first-step cache (a new Game per game, so a new cache) ----
    let started = Instant::now();
    let mut ticks = 0;
    let mut checksum = 0i64;
    for r in &recorded {
        let (n, game) = replay(Game::new(&settings, r.seed), r);
        ticks += n;
        checksum += game.animals.iter().map(|a| a.score as i64).sum::<i64>();
    }
    let cold = started.elapsed().as_secs_f64();
    println!(
        "  engine alone, cold cache (incl. new): {:>10.0} ticks/s  ({:.2} us/tick, {:.3} s per 2000-tick game)",
        ticks as f64 / cold,
        cold * 1e6 / ticks as f64,
        cold / games as f64 * 2000.0 / (ticks as f64 / games as f64)
    );

    // ---- engine alone, warm cache: replay clones of the start state (they share the cache) ----
    let starts: Vec<Game> = recorded.iter().map(|r| Game::new(&settings, r.seed)).collect();
    for (start, r) in starts.iter().zip(&recorded) {
        black_box(replay(start.clone(), r)); // warm-up pass fills the caches
    }
    let rounds = 5;
    let started = Instant::now();
    let mut ticks = 0;
    for _ in 0..rounds {
        for (start, r) in starts.iter().zip(&recorded) {
            let (n, game) = replay(start.clone(), r);
            ticks += n;
            black_box(game);
        }
    }
    let warm = started.elapsed().as_secs_f64();
    println!(
        "  engine alone, warm cache:             {:>10.0} ticks/s  ({:.2} us/tick); real time is 5 ticks/s => {:.0}x",
        ticks as f64 / warm,
        warm * 1e6 / ticks as f64,
        ticks as f64 / warm / 5.0
    );

    // ---- Game::clone and single ticks on mid-game states (warm cache) ----
    let mut states: Vec<(Game, &Vec<(usize, u8)>)> = Vec::new();
    for (start, r) in starts.iter().zip(&recorded) {
        let mut game = start.clone();
        for (t, commands) in r.ticks.iter().enumerate() {
            if t % 50 == 25 {
                if let Some(next) = r.ticks.get(t) {
                    states.push((game.clone(), next));
                }
            }
            for &(animal, action) in commands {
                game.enqueue(animal, action);
            }
            if game.tick() {
                break;
            }
        }
    }
    let reps = 200;
    let started = Instant::now();
    for _ in 0..reps {
        for (state, _) in &states {
            black_box(state.clone());
        }
    }
    let clone_ns = started.elapsed().as_secs_f64() * 1e9 / (reps * states.len()) as f64;
    let started = Instant::now();
    for _ in 0..reps {
        for (state, commands) in &states {
            let mut game = state.clone();
            for &(animal, action) in commands.iter() {
                game.enqueue(animal, action);
            }
            black_box(game.tick());
            black_box(&game);
        }
    }
    let clone_tick_ns = started.elapsed().as_secs_f64() * 1e9 / (reps * states.len()) as f64;
    // clone_from into a scratch game that is kept (what a search does): no allocation.
    let mut scratch = states[0].0.clone();
    let started = Instant::now();
    for _ in 0..reps {
        for (state, _) in &states {
            scratch.clone_from(state);
            black_box(&scratch);
        }
    }
    let clone_from_ns = started.elapsed().as_secs_f64() * 1e9 / (reps * states.len()) as f64;
    let started = Instant::now();
    for _ in 0..reps {
        for (state, commands) in &states {
            scratch.clone_from(state);
            for &(animal, action) in commands.iter() {
                scratch.enqueue(animal, action);
            }
            black_box(scratch.tick());
            black_box(&scratch);
        }
    }
    let clone_from_tick_ns =
        started.elapsed().as_secs_f64() * 1e9 / (reps * states.len()) as f64;
    println!(
        "  Game::clone (mid-game states):        {clone_ns:>10.0} ns   ({} states, {} reps)",
        states.len(),
        reps
    );
    println!("  Game::clone_from into a kept game:    {clone_from_ns:>10.0} ns");
    println!(
        "  clone + enqueue + tick (warm cache):  {clone_tick_ns:>10.0} ns   => one tick ~{:.0} ns",
        clone_tick_ns - clone_ns
    );
    println!(
        "  clone_from + enqueue + tick:          {clone_from_tick_ns:>10.0} ns   => one tick ~{:.0} ns",
        clone_from_tick_ns - clone_from_ns
    );
    let shared = &starts[0].shared;
    println!(
        "  sizes: Game struct {} B, cells {} B, traversable cells {}, first-step cache {:.1} MB per map",
        std::mem::size_of::<Game>(),
        starts[0].cells.len(),
        shared.traversable.iter().filter(|&&t| t).count(),
        shared.first_step_cache_bytes() as f64 / 1e6
    );
    println!("  (checksum {checksum})");
}
