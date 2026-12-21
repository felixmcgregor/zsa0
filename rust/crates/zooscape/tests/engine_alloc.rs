//! `enqueue` + `tick` do not allocate once a game's buffers have grown: a recorded full
//! competition game, replayed a second time into the same `Game` (reset with `clone_from`, which
//! keeps the buffers), makes no heap allocation at all. Its own binary, because it installs a
//! counting global allocator.

use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

fn count() {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

type Ticks = Vec<(Vec<(usize, u8)>, Vec<u32>)>;

fn load(name: &str) -> (Settings, i32, Ticks) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/lockstep").join(name);
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let header: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    let mut settings: Settings = serde_json::from_value(header["settings"].clone()).unwrap();
    settings.animal_order = serde_json::from_value(header["engine_animal_order"].clone()).unwrap();
    let ticks = lines
        .map(|line| {
            let v: Value = serde_json::from_str(line).unwrap();
            let commands = v["c"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| (c[0].as_u64().unwrap() as usize, c[1].as_u64().unwrap() as u8))
                .collect();
            let caps = v["caps"]
                .as_array()
                .map(|caps| caps.iter().map(|c| c.as_u64().unwrap() as u32).collect())
                .unwrap_or_default();
            (commands, caps)
        })
        .collect();
    (settings, header["seed"].as_i64().unwrap() as i32, ticks)
}

/// Plays the recorded ticks; returns (ticks played, allocations made by enqueue + tick).
fn play(game: &mut Game, ticks: &Ticks) -> (usize, usize) {
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    COUNTING.with(|c| c.set(true));
    let mut played = 0;
    for (commands, caps) in ticks {
        for &(animal, action) in commands {
            game.enqueue(animal, action);
        }
        played += 1;
        if game.tick_replay(caps) {
            break;
        }
    }
    COUNTING.with(|c| c.set(false));
    (played, ALLOCATIONS.load(Ordering::Relaxed) - before)
}

#[test]
fn ticks_do_not_allocate_once_buffers_have_grown() {
    for name in ["competition_mixed_seed1.trace.jsonl", "fast_spawns_useitem_seed4.trace.jsonl"] {
        let (settings, seed, ticks) = load(name);
        let start = Game::new(&settings, seed);
        let mut game = start.clone();
        // First pass: buffers grow, the zookeeper first-step memo and the per-thread scratch
        // space of A* and of the spawn search are filled.
        let (played, first) = play(&mut game, &ticks);
        assert_eq!(played, ticks.len());
        let end_score: Vec<i32> = game.animals.iter().map(|a| a.score).collect();
        // Second pass in the same Game.
        game.clone_from(&start);
        let (played, second) = play(&mut game, &ticks);
        assert_eq!(played, ticks.len());
        assert_eq!(game.animals.iter().map(|a| a.score).collect::<Vec<_>>(), end_score);
        eprintln!("{name}: {played} ticks; allocations: first pass {first}, second pass {second}");
        assert_eq!(second, 0, "{name}: enqueue + tick allocated {second} times in the second pass");
    }
}
