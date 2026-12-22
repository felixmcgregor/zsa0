//! Smoke tests: the all-pairs table agrees with plain BFS, and the bot plays a short game
//! deterministically in fixed-work mode.

use std::time::Duration;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_beam::grid::{AllPairs, Grid};
use zsbot_beam::{BeamBot, Params};
use zsbots::bot::{Bot, BotContext};
use zsbots::obs::{animal_guid, Observation};

#[test]
fn all_pairs_matches_bfs() {
    let game = Game::new(&Settings::competition(), 4321);
    let mut grid = Grid::new(&game.shared);
    let mut ap = AllPairs::new(&grid);
    while !ap.ready() {
        ap.advance(&grid, 97);
    }
    let mut dist = Vec::new();
    let walkable: Vec<usize> = (0..grid.n).filter(|&c| grid.trav[c]).collect();
    for &src in walkable.iter().step_by(walkable.len() / 7) {
        grid.distances(src, &mut dist);
        for &dst in &walkable {
            assert_eq!(ap.d(src, dst), dist[dst], "distance {src} -> {dst}");
        }
    }
}

fn play(seed: i32, ticks: usize) -> (Vec<Option<u8>>, i64) {
    let settings = Settings::competition();
    let mut game = Game::new(&settings, seed);
    let ids: Vec<String> = (0..game.animals.len()).map(animal_guid).collect();
    let mut bot = BeamBot::new(Params {
        iters: 1500,
        depth: 20,
        seed: 3,
        ..Params::default()
    });
    bot.init(&BotContext {
        me: ids[0].clone(),
        tick_ms: 200,
        settings: settings.clone(),
    });
    let mut actions = Vec::new();
    for _ in 0..ticks {
        if game.tick() {
            break;
        }
        let obs = Observation::from_game(&game, &ids, &ids);
        let a = bot.act(&obs, Duration::from_millis(150));
        actions.push(a);
        if let Some(a) = a {
            game.enqueue(0, a);
        }
    }
    (actions, game.animals[0].score as i64)
}

#[test]
fn fixed_work_is_deterministic_and_scores() {
    let (a1, s1) = play(99, 80);
    let (a2, s2) = play(99, 80);
    assert_eq!(a1, a2);
    assert_eq!(s1, s2);
    assert!(a1.iter().any(|a| a.is_some()), "the bot never sent a command");
    assert!(s1 > 0, "no points in 80 ticks against idle opponents");
}
