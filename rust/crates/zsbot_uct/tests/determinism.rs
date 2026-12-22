//! Fixed-work mode is deterministic given the seed: two bots with the same spec, fed the same
//! observation stream, send the same commands; and the search never proposes standing still
//! without a zookeeper nearby.

use std::time::Duration;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_uct::search::legal_mask;
use zsbot_uct::{Params, UctBot};
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::{parse_builtin_spec, BotArgs};
use zsbots::obs::{animal_guid, Observation};

fn bot(spec: &str) -> UctBot {
    let (name, params) = parse_builtin_spec(spec).unwrap();
    UctBot::new(Params::from_args(&BotArgs { name, params, seed: 1 }).unwrap())
}

/// Plays `ticks` ticks with our bot in seat 0 (the others repeat their spawn-time command)
/// and returns our replies.
fn play(spec: &str, seed: i32, ticks: usize) -> Vec<Option<u8>> {
    let mut settings = Settings::competition();
    settings.max_ticks = 300;
    let mut game = Game::new(&settings, seed);
    let n = game.animals.len();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let names: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
    let mut b = bot(spec);
    b.init(&BotContext { me: ids[0].clone(), tick_ms: 200, settings: settings.clone() });
    let mut out = Vec::new();
    for t in 0..ticks {
        for i in 1..n {
            if t == 0 {
                game.enqueue(i, 1 + (i as u8 % 4));
            }
        }
        if let Some(Some(a)) = out.last() {
            game.enqueue(0, *a);
        }
        game.tick();
        let obs = Observation::from_game(&game, &ids, &names);
        out.push(b.act(&obs, Duration::from_millis(150)));
    }
    out
}

#[test]
fn fixed_work_is_deterministic() {
    let a = play("builtin:uct:iters=150,seed=11", 7, 40);
    let b = play("builtin:uct:iters=150,seed=11", 7, 40);
    assert_eq!(a, b);
    assert!(a.iter().any(|r| r.is_some()), "the bot never sent a command: {a:?}");
}

#[test]
fn no_stay_without_zookeeper() {
    let settings = Settings::competition();
    let game = Game::new(&settings, 3);
    let grid = zsbot_uct::grid::Grid::new(&game.shared);
    for me in 0..game.animals.len() {
        let mask = legal_mask(&game, me, &grid, 4);
        let a = &game.animals[me];
        let near = game.zookeepers.iter().any(|z| (z.x - a.x).abs() + (z.y - a.y).abs() <= 4);
        let pos = grid.idx(a.x, a.y);
        for k in 0..4 {
            if mask & (1 << k) != 0 && !near {
                assert_ne!(grid.nbr[pos][k] as usize, pos, "animal {me}: stay offered without a zookeeper");
            }
        }
        assert_ne!(mask & 0x0f, 0, "animal {me}: no move at all");
    }
}

const GRAFT: &str = "drain=1,slot=1,terr=1,scav_decay=0.98";

#[test]
fn graft_is_deterministic_and_plays() {
    let spec = format!("builtin:uct:iters=100,seed=11,{GRAFT}");
    let a = play(&spec, 7, 40);
    assert_eq!(a, play(&spec, 7, 40));
    assert!(a.iter().any(|r| r.is_some()));
}

/// Our commands are applied a tick late for as long as a backlog exists. Feeds the bot a stream
/// in which one command misses its tick, and returns the longest our queue ever stayed backed up.
fn backlog_ticks(spec: &str) -> usize {
    let mut settings = Settings::competition();
    settings.max_ticks = 300;
    let mut game = Game::new(&settings, 7);
    let n = game.animals.len();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let names: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
    let mut b = bot(spec);
    b.init(&BotContext { me: ids[0].clone(), tick_ms: 200, settings: settings.clone() });
    let (mut held_back, mut reply, mut backlog) = (None, None, 0);
    for t in 0..60 {
        for i in 1..n {
            if t == 0 {
                game.enqueue(i, 1 + (i as u8 % 4));
            }
        }
        if let Some(a) = held_back.take() {
            game.enqueue(0, a);
        }
        if (20..30).contains(&t) && backlog == 0 && reply.is_some() {
            held_back = reply; // misses this tick
        } else if let Some(a) = reply {
            game.enqueue(0, a);
        }
        if t >= 30 && !game.animals[0].queue.is_empty() && game.animals[0].queue.len() > 1 {
            backlog += 1;
        }
        game.tick();
        let obs = Observation::from_game(&game, &ids, &names);
        reply = b.act(&obs, Duration::from_millis(150));
    }
    backlog
}

#[test]
fn drain_clears_a_backlog() {
    let without = backlog_ticks("builtin:uct:iters=60,seed=11");
    let with = backlog_ticks("builtin:uct:iters=60,seed=11,drain=1");
    assert!(without > 20, "the scenario no longer makes a backlog: {without}");
    assert!(with <= 2, "backlog with drain: {with} ticks (without: {without})");
}

/// The next-spawn race map against a direct evaluation of the engine's spawn rule.
#[test]
fn race_map_matches_the_spawn_rule() {
    use zsbot_uct::territory::{race_map, AllPairs};
    let settings = Settings::competition();
    let mut game = Game::new(&settings, 3);
    let grid = zsbot_uct::grid::Grid::new(&game.shared);
    let mut ap = AllPairs::new(&grid);
    while !ap.ready() {
        ap.advance(&grid, 100);
    }
    // Free cells for the four animals.
    let free: Vec<usize> = (0..grid.n).filter(|&c| grid.trav[c]).collect();
    for i in 0..game.animals.len() {
        let (x, y) = grid.xy(free[(i * 397 + 50) % free.len()]);
        game.animals[i].x = x;
        game.animals[i].y = y;
    }
    let opp: Vec<(i32, i32)> = game.animals[1..].iter().map(|a| (a.x, a.y)).collect();
    let mut out = Vec::new();
    race_map(&ap, &grid, &game, &opp, &mut out);
    let me = grid.idx(game.animals[0].x, game.animals[0].y);
    let (mut win, mut total) = (0.0, 0.0);
    for c in game.shared.spawn_cells.iter().map(|&c| c as usize) {
        let (x, y) = grid.xy(c);
        if !game.is_valid_power_up_spawn_point_literal(x, y) || !grid.trav[c] {
            continue;
        }
        total += 1.0;
        let mine = ap.d(me, c);
        let theirs = opp.iter().map(|&(ox, oy)| ap.d(grid.idx(ox, oy), c)).min().unwrap();
        win += if mine < theirs { 1.0 } else if mine == theirs { 0.5 } else { 0.0 };
    }
    assert!(total > 0.0);
    assert!((out[me] as f64 - win / total).abs() < 1e-5, "{} vs {}", out[me], win / total);
}
