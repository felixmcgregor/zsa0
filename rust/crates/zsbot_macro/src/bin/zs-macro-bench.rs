//! `zs-macro-bench [spec] [--seeds N] [--ms N]`: calibration of the `macro` bot's search. Plays
//! games with greedy animals to get positions at ticks 100, 400, 800, 1200 and 1600, plans from
//! each with the given spec (default `macro`, wall clock `--ms`, default 150) and prints the work
//! done per decision (expansions, simulated ticks) and the think time.

use std::time::Duration;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::Registry;
use zsbots::obs::{animal_guid, Observation};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut spec = "macro".to_string();
    let mut seeds = 4;
    let mut ms = 150u64;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => {
                seeds = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--ms" => {
                ms = args[i + 1].parse().unwrap();
                i += 1;
            }
            s => spec = s.to_string(),
        }
        i += 1;
    }
    let settings = Settings::competition();
    let reg = Registry::with_builtins();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let names: Vec<String> = (0..4).map(|k| format!("b{k}")).collect();
    let mut rows = Vec::new();
    for seed in 1..=seeds {
        let mut game = Game::new(&settings, 9000 + seed);
        let t = std::time::Instant::now();
        let m = zsbot_macro::map::MapInfo::new(game.width(), game.height(), &game.cells);
        println!("seed {seed}: map build {:.1} ms ({} nodes)", t.elapsed().as_secs_f64() * 1000.0, m.n);
        let mut drivers: Vec<Box<dyn Bot>> = (0..4).map(|k| reg.make_spec("greedy", k as u64).unwrap()).collect();
        for (k, d) in drivers.iter_mut().enumerate() {
            d.init(&BotContext { me: ids[k].clone(), tick_ms: 200, settings: settings.clone() });
        }
        let checkpoints = [100, 400, 800, 1200, 1600];
        let mut bot = zsbot_macro::MacroBot::new(
            zsbot_macro::Params::from_args(&{
                let (name, params) = zsbots::bots::parse_builtin_spec(&spec).unwrap();
                zsbots::bots::BotArgs { name, params, seed: 1 }
            })
            .unwrap(),
        );
        bot.init(&BotContext { me: ids[0].clone(), tick_ms: 200, settings: settings.clone() });
        while game.tick < 1601 {
            let obs = Observation::from_game(&game, &ids, &names);
            if game.tick > 0 {
                for (k, d) in drivers.iter_mut().enumerate() {
                    if let Some(a) = d.act(&obs, Duration::from_millis(150)) {
                        game.enqueue(k, a);
                    }
                }
            }
            if checkpoints.contains(&game.tick) {
                let _ = bot.decide_from(game.clone(), 0, Duration::from_millis(ms));
                let (it, st, t) = bot.last_work();
                println!("seed {seed} tick {:4}: expansions {it:5} sim ticks {st:7} think {t:6.1} ms  ({:.0} sim ticks/ms)", game.tick, st as f64 / t.max(0.001));
                rows.push((it, st, t));
            }
            game.tick();
        }
    }
    let n = rows.len() as f64;
    let it = rows.iter().map(|r| r.0 as f64).sum::<f64>() / n;
    let st = rows.iter().map(|r| r.1 as f64).sum::<f64>() / n;
    let t = rows.iter().map(|r| r.2).sum::<f64>() / n;
    println!("mean: expansions {it:.0} sim ticks {st:.0} think {t:.1} ms ({:.0} sim ticks/ms) spec {spec}", st / t);
}
