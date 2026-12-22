//! `zs-uct-probe REPLAY --tick T --seat S [--spec SPEC] [--ascii R]`: rebuilds the engine
//! state of tick `T` from an arena replay and runs the bot `SPEC` (default
//! `builtin:uct:iters=4000`) on it from the true state (`truth=1` is added), printing its
//! decision note. Also checks that the rebuilt state reproduces tick `T + 1` of the replay
//! (positions of all zookeepers) when every animal repeats the move it really made.
//!
//! `--tracker`: also runs the bot as in a game: the replay's observation stream for ticks
//! `0..=T` goes through the bot's tracker (our reply each tick = the command the replay shows
//! we used), then the bot searches from the tracker's roots; prints the tracker's view of the
//! hidden state next to the truth.
//!
//! `zs-uct-probe REPLAY --seat S --gap K [--spec SPEC]`: the tracker gap at the decision level.
//! The replay's observation stream goes through the bot's tracker; every `K` ticks the bot
//! decides from its tracker roots, from the true state (`truth=1`) and from the true state
//! with another seed; prints how often the tracker decision equals the truth decision next to
//! how often two truth decisions agree (the search's own noise).

use std::time::Duration;
use zooscape::engine::game::cell;
use zooscape::engine::settings::Settings;
use zsbot_uct::replay::{game_from_state, read_replay};
use zsbots::bot::{Bot, BotContext};
use zsbots::obs::{animal_guid, Observation};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut path = None;
    let mut tick = 0i32;
    let mut seat = 0usize;
    let mut spec = "builtin:uct:iters=4000".to_string();
    let mut ascii = 6i32;
    let mut use_tracker = false;
    let mut gap = 0usize;
    let mut k = 1;
    while k < args.len() {
        match args[k].as_str() {
            "--tick" => {
                tick = args[k + 1].parse().unwrap();
                k += 1;
            }
            "--seat" => {
                seat = args[k + 1].parse().unwrap();
                k += 1;
            }
            "--spec" => {
                spec = args[k + 1].clone();
                k += 1;
            }
            "--ascii" => {
                ascii = args[k + 1].parse().unwrap();
                k += 1;
            }
            "--tracker" => use_tracker = true,
            "--gap" => {
                gap = args[k + 1].parse().unwrap();
                k += 1;
            }
            p => path = Some(p.to_string()),
        }
        k += 1;
    }
    let path = path.expect("replay path");
    let lines = read_replay(&path).expect("replay");
    let header = &lines[0];
    let seed = header["seed"].as_i64().expect("seed") as i32;
    let mut settings = Settings::competition();
    if let Some(m) = header["settings"].get("MaxTicks").and_then(|v| v.as_i64()) {
        settings.max_ticks = m as i32;
    }
    let states: Vec<&serde_json::Value> = lines[1..].iter().map(|l| &l["state"]).collect();
    if gap > 0 {
        let n = states[0]["animals"].as_array().map(|a| a.len()).unwrap_or(4);
        let ids: Vec<String> = (0..n).map(animal_guid).collect();
        let names: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
        run_gap(&spec, &settings, seed, &states, seat, gap, &ids, &names);
        return;
    }
    let at = |t: i32| states.iter().position(|s| s["tick"].as_i64() == Some(t as i64));
    let ti = at(tick).expect("tick not in replay");
    let game = game_from_state(&settings, seed, states[ti]);
    let n = game.animals.len();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let names: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();

    // Consistency check against tick T + 1.
    if let Some(tn) = at(tick + 1) {
        let next = states[tn];
        let mut g = game.clone();
        for (i, a) in g.animals.clone().iter().enumerate() {
            let na = &next["animals"][i];
            let (nx, ny) = (na["x"].as_i64().unwrap() as i32, na["y"].as_i64().unwrap() as i32);
            let (w, h) = (g.width(), g.height());
            let mut action = None;
            for d in 1..=4u8 {
                let (dx, dy) = match d {
                    1 => (0, -1),
                    2 => (0, 1),
                    3 => (-1, 0),
                    _ => (1, 0),
                };
                if ((a.x + dx + w) % w, (a.y + dy + h) % h) == (nx, ny) {
                    action = Some(d);
                }
            }
            if let Some(d) = action {
                g.enqueue(i, d);
            }
        }
        g.tick();
        let want: Vec<(i64, i64)> = next["zookeepers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|z| (z["x"].as_i64().unwrap(), z["y"].as_i64().unwrap()))
            .collect();
        let got: Vec<(i64, i64)> = g.zookeepers.iter().map(|z| (z.x as i64, z.y as i64)).collect();
        println!(
            "check tick {}: zookeepers replay {:?} rebuilt {:?} {}",
            tick + 1,
            want,
            got,
            if want == got { "OK" } else { "MISMATCH" }
        );
    }

    // ASCII view around us.
    let me = &game.animals[seat];
    println!(
        "tick {tick} seat {seat} at ({},{}) score {} streak {} held {:?} active {:?}",
        me.x, me.y, me.score, me.streak_mult, me.held, me.active
    );
    for z in &game.zookeepers {
        println!("  zookeeper ({},{}) target {:?} counter {}", z.x, z.y, z.target, z.ticks_since_target);
    }
    let (w, h) = (game.width(), game.height());
    for dy in -ascii..=ascii {
        let mut row = String::new();
        for dx in -ascii..=ascii {
            let (x, y) = ((me.x + dx + w) % w, (me.y + dy + h) % h);
            let mut ch = match game.cell(x, y) {
                cell::WALL => '#',
                cell::PELLET => '.',
                cell::POWER_PELLET => 'P',
                cell::CHAMELEON_CLOAK => 'C',
                cell::SCAVENGER => 'S',
                cell::BIG_MOOSE_JUICE => 'J',
                cell::ANIMAL_SPAWN => 'o',
                cell::ZOOKEEPER_SPAWN => 'z',
                _ => ' ',
            };
            for (i, a) in game.animals.iter().enumerate() {
                if (a.x, a.y) == (x, y) {
                    ch = char::from_digit(i as u32, 10).unwrap();
                }
            }
            for z in &game.zookeepers {
                if (z.x, z.y) == (x, y) {
                    ch = 'Z';
                }
            }
            row.push(ch);
            row.push(' ');
        }
        println!("  {row}");
    }

    // The bot on the true state.
    let full_spec = if spec.contains("truth=") {
        spec.clone()
    } else if spec.contains(':') && spec.matches(':').count() >= 2 {
        format!("{spec},truth=1")
    } else {
        format!("{spec}:truth=1")
    };
    let registry = zsbot_uct::registry();
    let mut bot = registry.make_spec(&full_spec, 1).expect("spec");
    bot.init(&BotContext { me: ids[seat].clone(), tick_ms: 200, settings: settings.clone() });
    let obs = Observation::from_game(&game, &ids, &names);
    let t0 = std::time::Instant::now();
    let action = bot.act_with_truth(&obs, &game, Duration::from_millis(150));
    println!(
        "{full_spec}: action {:?} in {:.1} ms\n  note: {}",
        action,
        t0.elapsed().as_secs_f64() * 1000.0,
        bot.note().unwrap_or_default()
    );
    println!("  replay note: {}", lines[ti + 1]["note"][seat.to_string()]);

    if use_tracker {
        run_tracker(&spec, &settings, seed, &states, ti, seat, &ids, &names, &game);
    }
}

/// The command seat `seat` used in the tick after state `t` (what the engine shows).
fn used_command(states: &[&serde_json::Value], t: usize, seat: usize) -> Option<u8> {
    let a = &states.get(t + 1)?["animals"][seat];
    a["last_cmd"].as_u64().filter(|&c| (1..=5).contains(&c)).map(|c| c as u8)
}

#[allow(clippy::too_many_arguments)]
fn run_tracker(
    spec: &str,
    settings: &Settings,
    seed: i32,
    states: &[&serde_json::Value],
    ti: usize,
    seat: usize,
    ids: &[String],
    names: &[String],
    truth: &zooscape::engine::game::Game,
) {
    let (name, params) = zsbots::bots::parse_builtin_spec(spec).expect("spec");
    let args = zsbots::bots::BotArgs { name, params, seed: 1 };
    let p = zsbot_uct::Params::from_args(&args).expect("params");
    let mut bot = zsbot_uct::UctBot::new(p);
    bot.init(&BotContext { me: ids[seat].clone(), tick_ms: 200, settings: settings.clone() });
    let mut last = None;
    // The engine publishes nothing before tick 1.
    for t in 1..ti {
        let g = game_from_state(settings, seed, states[t]);
        let obs = Observation::from_game(&g, ids, names);
        bot.feed(&obs, last);
        last = used_command(states, t, seat);
    }
    bot.set_last_reply(last);
    let obs = Observation::from_game(truth, ids, names);
    let t0 = std::time::Instant::now();
    let action = bot.act(&obs, Duration::from_millis(150));
    println!(
        "tracker run {spec}: action {:?} in {:.1} ms\n  note: {}",
        action,
        t0.elapsed().as_secs_f64() * 1000.0,
        bot.note().unwrap_or_default()
    );
    let tr = bot.tracker().expect("tracker");
    let root = tr.root();
    println!("  tracking {} p_late {:.3}", tr.is_tracking(), tr.p_late());
    for (i, (a, b)) in truth.animals.iter().zip(root.animals.iter()).enumerate() {
        println!(
            "  animal {i}: truth ({},{}) dir {} streak {:.1} missed {} held {:?} q {} last {:?} | tracker ({},{}) dir {} streak {:.1} missed {} held {:?} q {} last {:?}",
            a.x, a.y, a.dir, a.streak_mult, a.streak_missed, a.held, a.queue.len(), a.last_cmd.map(|c| c.action),
            b.x, b.y, b.dir, b.streak_mult, b.streak_missed, b.held, b.queue.len(), b.last_cmd.map(|c| c.action)
        );
    }
    for (a, b) in truth.zookeepers.iter().zip(root.zookeepers.iter()) {
        println!(
            "  zookeeper truth ({},{}) target {:?} counter {} | tracker ({},{}) target {:?} counter {}",
            a.x, a.y, a.target, a.ticks_since_target, b.x, b.y, b.target, b.ticks_since_target
        );
    }
    println!("  {}", tr.diagnostics());
}

/// A bot from `spec` with parameters overridden by `extra`.
fn make_bot(spec: &str, extra: &[(&str, String)]) -> zsbot_uct::UctBot {
    let (name, mut params) = zsbots::bots::parse_builtin_spec(spec).expect("spec");
    for (k, v) in extra {
        params.insert(k.to_string(), v.clone());
    }
    let args = zsbots::bots::BotArgs { name, params, seed: 1 };
    zsbot_uct::UctBot::new(zsbot_uct::Params::from_args(&args).expect("params"))
}

#[allow(clippy::too_many_arguments)]
fn run_gap(
    spec: &str,
    settings: &Settings,
    seed: i32,
    states: &[&serde_json::Value],
    seat: usize,
    every: usize,
    ids: &[String],
    names: &[String],
) {
    let ctx = BotContext { me: ids[seat].clone(), tick_ms: 200, settings: settings.clone() };
    let mut tb = make_bot(spec, &[]);
    let mut ta = make_bot(spec, &[("truth", "1".to_string())]);
    let mut tc = make_bot(spec, &[("truth", "1".to_string()), ("seed", "987654321".to_string())]);
    tb.init(&ctx);
    ta.init(&ctx);
    tc.init(&ctx);
    let first = |b: &zsbot_uct::UctBot| b.note().and_then(|n| n.chars().next()).unwrap_or('?');
    let budget = Duration::from_millis(150);
    let (mut n, mut same_tt, mut same_aa, mut same_ta_c) = (0u32, 0u32, 0u32, 0u32);
    let mut last = None;
    for t in 1..states.len().saturating_sub(1) {
        let g = game_from_state(settings, seed, states[t]);
        let obs = Observation::from_game(&g, ids, names);
        if t % every == 0 {
            tb.set_last_reply(last);
            tb.act(&obs, budget);
            ta.act_with_truth(&obs, &g, budget);
            tc.act_with_truth(&obs, &g, budget);
            let (x, y, z) = (first(&tb), first(&ta), first(&tc));
            n += 1;
            same_tt += (x == y) as u32;
            same_aa += (y == z) as u32;
            same_ta_c += (x == z) as u32;
        } else {
            tb.feed(&obs, last);
        }
        last = used_command(states, t, seat);
    }
    println!(
        "gap {spec} seat {seat}: {n} decisions; tracker==truth {:.3} tracker==truth(seed 2) {:.3} truth==truth(seed 2) {:.3}",
        same_tt as f64 / n.max(1) as f64,
        same_ta_c as f64 / n.max(1) as f64,
        same_aa as f64 / n.max(1) as f64
    );
}
