//! `zs-az-explain`: what AlphaZero sees, answers and tries at chosen moments of a recorded game, and
//! what the other bots would do there. Writes the JSON behind `docs/how-the-bots-think.html`.
//!
//! ```text
//! zs-az-explain --model M --replay R --ticks 412,980 [--seat 0] [--sims 0,1,2,4,...] > moments.json
//! ```
//!
//! Needs a simulator replay (`docs/REPLAY_FORMAT.md` with the full engine state): every bot searches from
//! the exact state, so no tracker history is needed. Build with
//! `--features sister,uct,macro,beam`.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Map, Value};
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_az::bot::load_cached;
use zsbot_az::evaluator::NetEvaluator;
use zsbot_az::features::{plane, scalar_names, ACTION_NAMES, N_SCALARS, USE};
use zsbot_az::net::Net;
use zsbot_az::search::{command_for, Eval, Evaluator, Search, SearchConfig, POINTS};
use zsbot_uct::replay::{game_from_state, read_replay};
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::Registry;
use zsbots::obs::{animal_guid, Observation};

/// The network, noting where each try of `me` ends (position and ticks ahead).
struct Watched {
    net: NetEvaluator,
    me: usize,
    root_tick: i32,
    ends: Vec<[i32; 3]>,
}

impl Evaluator for Watched {
    fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
        let a = &game.animals[self.me];
        self.ends.push([a.x, a.y, game.tick - self.root_tick]);
        self.net.evaluate(game, animals, out);
    }
}

/// Where `me` is on every tick when it plays `mine` (engine actions 1-5) on the exact engine while the
/// others play `rest` and then keep going. A capture sends it home, as in the game.
fn follow(game: &Game, me: usize, mine: &[u8], rest: &[Vec<u8>]) -> Vec<[i32; 2]> {
    let mut g = game.clone();
    g.rng = DotNetRandom::new(1);
    let mut out = vec![[g.animals[me].x, g.animals[me].y]];
    for (t, &act) in mine.iter().enumerate() {
        for i in 0..g.animals.len() {
            let act = if i == me { Some(act) } else { rest.get(i).and_then(|r| r.get(t).copied()) };
            if let Some(cmd) = act.filter(|&a| a > 0).and_then(|a| command_for(&g, i, a as usize - 1)) {
                g.enqueue(i, cmd);
            }
        }
        g.tick();
        out.push([g.animals[me].x, g.animals[me].y]);
    }
    out
}

fn round(v: f32) -> f64 {
    (v as f64 * 1000.0).round() / 1000.0
}

/// The network's view, its answers and the search at every number of tries in `sims`; also the main
/// line of every animal at the last of them.
fn alphazero(net: &Arc<Net>, game: &Game, me: usize, sims: &[usize]) -> (Value, Vec<Vec<u8>>) {
    let all: Vec<usize> = (0..game.animals.len()).collect();
    let mut ev = NetEvaluator::new(net.clone());
    let out = ev.forward(game, &all)[me];
    let legal = zsbot_az::features::legal_mask(game, me);
    let (mut planes, mut scalars) = (vec![0.0f32; ev.enc.plane_len()], vec![0.0f32; N_SCALARS]);
    ev.enc.prepare(game);
    ev.enc.encode(game, me, &mut planes, &mut scalars);
    let area = planes.len() / plane::COUNT;
    let layers: Map<String, Value> = plane::NAMES
        .iter()
        .enumerate()
        .map(|(k, n)| (n.to_string(), json!(planes[k * area..(k + 1) * area].iter().map(|&v| round(v)).collect::<Vec<_>>())))
        .collect();
    let numbers: Map<String, Value> = scalar_names().into_iter().zip(&scalars).map(|(n, &v)| (n, json!(round(v)))).collect();
    // `aux` holds `symlog(gain / 500) / 5` for the two gains and a logit for the capture.
    let gain = |v: f32| (500.0 * ((v as f64 * 5.0).abs().exp() - 1.0) * (v as f64).signum()).round();
    let config = SearchConfig { points_w: 10.0, ..SearchConfig::default() };
    let mut steps = Vec::new();
    let (mut ends, mut lines) = (Vec::new(), Vec::new());
    for &n in sims.iter().filter(|&&n| n > 0) {
        let mut w = Watched { net: NetEvaluator::new(net.clone()), me, root_tick: game.tick, ends: Vec::new() };
        let mut root = game.clone();
        root.rng = DotNetRandom::new(1);
        let mut search = Search::new(SearchConfig { sims: n, ..config.clone() }, 1);
        let r = search.run(&root, &all, &mut w, false);
        let s = r.root(me).expect("a searcher");
        // Points per unit of the search's value: `points_w` x return, in units of POINTS.
        let worth: Vec<Value> = (0..ACTION_NAMES.len())
            .map(|a| if s.visits[a] > 0 { json!((s.q[a] as f64 * POINTS / 10.0).round()) } else { Value::Null })
            .collect();
        steps.push(json!({"tries": n, "visits": s.visits, "worth": worth, "depth": round(r.mean_depth), "deepest": r.max_depth}));
        ends = w.ends[1..].to_vec();
        lines = all.iter().map(|&k| search.main_line(k, 3).iter().map(|&(a, _)| a as u8 + 1).collect::<Vec<u8>>()).collect();
    }
    let pri = out.priors(legal);
    let line = follow(game, me, &lines[me], &lines);
    let value = json!({
        "layers": layers,
        "numbers": numbers,
        "legal": (0..ACTION_NAMES.len()).map(|a| legal & (1 << a) != 0).collect::<Vec<_>>(),
        "moves": pri.iter().map(|&p| round(p)).collect::<Vec<_>>(),
        "place": out.placement().iter().map(|&p| round(p)).collect::<Vec<_>>(),
        "points": (out.ret() as f64 * POINTS).round(),
        "gain20": gain(out.aux[0]),
        "gain100": gain(out.aux[1]),
        "caught": round(1.0 / (1.0 + (-out.aux[2]).exp())),
        "search": steps,
        "ends": ends,
        "line": line,
    });
    (value, lines)
}

/// One decision of another bot from the same state (`calls` times, as some build tables on the way).
fn ask(bot: &mut dyn Bot, game: &Game, me: usize, settings: &Settings, calls: usize) -> (Option<u8>, String) {
    let n = game.animals.len();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let obs = Observation::from_game(game, &ids, &ids);
    bot.init(&BotContext { me: ids[me].clone(), tick_ms: 200, settings: settings.clone() });
    let mut act = None;
    for _ in 0..calls {
        act = bot.act_with_truth(&obs, game, Duration::from_millis(150));
    }
    (act, bot.note().unwrap_or_default())
}

fn letters(text: &str) -> Vec<u8> {
    text.chars().map_while(|c| "UDLR*".find(c).map(|i| i as u8 + 1)).collect()
}

fn others(game: &Game, me: usize, settings: &Settings, lines: &[Vec<u8>]) -> Value {
    let mut out = Map::new();
    let mut sister = zsbot_sister::SisterBot::new(zsbot_sister::Mode::Random { seed: 1 });
    let (act, note) = ask(&mut sister, game, me, settings, 2);
    let path: Vec<[i32; 2]> = sister.state().current_path.iter().map(|&(y, x)| [x, y]).collect();
    out.insert("sister".into(), json!({"action": act, "note": note, "path": path}));

    let mut beam = zsbot_beam::BeamBot::new(zsbot_beam::Params { truth: true, ap_rows: 1 << 20, ..Default::default() });
    let (act, note) = ask(&mut beam, game, me, settings, 2);
    let mut plan = letters(note.split_whitespace().nth(1).unwrap_or(""));
    plan.truncate(1);
    plan.extend_from_slice(beam.plan_rest());
    out.insert("beam".into(), json!({"action": act, "note": note, "path": follow(game, me, &plan, lines), "use": plan.iter().position(|&a| a as usize == USE + 1)}));

    let mut registry = Registry::with_builtins();
    zsbot_uct::register(&mut registry);
    zsbot_macro::register(&mut registry);
    for (name, spec) in [
        ("uct", "uct:truth=1,drain=1,slot=1,terr=1,scav_decay=0.98,scav_frac=0.9,ap_rows=100000"),
        ("macro", "macro:truth=1"),
    ] {
        let mut bot = registry.make_spec(spec, 1).expect("bot spec");
        let (act, note) = ask(bot.as_mut(), game, me, settings, 2);
        let mut row = json!({"action": act, "note": note});
        if let Some(line) = note.split("pv=").nth(1).filter(|_| name == "uct") {
            row["path"] = json!(follow(game, me, &letters(line), lines));
        }
        out.insert(name.into(), row);
    }
    Value::Object(out)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned());
    let need = |flag: &str| get(flag).ok_or(format!("{flag} is needed (see the module docs)"));
    let list = |s: &str| s.split(',').map(|x| x.trim().parse::<usize>().map_err(|e| format!("{x}: {e}"))).collect::<Result<Vec<_>, _>>();
    let net = load_cached(&need("--model")?)?;
    let ticks = list(&need("--ticks")?)?;
    let me: usize = get("--seat").map_or(Ok(0), |s| s.parse().map_err(|e| format!("--seat: {e}")))?;
    let sims = list(&get("--sims").unwrap_or("1,2,4,8,16,32,64,100,150,200,300,400,500,650".into()))?;
    let lines = read_replay(&need("--replay")?)?;
    let settings = Settings::competition();
    let seed = lines[0]["seed"].as_i64().unwrap_or(0) as i32;
    let mut moments = Vec::new();
    for t in ticks {
        let line = lines[1..].iter().find(|l| l["state"]["tick"] == t).ok_or(format!("no tick {t} in the replay"))?;
        let state = &line["state"];
        let game = game_from_state(&settings, seed, state);
        eprintln!("tick {t}: {}", line["note"][me.to_string()]);
        let (az, plans) = alphazero(&net, &game, me, &sims);
        moments.push(json!({
            "tick": t,
            "seed": seed,
            "me": me,
            "cells": state["cells"],
            "animals": state["animals"].as_array().map(|v| v.iter().map(|a| json!({
                "x": a["x"], "y": a["y"], "score": a["score"], "held": a["held"], "active": a["active"], "streak": a["streak_mult"],
            })).collect::<Vec<_>>()),
            "zookeepers": state["zookeepers"].as_array().map(|v| v.iter().map(|z| json!({"x": z["x"], "y": z["y"], "target": z["target"]})).collect::<Vec<_>>()),
            "next_power_up": state["ticks_until_powerup"],
            "alphazero": az,
            "others": others(&game, me, &settings, &plans),
        }));
    }
    println!("{}", json!({"players": lines[0]["players"], "moments": moments}));
    Ok(())
}
