//! Adversarial review (search and systems lens): `builtin:az` as a bot — tracker use and the
//! send-nothing rule end to end, determinism, fixed-work mode, failure handling.
//!
//! Needs the smoke model `runs/az/smoke/best.safetensors` (tests are skipped without it).
//! `cargo test --release -p zsbot_az --test review_sys_bot -- --nocapture --test-threads=1`

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use zooscape::engine::game::{action, Game};
use zooscape::engine::settings::Settings;
use zsbot_az::features::{ACTION_NAMES, USE};
use zsbots::bot::{Bot, BotContext};
use zsbots::obs::{animal_guid, Observation};
use zsbots::rng::Rng64;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../runs/az/smoke/best.safetensors");

fn have_model() -> bool {
    let ok = Path::new(MODEL).exists();
    if !ok {
        eprintln!("skipped: no model at {MODEL}");
    }
    ok
}

fn az(params: &str, seed: u64) -> Box<dyn Bot> {
    zsbot_az::registry().make_spec(&format!("builtin:az:model={MODEL},{params}"), seed).expect("az spec")
}

fn ctx(i: usize, settings: &Settings) -> BotContext {
    BotContext { me: animal_guid(i), tick_ms: 200, settings: settings.clone() }
}

/// `(intended action, sent as nothing)` from the bot's note (`az up(keep) ...`).
fn parse_note(note: &str) -> (usize, bool) {
    let word = note.split_whitespace().nth(1).expect("note");
    let keep = word.ends_with("(keep)");
    let name = word.trim_end_matches("(keep)");
    (ACTION_NAMES.iter().position(|&n| n == name).unwrap_or_else(|| panic!("note {note}")), keep)
}

struct Outcome {
    cmds: Vec<Option<u8>>,
    /// Decisions sent as nothing while the engine's effective command was not the intended one.
    bad_keep: Vec<String>,
    /// Explicit commands that are not the intended action.
    bad_send: Vec<String>,
    /// Ticks at which our queue still held a command at observation time (excluding a command
    /// we delayed on purpose for that very tick).
    backlog_ticks: usize,
    delays: usize,
    keeps: usize,
    sims: Vec<usize>,
    /// Ticks in which our animal moved in the direction opposite to its previous move.
    reversals: usize,
    /// Longest run of consecutive backlog ticks.
    longest_backlog: usize,
    score: i32,
    /// Decisions to use the held item, and decisions taken while the engine would repeat UseItem.
    uses: usize,
    after_use: usize,
    /// Per move: (mean simulation depth, max simulation depth) from the note.
    depth: Vec<(f32, u32)>,
}

/// Plays `ticks` ticks: az in seat 0, greedy elsewhere, all replies on time except that every
/// `delay_every`-th reply of az reaches the engine one tick late (enqueued after the next tick,
/// as a reply that arrives while that tick is processed). Checks every az decision against the
/// true engine state.
fn play(params: &str, seed: i32, ticks: i32, delay_every: Option<i32>) -> Outcome {
    play_with(params, seed, ticks, &|t| delay_every.is_some_and(|k| t % k == 0))
}

fn opposite(a: u8, b: u8) -> bool {
    matches!((a, b), (1, 2) | (2, 1) | (3, 4) | (4, 3))
}

fn play_with(params: &str, seed: i32, ticks: i32, delay_at: &dyn Fn(i32) -> bool) -> Outcome {
    play_inner(MODEL, params, seed, ticks, delay_at)
}

fn play_inner(model: &str, params: &str, seed: i32, ticks: i32, delay_at: &dyn Fn(i32) -> bool) -> Outcome {
    let settings = Settings::competition();
    let mut game = Game::new(&settings, seed);
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let nicks: Vec<String> = (0..4).map(|i| format!("p{i}")).collect();
    let az_bot = zsbot_az::registry().make_spec(&format!("builtin:az:model={model},{params}"), 7).expect("az spec");
    let mut bots: Vec<Box<dyn Bot>> = vec![az_bot];
    for i in 1..4 {
        bots.push(zsbot_az::registry().make_spec("greedy", 100 + i as u64).unwrap());
    }
    for (i, b) in bots.iter_mut().enumerate() {
        b.init(&ctx(i, &settings));
    }
    game.tick();
    let mut out = Outcome {
        cmds: vec![],
        bad_keep: vec![],
        bad_send: vec![],
        backlog_ticks: 0,
        delays: 0,
        keeps: 0,
        sims: vec![],
        reversals: 0,
        longest_backlog: 0,
        score: 0,
        uses: 0,
        after_use: 0,
        depth: vec![],
    };
    let mut delayed: Option<u8> = None;
    let mut rng = Rng64::new(seed as u64);
    let mut order: Vec<usize> = (0..4).collect();
    let mut prev_move: Option<u8> = None;
    let mut run = 0usize;
    while !game.game_over && game.tick < ticks {
        let obs = Observation::from_game(&game, &ids, &nicks);
        // The delayed reply of the previous state arrives during this tick's processing.
        let just_delayed = delayed.is_some();
        if let Some(c) = delayed.take() {
            game.enqueue(0, c);
        }
        if !game.animals[0].queue.is_empty() && !(just_delayed && game.animals[0].queue.len() == 1) {
            out.backlog_ticks += 1;
            run += 1;
            out.longest_backlog = out.longest_backlog.max(run);
        } else {
            run = 0;
        }
        let mut cmds: Vec<Option<u8>> = Vec::new();
        for b in bots.iter_mut() {
            cmds.push(b.act(&obs, Duration::from_secs(1000)));
        }
        let note = bots[0].note().expect("az note");
        let (intended, keep) = parse_note(&note);
        if let Some(s) = note.split_whitespace().find_map(|w| w.strip_prefix("sims=")) {
            out.sims.push(s.parse().unwrap());
        }
        if let Some((m, x)) = note.split_whitespace().find_map(|w| w.strip_prefix('d').and_then(|r| r.split_once('/'))) {
            if let (Ok(m), Ok(x)) = (m.parse::<f32>(), x.parse::<u32>()) {
                out.depth.push((m, x));
            }
        }
        let an = &game.animals[0];
        let effective = an.queue.back().or(an.last_cmd.as_ref()).map(|c| c.action);
        out.uses += (intended == USE) as usize;
        out.after_use += (effective == Some(action::USE_ITEM)) as usize;
        if keep {
            out.keeps += 1;
            // az-fix: a keep may now also drain a queued UseItem (late reply), so the intended
            // command is compared like any other (it used to be `intended == USE` => bad).
            let want = if intended == USE { action::USE_ITEM } else { intended as u8 + 1 };
            if cmds[0].is_some() || effective != Some(want) {
                out.bad_keep.push(format!("tick {}: intended {} keep, engine effective {:?}, queue {:?}", game.tick, ACTION_NAMES[intended], effective, an.queue));
            }
        } else {
            let want = if intended == USE { action::USE_ITEM } else { intended as u8 + 1 };
            if cmds[0] != Some(want) {
                out.bad_send.push(format!("tick {}: intended {} sent {:?}", game.tick, ACTION_NAMES[intended], cmds[0]));
            }
        }
        out.cmds.push(cmds[0]);
        let delay_now = delay_at(game.tick) && cmds[0].is_some();
        rng.shuffle(&mut order);
        for &i in &order {
            if let Some(c) = cmds[i] {
                if i == 0 && delay_now {
                    delayed = Some(c);
                    out.delays += 1;
                } else {
                    game.enqueue(i, c);
                }
            }
        }
        let before = (game.animals[0].x, game.animals[0].y);
        game.tick();
        let a0 = &game.animals[0];
        if (a0.x, a0.y) != before && !a0.on_spawn() {
            if prev_move.is_some_and(|p| opposite(p, a0.dir)) {
                out.reversals += 1;
            }
            prev_move = Some(a0.dir);
        }
    }
    out.score = game.animals[0].score;
    out
}

/// Defect suspected: the bot feeds the tracker the wrong `my_last_action`, or decides "send
/// nothing" from a tracker root whose own queue/last command is wrong, so that the engine keeps
/// applying a different command than the one the search chose. Checked against the true state
/// at every decision, with every reply on time.
#[test]
fn send_nothing_matches_the_true_engine_state_with_punctual_replies() {
    if !have_model() {
        return;
    }
    let o = play("sims=8,ms=100000", 4242, 2000, None);
    println!(
        "punctual: {} decisions, {} sent as nothing, {} UseItem decisions, {} decisions after a UseItem, bad keep {}, bad send {}, backlog ticks {}",
        o.cmds.len(), o.keeps, o.uses, o.after_use, o.bad_keep.len(), o.bad_send.len(), o.backlog_ticks
    );
    for l in o.bad_keep.iter().chain(&o.bad_send).take(10) {
        println!("  {l}");
    }
    assert!(o.keeps > 50, "the rule was hardly exercised");
    assert!(o.bad_keep.is_empty() && o.bad_send.is_empty());
    assert_eq!(o.backlog_ticks, 0);
}

/// The same with one reply in 23 arriving a tick late (a backlog forms in the engine queue):
/// the tracker must model the late command so that "send nothing" still means "the engine
/// applies what the search chose", and the backlog must drain at the next send-nothing.
#[test]
fn send_nothing_matches_the_true_engine_state_with_late_replies() {
    if !have_model() {
        return;
    }
    let o = play("sims=8,ms=100000", 4243, 600, Some(23));
    let p = play("sims=8,ms=100000", 4243, 600, None);
    println!(
        "late every 23: {} decisions, {} delayed, {} sent as nothing, bad keep {}, bad send {}, backlog ticks {} (longest run {}), reversals {} (punctual run: {}), score {} (punctual: {})",
        o.cmds.len(), o.delays, o.keeps, o.bad_keep.len(), o.bad_send.len(), o.backlog_ticks, o.longest_backlog, o.reversals, p.reversals, o.score, p.score
    );
    for l in o.bad_keep.iter().chain(&o.bad_send).take(12) {
        println!("  {l}");
    }
    assert!(o.delays >= 10);
    assert!(o.bad_keep.is_empty(), "{} keep decisions while the engine applies something else", o.bad_keep.len());
    assert!(o.bad_send.is_empty());
    assert!(o.backlog_ticks <= 3 * o.delays, "backlog did not drain: {} ticks for {} late replies", o.backlog_ticks, o.delays);
}

/// The same failure mode at the play-time budget (time-limited search, ~100-300 simulations
/// per move instead of 8). Slow: 600 ticks x 150 ms.
#[test]
#[ignore]
fn late_replies_at_the_real_budget() {
    if !have_model() {
        return;
    }
    let o = play("ms=150", 4243, 600, Some(23));
    let p = play("ms=150", 4243, 600, None);
    let mut sims = o.sims.clone();
    sims.sort();
    println!(
        "ms=150, late every 23: {} delayed, backlog ticks {} (longest run {}), reversals {} (punctual run: {}), score {} (punctual: {}), median sims {}, bad keep {}, bad send {}",
        o.delays, o.backlog_ticks, o.longest_backlog, o.reversals, p.reversals, o.score, p.score, sims[sims.len() / 2], o.bad_keep.len(), o.bad_send.len()
    );
    assert!(o.backlog_ticks <= 3 * o.delays, "backlog did not drain: {} ticks for {} late replies", o.backlog_ticks, o.delays);
}

/// The real engine's JIT-cold first tick bunches states 1 and 2, so a bot that answers every
/// state starts with a one-command backlog (`zsbots::arena` docs, `--engine-first-tick-ms`).
/// Modelled by delaying only the reply to state 1.
#[test]
fn one_late_reply_at_the_start_drains() {
    if !have_model() {
        return;
    }
    for params in ["sims=8,ms=100000", "sims=64,ms=100000"] {
        let o = play_with(params, 4244, 400, &|t| t == 1);
        let p = play_with(params, 4244, 400, &|_| false);
        println!(
            "{params}, reply to state 1 late: backlog ticks {} (longest run {}), reversals {} (punctual: {}), score at 400 {} (punctual: {})",
            o.backlog_ticks, o.longest_backlog, o.reversals, p.reversals, o.score, p.score
        );
        assert!(o.backlog_ticks <= 5, "{params}: one late reply left a backlog for {} ticks", o.backlog_ticks);
    }
}

/// Defect suspected: with a fixed number of simulations the bot is not deterministic (hidden
/// wall-clock or unseeded randomness), which would make `--timing fixed` gates irreproducible.
#[test]
fn fixed_simulation_count_is_deterministic() {
    if !have_model() {
        return;
    }
    let a = play("sims=16,ms=100000", 99, 250, None);
    let b = play("sims=16,ms=100000", 99, 250, None);
    let first_diff = a.cmds.iter().zip(&b.cmds).position(|(x, y)| x != y);
    println!("determinism: {} decisions, first difference {first_diff:?}", a.cmds.len());
    assert_eq!(a.cmds, b.cmds);
}

/// Defect suspected: `sims=N` is not fixed work. The bot always also applies its wall-clock
/// limit (`min(budget, ms) - safety`), so on a slow or loaded machine a "64-simulation" move can
/// stop early, and gate/eval results (`az_spec(model, sims)` in the campaign) depend on load.
/// Simulated here with a 2 ms limit (`ms=12`, `safety=10`).
#[test]
fn sims_parameter_gives_that_many_simulations() {
    if !have_model() {
        return;
    }
    let o = play("sims=64,ms=12", 5, 40, None);
    let short = o.sims.iter().filter(|&&s| s < 64).count();
    println!("sims=64 with a 2 ms wall-clock limit: simulations per move {:?}", &o.sims[..o.sims.len().min(20)]);
    assert_eq!(short, 0, "{short} of {} moves ran fewer than the requested 64 simulations", o.sims.len());
}

/// A missing model in-process: no panic, `failure()` reports it, the bot sends nothing.
#[test]
fn missing_model_is_reported_in_process() {
    let settings = Settings::competition();
    let mut bot = zsbot_az::registry().make_spec("builtin:az:model=/nonexistent/x.safetensors", 1).unwrap();
    bot.init(&ctx(0, &settings));
    assert!(bot.failure().is_some_and(|f| f.contains("cannot load model")), "{:?}", bot.failure());
    let mut game = Game::new(&settings, 3);
    game.tick();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let obs = Observation::from_game(&game, &ids, &ids);
    assert_eq!(bot.act(&obs, Duration::from_millis(150)), None);
}

/// Defect suspected (failure handling): as a stdio process (the real-engine path) a bot whose
/// model cannot be loaded starts normally, answers `ready`, then replies `null` to every state
/// (the animal never leaves its cage) and exits 0; the only trace is one stderr line.
#[test]
fn stdio_bot_with_missing_model_fails_visibly() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_zs-az-bot"))
        .arg("builtin:az:model=/nonexistent/x.safetensors")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn zs-az-bot");
    let settings = Settings::competition();
    let mut game = Game::new(&settings, 3);
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let mut stdin = child.stdin.take().unwrap();
    // az-fix: the fixed bot exits before reading its input, so writes may fail with a broken
    // pipe; that is the visible failure this test asks for, not a test error.
    let _ = writeln!(stdin, "{}", serde_json::json!({"type": "init", "bot_id": ids[0], "tick_ms": 200}));
    for _ in 0..3 {
        game.tick();
        let _ = writeln!(stdin, "{}", Observation::from_game(&game, &ids, &ids).to_json());
    }
    let _ = writeln!(stdin, "{}", serde_json::json!({"type": "end"}));
    drop(stdin);
    let lines: Vec<serde_json::Value> = BufReader::new(child.stdout.take().unwrap()).lines().map(|l| serde_json::from_str(&l.unwrap()).unwrap()).collect();
    let status = child.wait().unwrap();
    let mut err = String::new();
    std::io::Read::read_to_string(&mut child.stderr.take().unwrap(), &mut err).unwrap();
    let nulls = lines.iter().filter(|l| l["type"] == "action" && l["action"].is_null()).count();
    println!("stdio, missing model: exit {status}, replies {lines:?}, stderr {err:?}");
    let silent = status.success() && lines.first().is_some_and(|l| l["type"] == "ready") && nulls == 3;
    assert!(!silent, "starts, says ready, replies null to every state and exits 0");
    // And it says why (az-fix): no `ready`, a non-zero exit and the model path on stderr.
    assert!(!status.success() && lines.is_empty() && err.contains("cannot load model"), "exit {status}, replies {lines:?}, stderr {err:?}");
}

/// Diagnostic for the late-reply test: a second tracker fed exactly what the bot's own tracker
/// gets (`update(obs, last reply)`) shows the root's own queue next to the engine's.
#[test]
#[ignore]
fn trace_backlog_after_late_replies() {
    if !have_model() {
        return;
    }
    let settings = Settings::competition();
    let mut game = Game::new(&settings, 4243);
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let nicks: Vec<String> = (0..4).map(|i| format!("p{i}")).collect();
    let mut bots: Vec<Box<dyn Bot>> = vec![az("sims=8,ms=100000", 7)];
    for i in 1..4 {
        bots.push(zsbot_az::registry().make_spec("greedy", 100 + i as u64).unwrap());
    }
    for (i, b) in bots.iter_mut().enumerate() {
        b.init(&ctx(i, &settings));
    }
    let mut shadow = zstracker::Tracker::new(&ctx(0, &settings));
    let mut last: Option<u8> = None;
    game.tick();
    let mut delayed: Option<u8> = None;
    let mut rng = Rng64::new(4243);
    let mut order: Vec<usize> = (0..4).collect();
    let acts = |q: &std::collections::VecDeque<zooscape::engine::game::Command>| q.iter().map(|c| c.action).collect::<Vec<u8>>();
    let mut since_delay = 1000;
    while !game.game_over && game.tick < 200 {
        let obs = Observation::from_game(&game, &ids, &nicks);
        if let Some(c) = delayed.take() {
            game.enqueue(0, c);
            since_delay = 0;
        }
        shadow.update(&obs, last);
        let root = shadow.root();
        let mut cmds: Vec<Option<u8>> = Vec::new();
        for b in bots.iter_mut() {
            cmds.push(b.act(&obs, Duration::from_secs(1000)));
        }
        let note = bots[0].note().unwrap();
        if since_delay <= 12 {
            let (t, r) = (&game.animals[0], &root.animals[0]);
            println!(
                "tick {:>3} engine queue {:?} last {:?} dir {} | tracker root queue {:?} last {:?} p_late {:.3} | {} -> sent {:?}",
                game.tick,
                acts(&t.queue),
                t.last_cmd.map(|c| c.action),
                t.dir,
                acts(&r.queue),
                r.last_cmd.map(|c| c.action),
                shadow.p_late(),
                note.split_whitespace().nth(1).unwrap(),
                cmds[0]
            );
        }
        since_delay += 1;
        last = cmds[0];
        let delay_now = game.tick % 23 == 0 && cmds[0].is_some();
        rng.shuffle(&mut order);
        for &i in &order {
            if let Some(c) = cmds[i] {
                if i == 0 && delay_now {
                    delayed = Some(c);
                    println!("---- tick {}: reply {:?} delayed by one tick", game.tick, c);
                } else {
                    game.enqueue(i, c);
                }
            }
        }
        game.tick();
    }
}

/// How the late-reply oscillation depends on the search size (`policy=1`: no search).
#[test]
#[ignore]
fn late_replies_by_search_size() {
    if !have_model() {
        return;
    }
    for params in ["policy=1,ms=100000", "sims=8,ms=100000", "sims=16,ms=100000", "sims=32,ms=100000", "sims=64,ms=100000"] {
        let o = play(params, 4243, 600, Some(23));
        let p = play(params, 4243, 600, None);
        println!(
            "{params:<22} late every 23: {:>2} delayed, backlog ticks {:>3} (longest run {:>2}), reversals {:>3} (punctual {:>3}), score {:>6} (punctual {:>6})",
            o.delays, o.backlog_ticks, o.longest_backlog, o.reversals, p.reversals, o.score, p.score
        );
    }
}

/// Late replies over several seeds (az-fix): one 600-tick game is too noisy to read a reversal
/// count from, so this compares punctual and late (one reply in 23) games over 10 seeds.
#[test]
#[ignore]
fn late_replies_over_seeds() {
    if !have_model() {
        return;
    }
    for params in ["sims=8,ms=100000", "sims=32,ms=100000"] {
        let (mut diffs, mut late, mut punct, mut backlog, mut delays, mut sl, mut sp) = (vec![], 0, 0, 0, 0, 0i64, 0i64);
        for seed in 4300..4310 {
            let o = play(params, seed, 600, Some(23));
            let p = play(params, seed, 600, None);
            diffs.push(o.reversals as i64 - p.reversals as i64);
            late += o.reversals;
            punct += p.reversals;
            backlog += o.backlog_ticks;
            delays += o.delays;
            sl += o.score as i64;
            sp += p.score as i64;
        }
        println!(
            "{params}: 10 seeds, {delays} late replies, backlog ticks {backlog}, reversals per game {:.1} late vs {:.1} punctual (differences {diffs:?}), mean score {} vs {}",
            late as f64 / 10.0, punct as f64 / 10.0, sl / 10, sp / 10
        );
        assert_eq!(backlog, 0, "{params}");
    }
}

/// The crate docs and the builder report: "the per-animal trees reach mean depth 10-14 (max
/// 20-26) with ~180 simulations in 140 ms". Measured here at the play-time budget.
#[test]
#[ignore]
fn search_depth_at_the_play_budget() {
    if !have_model() {
        return;
    }
    let gen0 = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../runs/az/smoke/gen000/net.safetensors");
    for (label, model) in [("best", MODEL), ("gen0", gen0)] {
        let o = play_inner(model, "ms=150", 4245, 250, &|_| false);
        let mut mean: Vec<f32> = o.depth.iter().map(|d| d.0).collect();
        let mut max: Vec<u32> = o.depth.iter().map(|d| d.1).collect();
        let mut sims = o.sims.clone();
        mean.sort_by(f32::total_cmp);
        max.sort();
        sims.sort();
        let n = mean.len();
        println!(
            "{label}: {n} moves, sims p50 {}, per-move mean depth p10/p50/p90 {:.1}/{:.1}/{:.1}, max depth p50/p90 {}/{}",
            sims[n / 2], mean[n / 10], mean[n / 2], mean[9 * n / 10], max[n / 2], max[9 * n / 10]
        );
    }
}
