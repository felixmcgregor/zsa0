//! End-to-end checks of the tracker against the exact simulator: seeded games with the
//! evaluation drivers on a small, crowded map where the tricky cases happen often (several
//! zookeepers, captures in both phases, cloaks, scavengers, Big Moose Juice, retargets,
//! respawns, wrap-around), with one tracker per animal compared field by field after every
//! tick, plus late own commands, missing states, late starts and garbage input.

use std::time::Duration;

use serde_json::json;
use zooscape::engine::game::{action, events, Game};
use zooscape::engine::settings::Settings;
use zsbots::bot::BotContext;
use zsbots::obs::{animal_guid, Observation};
use zstracker::eval::{play_game, EvalConfig, Metrics, Rate};
use zstracker::Tracker;

/// 15x15, cages in the corners, zookeeper spawn in the middle, wrap-around openings in the
/// middle row and column.
const MAP: [&str; 15] = [
    "111111121111111",
    "142222222222241",
    "121121121211211",
    "122222222222221",
    "121211121112121",
    "122222222222221",
    "112121222121211",
    "222222232222222",
    "112121222121211",
    "122222222222221",
    "121211121112121",
    "122222222222221",
    "121121121211211",
    "142222222222241",
    "111111121111111",
];

fn crowded_settings(max_ticks: i32) -> Settings {
    let overlay = json!({
        "Zookeepers": {"SpawnInterval": {"Mean": 30, "StdDev": 4, "Min": 20, "Max": 40}, "Max": 5},
        "PowerUps": {"SpawnInterval": {"Mean": 8, "StdDev": 2, "Min": 4, "Max": 12},
                     "DistanceFromPlayers": 2, "DistanceFromOtherPowerUps": 3},
        "PelletRespawn": {"SpawnInterval": {"Mean": 30, "StdDev": 5, "Min": 15, "Max": 45}}
    });
    let mut s = Settings::competition().with_overlay(&overlay).expect("overlay applies");
    s.world_map = format!("string:{}", MAP.join("\n"));
    s.max_ticks = max_ticks;
    s
}

fn config(settings: Settings, games: usize) -> EvalConfig {
    let mut cfg = EvalConfig::new(settings);
    cfg.games = games;
    cfg.horizons = vec![1, 5];
    cfg.pred_every = 7;
    cfg.max_examples = 20;
    cfg
}

fn run_games(cfg: &EvalConfig, seeds: std::ops::Range<u64>) -> Vec<Metrics> {
    seeds.enumerate().map(|(k, seed)| play_game(cfg, k, seed)).collect()
}

fn total(ms: &[Metrics], f: impl Fn(&Metrics) -> Rate) -> Rate {
    let mut r = Rate::default();
    for m in ms {
        let x = f(m);
        r.n += x.n;
        r.ok += x.ok;
    }
    r
}

fn event_count(ms: &[Metrics], bit: u64) -> u64 {
    let k = events::NAMES.iter().position(|(b, _)| *b == bit).expect("known event");
    ms.iter().map(|m| m.events[k]).sum()
}

fn diag(ms: &[Metrics], key: &str) -> u64 {
    ms.iter().map(|m| m.diag_value(key)).sum()
}

const RESYNCS: &str = "resyncs";
const BRIDGED: &str = "bridged_gaps";
const ZK_WIDENED: &str = "zk_widened";
const GAPS: &str = "gaps";
const PANICS: &str = "panics";

fn assert_exact(name: &str, r: Rate, ms: &[Metrics]) {
    assert!(r.n > 0, "{name}: nothing compared");
    assert_eq!(
        r.ok,
        r.n,
        "{name}: {} of {} exact; examples: {}",
        r.ok,
        r.n,
        serde_json::to_string(&ms.iter().flat_map(|m| m.examples.iter()).take(12).collect::<Vec<_>>()).unwrap()
    );
}

#[test]
fn hidden_state_is_exact_through_the_tricky_cases() {
    let cfg = config(crowded_settings(300), 8);
    let ms = run_games(&cfg, 100..108);
    for (name, f) in [
        ("observables", (|m: &Metrics| m.observables) as fn(&Metrics) -> Rate),
        ("streak_mult", |m| m.streak_mult),
        ("streak_missed", |m| m.streak_missed),
        ("ticks_on_spawn", |m| m.ticks_on_spawn),
        ("power_ups_used", |m| m.power_ups_used),
        ("own_dir", |m| m.own_dir),
        ("own_queue", |m| m.own_queue),
        ("own_last", |m| m.own_last),
        ("zookeeper_dir", |m| m.zk_dir),
        ("zookeeper_target", |m| m.zk_target),
        ("zookeeper_ticks_since_target", |m| m.zk_counter),
    ] {
        assert_exact(name, total(&ms, f), &ms);
    }
    // Opponents' directions are unobservable after a blocked move; everything else is exact.
    let other = total(&ms, |m| m.other_dir);
    assert!(other.rate() > 0.95, "other_dir {:?}", other);
    assert_eq!(diag(&ms, RESYNCS), 0);
    assert_eq!(diag(&ms, ZK_WIDENED), 0);
    assert_eq!(diag(&ms, PANICS), 0);
    // The games really went through the tricky cases.
    for (name, bit) in [
        ("zookeeper target captured by an earlier zookeeper (no path)", events::ZK_NO_PATH),
        ("zookeeper target not viable", events::ZK_TARGET_NOT_VIABLE),
        ("zookeeper target cloaked", events::ZK_TARGET_CLOAKED),
        ("zookeeper retarget after 20 moves", events::ZK_TARGET_EXPIRED),
        ("zookeeper target tie", events::ZK_TARGET_TIE),
        ("zookeeper spawned", events::ZK_SPAWNED),
        ("capture in the animal phase", events::CAPTURE_ANIMAL_MOVED),
        ("capture in the zookeeper phase", events::CAPTURE_ZOOKEEPER_MOVED),
        ("capture while a power-up was active", events::CAPTURE_WHILE_ACTIVE),
        ("scavenger scoring", events::SCAVENGER_SCORED),
        ("Big Moose Juice bonus", events::BMJ_BONUS),
        ("streak reset by cooling down", events::STREAK_RESET),
        ("UseItem with nothing held", events::USE_NOTHING),
        ("pellet respawned", events::PELLET_RESPAWNED),
        ("blocked move", events::MOVE_BLOCKED),
    ] {
        let count = event_count(&ms, bit);
        assert!(count > 0, "no tick with {name} in the test games");
    }
    let wraps: u64 = [events::WRAP_UP, events::WRAP_DOWN, events::WRAP_LEFT, events::WRAP_RIGHT]
        .iter()
        .map(|&bit| event_count(&ms, bit))
        .sum();
    assert!(wraps > 0, "no wrap-around move in the test games");
}

#[test]
fn competition_games_are_exact() {
    let mut cfg = config(Settings::competition(), 2);
    cfg.settings.max_ticks = 400;
    let ms = run_games(&cfg, 7..9);
    for (name, f) in [
        ("streak_mult", (|m: &Metrics| m.streak_mult) as fn(&Metrics) -> Rate),
        ("streak_missed", |m| m.streak_missed),
        ("ticks_on_spawn", |m| m.ticks_on_spawn),
        ("own_queue", |m| m.own_queue),
        ("zookeeper_target", |m| m.zk_target),
        ("zookeeper_ticks_since_target", |m| m.zk_counter),
    ] {
        assert_exact(name, total(&ms, f), &ms);
    }
    // No late commands: the learned late probability never rises above the 0.02 prior and
    // on average falls far below it.
    let rates: Vec<f32> = ms.iter().flat_map(|m| m.p_late_end.iter().copied()).collect();
    let mean = rates.iter().sum::<f32>() / rates.len() as f32;
    assert!(rates.iter().all(|&p| p <= 0.0201), "late estimates {rates:?} without late commands");
    assert!(mean < 0.01, "late estimates {rates:?} without late commands");
}

#[test]
fn late_own_commands_are_detected() {
    let mut cfg = config(crowded_settings(250), 6);
    cfg.late_prob = 0.15;
    let ms = run_games(&cfg, 200..206);
    // Late application is ambiguous while the bot repeats the same command; it resolves at
    // the next change of direction.
    let queue = total(&ms, |m| m.own_queue);
    assert!(queue.rate() > 0.9, "own queue {:?}", queue);
    let last = total(&ms, |m| m.own_last);
    eprintln!("late commands: own queue {queue:?}, own last command {last:?}");
    assert!(last.rate() > 0.97, "own last command {:?}", last);
    // The trackers are not told the rate; they learn it (prior 0.02 worth 50 commands, so
    // 250-tick games end shrunk towards it).
    let rates: Vec<f32> = ms.iter().flat_map(|m| m.p_late_end.iter().copied()).collect();
    let mean = rates.iter().sum::<f32>() / rates.len() as f32;
    eprintln!("late-command probability estimates: {rates:?}");
    assert!((0.06..0.25).contains(&mean), "mean late estimate {mean} for a true rate of 0.15");
    assert_eq!(diag(&ms, RESYNCS), 0);
    assert_eq!(diag(&ms, PANICS), 0);
    // Late commands do not disturb the rest.
    for (name, f) in [
        ("streak_mult", (|m: &Metrics| m.streak_mult) as fn(&Metrics) -> Rate),
        ("streak_missed", |m| m.streak_missed),
        ("zookeeper_target", |m| m.zk_target),
        ("zookeeper_ticks_since_target", |m| m.zk_counter),
    ] {
        assert_exact(name, total(&ms, f), &ms);
    }
}

#[test]
fn single_missing_states_are_bridged() {
    let mut cfg = config(crowded_settings(250), 6);
    cfg.gap_prob = 0.04;
    let ms = run_games(&cfg, 300..306);
    let gaps = diag(&ms, GAPS);
    let bridged = diag(&ms, BRIDGED);
    assert!(gaps > 20, "{gaps} gaps");
    assert!(bridged as f64 >= 0.9 * gaps as f64, "{bridged} of {gaps} gaps bridged");
    assert_eq!(diag(&ms, PANICS), 0);
    for (name, f, min) in [
        ("streak_mult", (|m: &Metrics| m.streak_mult) as fn(&Metrics) -> Rate, 0.99),
        ("zookeeper_target", |m| m.zk_target, 0.99),
        ("zookeeper_ticks_since_target", |m| m.zk_counter, 0.99),
        ("own_queue", |m| m.own_queue, 0.99),
    ] {
        let r = total(&ms, f);
        assert!(r.rate() >= min, "{name}: {:?}", r);
    }
}

#[test]
fn late_start_converges() {
    let mut cfg = config(crowded_settings(300), 6);
    cfg.late_start = 120;
    let ms = run_games(&cfg, 400..406);
    assert_eq!(diag(&ms, PANICS), 0);
    for (name, f, min) in [
        ("observables", (|m: &Metrics| m.observables) as fn(&Metrics) -> Rate, 1.0),
        ("streak_mult", |m| m.streak_mult, 0.97),
        ("zookeeper_target", |m| m.zk_target, 0.95),
        ("own_queue", |m| m.own_queue, 0.99),
    ] {
        let r = total(&ms, f);
        assert!(r.rate() >= min, "{name}: {:?}", r);
    }
}

/// Observations that do not fit together never make `update` or `root` panic.
#[test]
fn garbage_never_panics() {
    let settings = crowded_settings(120);
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let names: Vec<String> = (0..4).map(|i| format!("n{i}")).collect();
    let ctx = BotContext { me: ids[1].clone(), tick_ms: 200, settings: settings.clone() };
    let mut tracker = Tracker::new(&ctx);
    let mut a = Game::new(&settings, 5);
    let mut b = Game::new(&Settings::competition(), 6);
    let mut rng = zstracker::dist::SplitMix::new(9);
    for step in 0..400 {
        a.tick();
        if step % 3 == 0 {
            b.tick();
        }
        let mut obs = if rng.chance(0.1) {
            Observation::from_game(&b, &ids, &names)
        } else {
            Observation::from_game(&a, &ids, &names)
        };
        match rng.below(12) {
            0 => obs.tick -= 5,
            1 => {
                if let Some(x) = obs.animals.get_mut(rng.below(4) as usize) {
                    x.x = (x.x + 3) % obs.width;
                    x.score += 7;
                }
            }
            2 => obs.zookeepers.clear(),
            3 => {
                let c = rng.below(obs.cells.len() as u64) as usize;
                obs.cells[c] = rng.below(9) as u8;
            }
            4 => obs.animals.pop().map(|_| ()).unwrap_or(()),
            5 => obs.tick += 3,
            6 => {
                if let Some(x) = obs.animals.get_mut(0) {
                    x.held = Some(3);
                    x.active = Some(zsbots::obs::ObsActive { kind: 2, ticks: 99, value: 5.0 });
                }
            }
            _ => {}
        }
        let reply = if rng.chance(0.7) { Some(action::UP + rng.below(5) as u8) } else { None };
        tracker.update(&obs, reply);
        let mut g = tracker.root();
        g.enqueue(tracker.me().min(g.animals.len().saturating_sub(1)), action::LEFT);
        g.tick();
        let _ = tracker.sample_root(step as u64).tick();
        let _ = tracker.diagnostics();
    }
    let d = tracker.diagnostics();
    assert_eq!(d["panics"], 0, "{d}");
}

/// The sampled roots are valid games that can be stepped, and agree with the point estimate on
/// everything observable.
#[test]
fn sample_root_is_consistent() {
    let settings = crowded_settings(200);
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let names: Vec<String> = (0..4).map(|i| format!("n{i}")).collect();
    let ctx = BotContext { me: ids[2].clone(), tick_ms: 200, settings: settings.clone() };
    let mut tracker = Tracker::new(&ctx);
    let mut game = Game::new(&settings, 11);
    let mut rng = zstracker::dist::SplitMix::new(3);
    let mut last = None;
    for _ in 0..150 {
        let me = 2usize;
        if let Some(x) = last {
            game.enqueue(me, x);
        }
        for i in [0usize, 1, 3] {
            game.enqueue(i, action::UP + rng.below(4) as u8);
        }
        if game.tick() {
            break;
        }
        let obs = Observation::from_game(&game, &ids, &names);
        tracker.update(&obs, last);
        last = Some(action::UP + rng.below(5) as u8);
        let root = tracker.root();
        for seed in 0..3 {
            let mut s = tracker.sample_root(seed);
            assert_eq!(s.tick, root.tick);
            assert_eq!(s.cells, root.cells);
            for (x, y) in s.animals.iter().zip(&root.animals) {
                assert_eq!((x.x, x.y, x.score, x.captured), (y.x, y.y, y.score, y.captured));
            }
            for (x, y) in s.zookeepers.iter().zip(&root.zookeepers) {
                assert_eq!((x.x, x.y), (y.x, y.y));
            }
            s.enqueue(tracker.me(), action::DOWN);
            s.tick();
        }
    }
    let _ = Duration::from_millis(1);
}
