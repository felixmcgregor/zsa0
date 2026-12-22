//! Replays games that the deterministic C# oracle (`oracle/`, sisterbottina's own sources with
//! reproducible tie-breaks) played on the simulator, and checks that the port in `det=1` mode
//! sends exactly the same command in every state. Recorded with
//! `zs-sister-eval shadow --driver <oracle> --trace DIR` (fixed timing); no dotnet needed here.

use serde_json::Value;
use std::time::Duration;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_sister::{Mode, SisterBot};
use zsbots::bot::{Bot, BotContext};
use zsbots::obs::{animal_guid, Observation};

fn replay(trace: &str, settings: Settings, seats: &[usize]) {
    let path = format!("{}/tests/golden/{trace}", env!("CARGO_MANIFEST_DIR"));
    let t: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let mut settings = settings;
    settings.number_of_bots = 4;
    settings.max_ticks = t["max_ticks"].as_i64().unwrap() as i32;
    let seed = t["seed"].as_i64().unwrap() as i32;
    let mut game = Game::new(&settings, seed);
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let nicks: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
    let mut bots: Vec<SisterBot> = seats.iter().map(|_| SisterBot::new(Mode::Det { seed: 12345 })).collect();
    for (b, &seat) in bots.iter_mut().zip(seats) {
        b.init(&BotContext { me: ids[seat].clone(), tick_ms: 200, settings: settings.clone() });
    }
    let enq = t["enqueue"].as_array().unwrap();
    let acts = t["actions"].as_array().unwrap();
    let mut compared = 0;
    for k in 0.. {
        for pair in enq[k].as_array().unwrap() {
            let seat = pair[0].as_u64().unwrap() as usize;
            let action = pair[1].as_u64().unwrap() as u8;
            game.enqueue(seat, action);
        }
        if game.tick() {
            break;
        }
        let obs = Observation::from_game(&game, &ids, &nicks);
        for (b, &seat) in bots.iter_mut().zip(seats) {
            let got = b.act(&obs, Duration::from_millis(150));
            let want = acts[k][seat].as_u64().map(|a| a as u8);
            assert_eq!(got, want, "{trace}: tick {} seat {seat}: port {got:?}, C# {want:?} ({:?})", obs.tick, b.note());
            compared += 1;
        }
    }
    let final_scores: Vec<i64> = t["scores"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let scores: Vec<i64> = game.animals.iter().map(|a| a.score as i64).collect();
    assert_eq!(scores, final_scores, "{trace}: final scores");
    assert!(compared > 0);
}

#[test]
fn competition_four_sisters() {
    replay("competition/trace_seed4401.json", Settings::competition(), &[0, 1, 2, 3]);
}

#[test]
fn small_map_fast_spawns() {
    // Copy of zooscape/tests/settings/small21_fast.json at recording time.
    let s = zsbots::stdio::load_settings(&format!("{}/tests/golden/small21_fast/settings.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
    replay("small21_fast/trace_seed4402.json", s, &[0, 1, 2, 3]);
}

#[test]
fn one_sister_three_refbots() {
    replay("vs_refbots/trace_seed4403.json", Settings::competition(), &[0]);
}

#[test]
fn random_mode_is_deterministic_given_the_seed() {
    let settings = Settings::competition();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let nicks: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
    let run = |seed: u64| -> Vec<Option<u8>> {
        let mut game = Game::new(&settings, 77);
        let mut bots: Vec<SisterBot> = (0..4).map(|i| SisterBot::new(Mode::Random { seed: seed + i })).collect();
        for (i, b) in bots.iter_mut().enumerate() {
            b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() });
        }
        let mut out = Vec::new();
        for _ in 0..300 {
            if game.tick() {
                break;
            }
            let obs = Observation::from_game(&game, &ids, &nicks);
            for (i, b) in bots.iter_mut().enumerate() {
                let a = b.act(&obs, Duration::from_millis(150));
                out.push(a);
                if let Some(a) = a {
                    game.enqueue(i, a);
                }
            }
        }
        out
    };
    assert_eq!(run(5), run(5));
}
