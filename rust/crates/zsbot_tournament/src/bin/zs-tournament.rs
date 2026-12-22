//! `zs-tournament game ...`: plays one instrumented tournament game (see the crate docs) and
//! writes `<run-dir>/games/<job>.json` = `{"job", "meta", "result" (zs-arena GameResult),
//! "record" (instrumentation + analysis)}`. Used by `scripts/tournament.py`.

use std::path::PathBuf;
use zsbots::arena::TimingMode;
use zsbot_tournament::{run_game, GameJob};

const USAGE: &str = "\
usage: zs-tournament game --run-dir DIR --job ID --seed S --players SPEC... [options]
  --game-index G            game index (seat-independent arena streams; default 0)
  --budget-ms MS            budget passed to in-process bots (default 150)
  --timing model|fixed      arena timing (default model)
  --engine-first-tick-ms X  --engine-tick-ms Y   engine schedule model (default 0 0)
  --max-ticks N             default 2000
  --replay-dir DIR          write the replay there
  --meta JSON               stored verbatim in the output
players are in seat order (fixed seats).
";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] != "game" {
        eprint!("{USAGE}");
        std::process::exit(if args.len() < 2 { 0 } else { 2 });
    }
    match game(&args[2..]) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("zs-tournament: {e}");
            std::process::exit(2);
        }
    }
}

fn game(args: &[String]) -> Result<(), String> {
    let mut run_dir: Option<PathBuf> = None;
    let mut job_id: Option<String> = None;
    let mut seed: Option<i32> = None;
    let mut players: Vec<String> = Vec::new();
    let mut game_index = 0usize;
    let mut budget_ms = 150u64;
    let mut timing = TimingMode::Model;
    let (mut first_ms, mut tick_ms) = (0.0f64, 0.0f64);
    let mut max_ticks = 2000i32;
    let mut replay_dir: Option<PathBuf> = None;
    let mut meta = serde_json::Value::Null;
    let mut i = 0;
    let value = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        let flag = args[i].clone();
        match flag.as_str() {
            "--run-dir" => run_dir = Some(PathBuf::from(value(&mut i, &flag)?)),
            "--job" => job_id = Some(value(&mut i, &flag)?),
            "--seed" => seed = Some(value(&mut i, &flag)?.parse().map_err(|_| "--seed: bad value")?),
            "--game-index" => game_index = value(&mut i, &flag)?.parse().map_err(|_| "--game-index: bad value")?,
            "--budget-ms" => budget_ms = value(&mut i, &flag)?.parse().map_err(|_| "--budget-ms: bad value")?,
            "--timing" => {
                timing = match value(&mut i, &flag)?.as_str() {
                    "model" => TimingMode::Model,
                    "fixed" => TimingMode::Fixed,
                    other => return Err(format!("--timing: '{other}' is not model|fixed")),
                }
            }
            "--engine-first-tick-ms" => first_ms = value(&mut i, &flag)?.parse().map_err(|_| "--engine-first-tick-ms: bad value")?,
            "--engine-tick-ms" => tick_ms = value(&mut i, &flag)?.parse().map_err(|_| "--engine-tick-ms: bad value")?,
            "--max-ticks" => max_ticks = value(&mut i, &flag)?.parse().map_err(|_| "--max-ticks: bad value")?,
            "--replay-dir" => replay_dir = Some(PathBuf::from(value(&mut i, &flag)?)),
            "--meta" => {
                meta = serde_json::from_str(&value(&mut i, &flag)?).map_err(|e| format!("--meta: {e}"))?
            }
            "--players" => {
                while i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    i += 1;
                    players.push(args[i].clone());
                }
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    let run_dir = run_dir.ok_or("--run-dir is required")?;
    let job_id = job_id.ok_or("--job is required")?;
    let seed = seed.ok_or("--seed is required")?;
    if players.is_empty() || players.len() > 4 {
        return Err(format!("{} players; a game takes 1 to 4", players.len()));
    }
    let games_dir = run_dir.join("games");
    std::fs::create_dir_all(&games_dir).map_err(|e| format!("{}: {e}", games_dir.display()))?;
    let job = GameJob {
        game_index,
        seed,
        players,
        budget_ms,
        timing,
        engine_first_tick_ms: first_ms,
        engine_tick_ms: tick_ms,
        max_ticks,
        replay_dir,
        work_dir: run_dir.join("work").join(&job_id),
    };
    zsbots::sys::install_signal_handlers();
    let (result, record) = run_game(&job)?;
    println!("{} {}", job_id, zsbots::arena::describe(&result));
    let out = serde_json::json!({"job": job_id, "meta": meta, "result": result, "record": record});
    let path = games_dir.join(format!("{job_id}.json"));
    let tmp = games_dir.join(format!(".{job_id}.json.tmp"));
    std::fs::write(&tmp, serde_json::to_string(&out).map_err(|e| e.to_string())? + "\n")
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    // External bots' working directories are not needed once the game is over (their logs are
    // kept in work/<job>/logs).
    let _ = std::fs::remove_dir_all(job.work_dir.join("work"));
    Ok(())
}
