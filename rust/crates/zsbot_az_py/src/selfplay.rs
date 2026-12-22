//! Batched self-play: `zsbot_az::selfplay::run_with` (the evaluator hook, docs/GPU.md) with a
//! [`BatchedEvaluator`] per generator thread. Everything else is the CPU generator's code: same
//! seeds, same shard format (`g000123.safetensors.gz`, `games.jsonl`), so
//! `src/zsa0/az/train.py` reads them unchanged; only the network evaluation moves to the
//! batcher. With the Rust net behind the queue the shards are identical; PyTorch rounds
//! differently, which can tip a near-tie in a search (docs/GPU.md). [`Backend::Cpu`] runs the
//! CPU generator itself (`zsbot_az::selfplay::run`) in the same process, which is what the
//! shard-identity test compares against. Built only when `zsbot_az` has the hook
//! (`cfg(zsaz_selfplay)`, see `build.rs`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use zsbot_az::net::Net;
use zsbot_az::search::Evaluator;
use zsbot_az::selfplay::GenConfig;

use crate::drivers::{Backend, Progress, Runner};
use crate::evaluator::BatchedEvaluator;
use crate::queue::EvalQueue;

const _: () = assert!(crate::drivers::MAX_THREADS == zsbot_az::selfplay::MAX_THREADS);

/// Starts the generator on a runner thread; with [`Backend::Batched`] the caller serves
/// `runner.queue`.
pub fn spawn_selfplay(cfg: GenConfig, out: PathBuf, backend: Backend) -> Result<Runner, String> {
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let log = out.join("games.jsonl");
    let progress = Progress::new();
    let mut runner = match backend {
        Backend::Cpu => Runner::spawn(None, progress, move || {
            let games = zsbot_az::selfplay::run(&cfg, &out, zsbot_az::registry)?;
            serde_json::to_value(&games).map_err(|e| e.to_string())
        }),
        Backend::Batched => {
            if cfg.teacher.is_some() {
                return Err("teacher mode does not use the network: use the CPU backend (or zs-az-selfplay)".into());
            }
            let model = cfg.model.clone().ok_or("self-play needs a model")?;
            let net = Net::load(Path::new(&model))?;
            let queue = EvalQueue::new(net.config.radius);
            let q = queue.clone();
            Runner::spawn(Some(queue), progress, move || {
                let make = |_thread: usize, net: &Arc<Net>| -> Box<dyn Evaluator> { Box::new(BatchedEvaluator::new(q.client(), net.config.radius)) };
                let games = zsbot_az::selfplay::run_with(&cfg, &out, zsbot_az::registry, &make)?;
                serde_json::to_value(&games).map_err(|e| e.to_string())
            })
        }
    };
    runner.watch_games_log(log);
    Ok(runner)
}
