//! Batched network evaluation for `zsbot_az` self-play: the game threads stay in Rust, the
//! network runs in a Python/PyTorch batcher (on a GPU when there is one), in large batches
//! across games. Python module: `zsaz` (`src/zsa0/az/gpu.py` is the batcher; docs/GPU.md).
//!
//! Why: in self-play every search simulation evaluates one state (4 animals) and the CPU
//! generator does that on its own thread, batch 4, with the Rust AVX2 kernels. A GPU is useless
//! at batch 4, so the evaluations of many games are pooled instead: each game thread encodes
//! its state (same encoder, same layout as `NetEvaluator`), queues it and blocks; the batcher
//! takes everything queued (up to `max_batch` rows), runs the PyTorch model once and hands the
//! outputs back; the game thread turns them into priors and values exactly as `NetEvaluator`
//! does.
//!
//! * [`queue`]: the thread-safe request queue (FIFO, request ids, shutdown, statistics).
//! * [`evaluator`]: [`evaluator::BatchedEvaluator`], a `zsbot_az::search::Evaluator`.
//! * [`drivers`]: workloads on their own threads: a self-play search benchmark (batched or
//!   CPU backend), the batched-vs-CPU parity run, echo producers for tests.
//! * `selfplay` (with the `zsbot_az::selfplay::run_with` hook): batched self-play writing the
//!   CPU generator's shards.
//! * [`positions`]: realistic states (greedy games) and the Rust reference forward pass.
//! * `python` (feature `python`): the PyO3 bindings.
//!
//! The competition bot (`builtin:az`) is untouched: it keeps the single-thread CPU inference.

pub mod drivers;
pub mod evaluator;
pub mod positions;
pub mod queue;
#[cfg(zsaz_selfplay)]
pub mod selfplay;

#[cfg(feature = "python")]
mod python;

/// Whether this build has the batched self-play driver (`zsbot_az` has the hook).
pub const HAS_SELFPLAY: bool = cfg!(zsaz_selfplay);
