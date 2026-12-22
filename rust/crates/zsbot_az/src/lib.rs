//! AlphaZero-style bot and training pipeline for the exact Zooscape simulator.
//!
//! A policy/value network is trained from self-play games searched with PUCT, and the bot
//! plays with the same search, as in AlphaZero; generation 0 is bootstrapped by behaviour
//! cloning a heuristic bot (teacher mode). Rust does everything that touches the game
//! (features, inference, search, self-play, bot, arena); `src/zsa0/az` trains in PyTorch and
//! runs the generation loop (`python -m zsa0.az.campaign run --name NAME`).
//!
//! Modules, in pipeline order:
//!
//! * [`features`]: the network input, computed from what a bot can know (observation +
//!   tracker estimates); identical in self-play and play.
//! * [`kernels`], [`net`]: the residual CNN forward pass (weights exported from PyTorch by
//!   `src/zsa0/az/export.py`).
//! * [`search`]: decoupled multi-agent open-loop PUCT on the exact engine.
//! * [`evaluator`]: the network as a search evaluator, plus the cheap greedy policy.
//! * [`selfplay`], [`shard`]: self-play and teacher games written as training shards.
//! * [`bot`]: `builtin:az` (tracker + search + net, 150 ms budget).
//!
//! Binaries: `zs-az-selfplay` (generator), `zs-az-arena` (`zsbots` arena with `builtin:az`),
//! `zs-az-bot` (stdio bot for `docs/BOT_PROTOCOL.md` / the real engine), `zs-az-tool`
//! (parity, benchmarks, layout, corridor statistics).
//!
//! # Design decisions and the measurements behind them
//!
//! All timings were taken on the development machine while other jobs kept its load average
//! at 20-35 on 14 logical CPUs, clocked at 1.0-1.4 GHz: expect roughly 2-4x better on an
//! idle machine. The numbers are single runs unless stated.
//!
//! **Formulation** ([`search`]). Open-loop PUCT with one tree per animal over its own action
//! sequence, joint actions stepped through the exact engine, one batched network call per
//! simulation for all four animals. A joint-action tree was rejected: with ~2.5 legal moves
//! per animal (below) a node has ~40 joint children and a few hundred simulations stay at
//! depth 1-2, whereas the per-animal trees go much deeper. Measured at the play budget (150 ms,
//! 250 moves of seed 4245, from the bot's notes), median over moves of the per-move mean depth /
//! max depth: 11.5-15.0 / 19-25 with the behaviour-cloned net (smoke gen000; five runs, 182-246
//! simulations per move: the search is time-limited, so depth varies with machine load) and
//! 14.7 / 24 with smoke gen003 (one run). Depth depends on how peaked the priors are: the
//! pre-fix smoke generations, whose policies the root noise had flattened (below, "Review
//! fixes"), reached only 7.3-7.7 / 14-15 (gen001) and 6.4 / 12 (gen002).
//! Self-play: one search from the true state per tick gives four policy
//! targets; play: the tracker's root, opponents searching with their own statistics
//! (`opp=decoupled`) or following the greedy policy (`opp=greedy`).
//! Corridor statistics (`zs-az-tool stats`, 3 greedy games, 23,960 off-cage animal states):
//! 2 legal moves in 59.0% of states (52.7% a straight corridor), 3 in 30.2%, 4 in 10.9%.
//! Corridor compression (macro edges to the next junction) was not built: the ticks are
//! synchronous for all four animals, so a macro edge of one animal does not line up with the
//! others' decisions, and the network's peaked priors already make the corridor parts of each
//! tree nearly linear (the depths above, which drop to 6-8 when the priors flatten).
//!
//! **Actions**. Up/Down/Left/Right/UseItem. A direction equal to the animal's effective last
//! command (newest queued, else last applied) is sent as nothing: the engine applies it
//! anyway (a repeated command keeps its old timestamp, which wins tie-breaks for a cell), and
//! sending nothing drains a backlog after a late reply. Never after `UseItem` (it would be
//! repeated). See [`search::command_for`] (tested in `search::tests`); the first version only
//! sent nothing with an empty queue and never left a backlog (606 late commands after one
//! 210 ms reply in a stdio game against sisterbottina). While the tracker root shows our own
//! queue non-empty (a late reply is still waiting) the bot sends nothing without searching
//! ([`bot`], "Backlog after a late reply").
//!
//! **Features** ([`features`]): a 15-plane egocentric crop (wrapped like animal movement) plus
//! 171 scalars, from the observation and the tracker's estimates only. Tests
//! (`tests/encoder.rs`): crops wrap, permuting animals permutes features, the tracker root
//! gives the true-state features exactly on every observable input (and the estimated ones
//! mostly), and changing hidden engine state (RNG, timers, queues, stamps, counters) changes
//! nothing. Per-source BFS caching took encoding from ~0.8 ms to ~0.11 ms per state.
//!
//! **Network** ([`net`]): stem conv (+ scalar injection) -> residual blocks -> global mean and
//! max pooling, the centre cell and its four neighbours, and a scalar embedding -> MLP ->
//! policy (5), placement (4-way softmax; utility 1, 1/3, -1/3, -1) and aux heads.
//! Three sizes (`zs-az-tool bench`, direct AVX2/FMA kernels, evals/s at batch 1 / 4 / 16):
//!
//! | net    | radius | channels x blocks | params  | MFLOP | 1 thread          | 4 threads         |
//! |--------|--------|-------------------|---------|-------|-------------------|-------------------|
//! | tiny   | 5      | 16 x 1            | 25,132  | 1.7   | 4,010/5,339/7,012 | 19,577/19,454/19,807 |
//! | small  | 6      | 32 x 2            | 96,396  | 14.0  | 946/783/1,313     | 2,663/2,344/2,519 |
//! | medium | 8      | 48 x 3            | 203,372 | 75.8  | 140/156/158       | 605/576/373       |
//!
//! (With load average ~20 tiny reached 9,400-10,800 evals/s on one thread.) A search
//! simulation costs one batch-4 evaluation plus encoding and engine steps, so a 150 ms budget
//! buys ~180 simulations with `tiny` (measured in arena games), ~30 with `small`, ~6 with
//! `medium` on this machine: `tiny` is the default for play and self-play here. im2col +
//! `matrixmultiply` SGEMM was 2.7-3x slower than the direct kernels at these sizes (kept as
//! `Backend::Im2colGemm` for cross-checking).
//!
//! **Targets** ([`selfplay`]): root visit distributions (full searches only: playout-cap
//! randomisation with `full_prob`), final placement via the engine's ranking, aux score gains
//! over 20/100 ticks and capture within 20 ticks; Dirichlet noise and temperature only in
//! self-play.
//!
//! **Inference parity**: Rust vs PyTorch max abs difference 1.6e-7 to 3.0e-7 on 128 inputs for
//! each of the three sizes (BN folded on export); `tests/parity.rs` checks a committed fixture
//! (100 inputs) against 1e-4 for both backends.
//!
//! **Self-play throughput** (`zs-az-selfplay`, tiny net, 4 threads, 4 full games):
//! 32/8 simulations (full/fast, 25% full): 207 ticks/s, 373 games/hour, 17-19 ms per tick per
//! thread; 64/16: 119 ticks/s, 213 games/hour. Teacher mode (greedy, 4 trackers + encoding):
//! 2,179 ticks/s, 3,922 games/hour.
//!
//! **Bot timing**: model loaded and warmed in `init`; budget `min(arena budget, ms) - safety`
//! (150 - 10 ms by default) and the search stops before a simulation that would not fit.
//! `sims=N` is fixed work instead (exactly N simulations, no clock), which gates and
//! evaluations use so that their results do not depend on machine load.
//!
//! # Review fixes
//!
//! Two adversarial reviews confirmed 12 defects (their tests are kept as regression tests:
//! `tests/review_*.rs`, `tests/zsa0_tests/az/review_*`). Before -> after:
//!
//! * **Policy targets were mostly prior + root noise** ([`selfplay::policy_target`],
//!   [`search::RootStats::pruned_visits`]): KataGo policy-target pruning of noised searches.
//!   Total variation the noise adds to the targets, 32 simulations: 0.129 -> 0.030 (the search
//!   itself moves them 0.039 from the prior); target mass on actions with prior < 5%: 8.6% ->
//!   0.85% (0.33% without noise). In the smoke campaign's generation-1 data that mass fell from
//!   10.2% to 0.10%, and the smoke nets' mean policy entropy (on each run's generation-2
//!   positions) no longer climbs: gen000/1/2 0.11 -> 0.33 -> 0.45 nats before, 0.101 -> 0.107
//!   -> 0.110 after. Flat priors had also cut the search depth to about half (above).
//! * **`sims=N` was only a cap** under the 140 ms clock (64 requested, fewer run on 39 of 39
//!   moves under load): now exact, `timecap=1` restores the cap ([`bot`]).
//! * **Late reply -> reversal loop** at low simulation counts: the drain rule above. Seed 4243,
//!   600 ticks, `sims=8`, one reply in 23 a tick late, pre-fix smoke gen001 net: backlog ticks
//!   211 -> 0, direction reversals 248 -> 33 (18 when punctual), score 67,595 -> 111,586
//!   (124,808 when punctual). 0 backlog ticks now for the policy alone, 8-64 simulations and
//!   the 150 ms budget (`late_replies_by_search_size`, `late_replies_at_the_real_budget`).
//! * **`opp=greedy` encoded and evaluated all four animals** (batch 4, ~3x the cost): only the
//!   searchers now. **`depth=0`** recorded no root visit: it acts as 1 ([`search`]).
//! * **Robustness**: a malformed safetensors header returns an error instead of panicking
//!   (offsets past the data, header-length overflow; [`net`], [`shard`]); a panicking model
//!   load no longer poisons the process-wide net cache ([`bot::load_cached`]); the stdio bot
//!   exits 2 before `ready` when the model cannot be loaded ([`stdio_registry`]; it said
//!   `ready`, answered `null` to every state and exited 0).
//! * **Campaign** (`src/zsa0/az`): the gate promotes on a one-sided 95% lower confidence bound
//!   with fresh seeds per generation (an equally strong net was promoted 41-46% of the time,
//!   now 5%; the rerun smoke gates measured +0.00, +0.25 and +0.08 over 8 games each and
//!   promoted none, where the old rule would have promoted gen002); the teacher data is
//!   subsampled to `25% x 0.5^(g-1)` of generation g's training set (greedy one-hot imitation
//!   was 74% and 45% of the policy-loss weight of smoke generations 1 and 2, now 27.7% and
//!   14.1%); unreadable shards are skipped with a warning naming them (training stopped with an
//!   error that did not name the file); the campaign rebuilds its binaries at every start (it
//!   only built missing ones, so it could run stale code).

pub mod bot;
pub mod evaluator;
pub mod features;
pub mod kernels;
pub mod net;
pub mod search;
pub mod selfplay;
pub mod shard;

use zsbots::bots::Registry;

/// Registers `az` in `registry` (the model is loaded in `Bot::init`; a missing model is
/// reported through `Bot::failure`).
pub fn register(registry: &mut Registry) {
    registry.register("az", bot::AZ_HELP, |a| Ok(Box::new(bot::AzBot::new(bot::AzParams::from_args(a)?))));
}

/// The `zsbots` builtins plus `az` (and the other search bots when built with their features).
pub fn registry() -> Registry {
    let mut r = Registry::with_builtins();
    register(&mut r);
    #[cfg(feature = "sister")]
    zsbot_sister::register(&mut r);
    #[cfg(feature = "uct")]
    zsbot_uct::register(&mut r);
    #[cfg(feature = "macro")]
    zsbot_macro::register(&mut r);
    #[cfg(feature = "beam")]
    zsbot_beam::register(&mut r);
    r
}

/// [`registry`] for stdio serving (`zs-az-bot`): `az` loads its model when the bot is built,
/// so a missing or unreadable model ends the process with exit code 2 and an error on stderr
/// *before* it answers `ready` (on the real engine the shim then reports the child as not
/// ready). With the lazy in-process registration the stdio bot said `ready`, answered `null` to
/// every state and exited 0 (review finding,
/// `tests/review_sys_bot.rs::stdio_bot_with_missing_model_fails_visibly`).
pub fn stdio_registry() -> Registry {
    let mut r = registry();
    r.register("az", bot::AZ_HELP, |a| {
        let params = bot::AzParams::from_args(a)?;
        bot::load_cached(&params.model).map_err(|e| format!("az: cannot load model {}: {e}", params.model))?;
        Ok(Box::new(bot::AzBot::new(params)))
    });
    r
}
