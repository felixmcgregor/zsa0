//! Open-loop MCTS (UCT) search bot on the exact simulator (`uct` in the bot registry).
//!
//! # Design
//!
//! * [`bot::UctBot`]: per published state, the hidden-state tracker (`zstracker`) is updated,
//!   `roots` (8) determinized roots are sampled from it (`Tracker::sample_root`: zookeeper
//!   target/counter hypotheses, streaks, own queue, respawn and spawn timers, engine RNG), and
//!   UCT ([`search`]) runs over our own primitive actions until the wall-clock budget (the
//!   driver's budget, 150 ms, minus `margin_ms` = 12 ms; the tracker update counts) or the
//!   fixed work (`iters=N`) is used up. The most visited root action is sent; a direction
//!   equal to the command the engine would repeat anyway is sent as "nothing" (it keeps its
//!   old timestamp, which wins ties for a cell). Decisions only use the observation stream
//!   and the `BotContext`; `act_with_truth` searches from the true engine state only with
//!   `truth=1` (diagnostic: the cost of tracking).
//! * [`search`]: one iteration copies a determinized root (round robin), descends the
//!   open-loop tree of our own action sequences with UCB1 (exploration constant
//!   `max(explore, explore_rel * std(root returns))`, every root action kept at
//!   `>= root_min * sqrt(N)` visits), steps the exact engine one tick per action (opponents
//!   from the cheap opponent model, zookeepers / spawns / scoring exact), expands one node,
//!   rolls out greedily to `horizon` (20) ticks and evaluates: score change (a capture costs
//!   its real 10% plus `cap_pen`), race discounts of power-ups picked up in the simulation,
//!   plus the leaf potential (streak, held / active power-up value, power-up races
//!   `value * p_win(lead) * race_gamma^(depth + distance)`, pellet density, distance to the
//!   nearest food, danger of a targeting zookeeper at distance <= 2). Actions: Up, Down, Left,
//!   Right deduplicated by destination, "stay" (a blocked direction) only with a zookeeper
//!   within `stay_zk` (4), and UseItem while holding.
//! * [`opp`]: each opponent's path is predicted once per move from the root (greedy: race
//!   for the nearest power pellet / Scavenger / Big Moose Juice when no other animal is
//!   clearly nearer, else adjacent food keeping direction, else nearest food); in the
//!   simulation an opponent on its path follows it, otherwise the per-tick greedy policy.
//!   Measured on sisterbottina replays (`zs-uct-oppeval`, 3996 predictions): exact position
//!   after 1 / 3 / 5 / 10 / 20 ticks 81 / 54 / 39 / 18 / 6%, mean Manhattan error
//!   0.4 / 1.7 / 3.2 / 7.0 / 13.9.
//! * [`params::Params`]: every tunable, settable from the spec, e.g.
//!   `builtin:uct:iters=2000,horizon=20,explore=1500`.
//!
//! # Grafted rules (all off by default)
//!
//! `drain=1,slot=1,terr=1,scav_decay=0.98,scav_frac=0.9` turns on:
//! * `drain`: send nothing while a command of ours is still queued (else one late command makes
//!   every later one late);
//! * `slot`: the item slot is a resource: rollouts do not seek cloaks while a spawn is due, a
//!   held cloak / juice does not hide a Scavenger from the evaluation, and a held cloak is used
//!   on a straight move (which `UseItem` does not interrupt) once a spawn is due or a Scavenger
//!   is reachable;
//! * `terr`: [`territory`], the chance of being nearest to the next power-up spawn, times its
//!   expected value, at the expected spawn tick;
//! * `scav_decay`: a held Scavenger is worth the best box from here, discounted per move, so the
//!   bot carries it to a denser box.
//!
//! # Experiment log (development)
//!
//! Dev batches: `[uct, sister x3]`, `--shuffle-seats`, `--timing fixed`, `iters=1000`,
//! seeds 1000-1011, 800 ticks (12 games); sisters are the real C# bot over BotBridge.
//!
//! * v2 (smooth race win probability, racing rollouts and opponents, pickup race discount):
//!   uct 216k +- 30k vs sisters 230k +- 12k, place 2.92; scoring ticks 673 vs 725 of 800.
//! * v3 (root visit floor, adaptive exploration, zookeeper-aware rollouts, food-distance leaf
//!   term, cheaper cloak): uct 233k +- 36k vs 219k +- 15k, place 2.00; three full games
//!   (seeds 2000-2002) found 29-90 ticks per game standing still next to food (a blocked
//!   direction looked as good as moving: values within noise) and a 70-tick hover next to a
//!   Scavenger (rollouts pick it up whatever the first move is, so nothing was urgent).
//! * v4 (stay only near a zookeeper, power-up values discounted by pickup tick, constant held
//!   Scavenger value, tree reuse): scoring ticks fell to 654: the reused (stale) visit counts
//!   decided moves the fresh statistics rated lower. Reuse is off by default (`reuse=0`).
//! * v5 = shipped defaults (v4 without reuse): uct 221k +- 27k vs 232k +- 14k, place 2.33 vs
//!   2.56; scoring ticks 727 vs 712, streak resets 1.3 vs 5.7, captures 0.08 vs 0.06; the
//!   remaining gap was the Scavenger share (5 of 27; the animal nearest at spawn won 27 of 29
//!   races).
//!
//! # Measured strength (v5 defaults, 150 ms wall-clock, timing model, 2000-tick games)
//!
//! * `[uct, sister x3]`, 24 games, seeds 5000-5023, `--shuffle-seats`: uct 586k +- 40k, mean
//!   place 2.12 +- 0.49, 10 wins (41.7%), 0.08 captures per game; sisters 555k +- 14k, place
//!   2.62 +- 0.16, 19.4% wins, 0.39 captures. Paired: uct ahead in 15 of 24 games, placement
//!   -0.50 (95% CI -1.15 .. +0.15), score +31.8k (-8.6k .. +72.2k): ahead on every point
//!   estimate, not significant at 24 games (about 75 games for 80% power).
//! * `[uct, refbot, refbot, greedy]`, 12 games, seeds 6000-6011: uct first in all 12.
//! * Think time 138 ms mean, p99 <= 149 ms in every game; 6 of about 72k moves took more than
//!   180 ms (max 209 ms), all with the machine's load average above 30; no late command.
//!   Iterations per move: 1700-5300 depending on machine load (about 5100 at load 10).
//! * Tracker gap at the decision level (`zs-uct-probe --gap`, 3 games, 297 decisions at
//!   `iters=2000`): the tracker-based decision equals the truth-based one 93.9% of the time,
//!   two truth-based searches with different seeds agree 93.3% of the time. Game level
//!   (`truth=1`, the first 12 seeds of the sister run, under a heavier machine load): 570k,
//!   place 2.08, against 552k, place 2.33 with the tracker on those seeds; paired difference
//!   +18k (95% CI -64k .. +100k), i.e. lost in the game-to-game noise.
//!
//! # Binaries
//!
//! `zs-uct-arena` (the arena with `uct` registered), `zs-uct-bot` (stdio, for the arena's
//! `stdio:` players and the real engine through `dotnet/SignalRShim`), `zs-uct-probe` (rebuild
//! a replay state and show the bot's search there, from the truth or through the tracker) and
//! `zs-uct-oppeval` (opponent model accuracy on replays).

pub mod bot;
pub mod grid;
pub mod opp;
pub mod params;
pub mod replay;
pub mod search;
pub mod territory;

pub use bot::UctBot;
pub use params::Params;

use zsbots::bots::Registry;

/// Adds `uct` to `registry`.
pub fn register(registry: &mut Registry) {
    registry.register(
        "uct",
        "open-loop UCT over own actions on the exact simulator, tracker-based [iters=N ms=N roots=K horizon=H explore=E truth=0|1 ...]",
        |a| Ok(Box::new(UctBot::new(Params::from_args(a)?))),
    );
}

/// The builtin bots plus `uct`.
pub fn registry() -> Registry {
    let mut r = Registry::with_builtins();
    register(&mut r);
    r
}
