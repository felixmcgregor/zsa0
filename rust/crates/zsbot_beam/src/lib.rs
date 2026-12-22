//! Beam search bot on the exact simulator (the non-UCT control of phase 2, see `PLAN.md`).
//!
//! Every tick the bot
//!
//! 1. feeds the observation to the hidden-state tracker (`zstracker`) and takes its point
//!    estimate as the main root plus `dets` determinized samples (`Tracker::sample_root`);
//!    power-up spawning is switched off inside the horizon (the search only exploits power-ups
//!    that exist);
//! 2. rolls a cheap opponent policy out on every root ([`opp`]: nearest pellet / power-up with
//!    zookeeper avoidance; a different variant per root) to give the other animals an action
//!    for every tick; zookeepers, pellets and timers follow the engine exactly;
//! 3. runs a beam search over its own action sequences on the main root ([`search`]): depth
//!    `depth` ticks, width adapted to the time left (or fixed in fixed-work mode), children
//!    ranked by discounted score gain - capture/zookeeper-proximity penalties + a leaf value
//!    (pellet potential, streak, held/active power-up, attraction of power-ups still on the
//!    map, and the chance of being closest to the *next* power-up when it spawns:
//!    [`territory`]), deduplicated by (position, power-up state), the previous plan kept as a
//!    seed;
//! 4. re-scores the best plan per first action and the best plans overall on the other roots
//!    and plays the first action of the plan with the best mean, sending nothing when that
//!    action repeats the command the engine repeats anyway (the repeated command keeps its old
//!    timestamp, so the move is processed before the opponents' fresh commands).
//!
//! Budget: in wall-clock mode the whole decision (tracker update included) is measured from the
//! call to `act`. Opponent rollouts stop at 45% of the budget (the others then repeat their last
//! command) and the extra roots are skipped past 30%; the search stops at `budget - reserve`
//! (reserve = smoothed re-scoring time, at most a quarter of the budget), checking the clock
//! every 4 expanded nodes and dropping a layer that runs late; the re-scoring is skipped if it
//! would end later than `budget - 1.5 ms`; the first search layer is always expanded so there
//! is always a plan. The beam is sized from a per-child time estimate and saturates through the
//! deduplication, so a decision usually takes 50-70 ms of the 150 (`fill=1` sizes every layer
//! from the time left instead). Slow decisions are only a problem when they overrun the tick:
//! the late command is queued, and the bot then sends nothing until its queue is empty (sending
//! every tick would keep a one-command backlog for the rest of the game).
//! Fixed-work mode (`iters`/`width`) has no clock checks and is deterministic given the seed.
//!
//! Spec: `builtin:beam[:key=value,...]`, keys in [`bot::Params`] (e.g. `iters=20000` for fixed
//! work, `ms=150` for a wall-clock budget, `truth=1` to search from the true state in the arena).
//! Binaries: `zs-beam-arena` (the arena with `beam` in its registry), `zs-beam-bot` (stdio,
//! for `stdio:` players and `dotnet/SignalRShim`) and `zs-beam-bench` (timings).

pub mod bot;
pub mod grid;
pub mod opp;
pub mod search;
pub mod territory;

pub use bot::{BeamBot, Params};
use zsbots::bots::Registry;

/// Adds `beam` to `registry`.
pub fn register(registry: &mut Registry) {
    registry.register(
        "beam",
        "beam search over own move sequences on the exact simulator [iters=N|width=W, depth=40, ms=150, dets=3, truth=0, ...]",
        |a| Ok(Box::new(BeamBot::new(Params::from_args(a)?))),
    );
}

/// The builtin bots plus `beam`.
pub fn registry() -> Registry {
    let mut r = Registry::with_builtins();
    register(&mut r);
    r
}
