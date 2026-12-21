//! Bots for the exact Zooscape simulator (`zooscape` crate): the observation type and bot
//! interface, the hidden-state tracker, baseline and search bots, and the arena.
//!
//! * [`obs`], [`bot`]: what a bot sees and the interface every bot implements.
//! * [`bots`]: baseline bots (`random`, `greedy`, `refbot`, ...) and the [`bots::Registry`] that
//!   builds bots from spec strings.
//! * [`arena`]: games between bots on the simulator (`zs-arena`), with a timing model that
//!   mirrors the real engine; [`stats`] summarises the results; [`shadow`] compares two bots
//!   action by action on the same observations.
//! * [`external`]: drives any `docs/BOT_PROTOCOL.md` process as a bot; [`stdio`] serves an
//!   in-process bot over that protocol (`zs-bot`).
//!
//! See `PLAN.md` and `docs/BOT_PROTOCOL.md` at the repository root.

pub mod arena;
pub mod bot;
pub mod bots;
pub mod external;
pub mod obs;
pub mod rng;
pub mod shadow;
pub mod stats;
pub mod stdio;
pub mod sys;
