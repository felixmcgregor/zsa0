//! The interface every in-process bot implements. The arena (`zs-arena`), the stdio wrapper
//! (`zs-bot`, used on the real engine through `dotnet/SignalRShim`) and external stdio bots
//! (`docs/BOT_PROTOCOL.md`) all drive bots through the same sequence: `init` once, then one
//! `act` per published state, in order.

use std::time::Duration;

use crate::obs::Observation;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;

/// Public information a bot gets once at the start. The competition settings are public
/// (`EC2025/Zooscape/appsettings.json`), so search bots may simulate with them.
#[derive(Clone, Debug)]
pub struct BotContext {
    /// This bot's animal id (a GUID string, as in [`crate::obs::ObsAnimal::id`]).
    pub me: String,
    /// The engine's tick length in milliseconds (200 in the competition).
    pub tick_ms: u64,
    /// Game settings the bot may assume (seed/RNG state are *not* known to bots).
    pub settings: Settings,
}

/// Engine action integers (`BotAction`).
pub mod action {
    pub const UP: u8 = 1;
    pub const DOWN: u8 = 2;
    pub const LEFT: u8 = 3;
    pub const RIGHT: u8 = 4;
    pub const USE_ITEM: u8 = 5;
}

pub trait Bot: Send {
    /// Short name for logs and result tables.
    fn name(&self) -> String;

    /// Called once before the first observation.
    fn init(&mut self, ctx: &BotContext);

    /// Decide what to send after seeing `obs` (the state after tick `obs.tick`). `None` means
    /// "send nothing": the engine then repeats this animal's last command (with its original
    /// timestamp). `budget` is the wall-clock time the bot should stay within.
    fn act(&mut self, obs: &Observation, budget: Duration) -> Option<u8>;

    /// Arena-only variant of [`Bot::act`] that also receives the true engine state, for
    /// perfect-information baselines (an upper bound on what tracking + search can reach).
    /// Never available on the real engine. The default ignores the truth.
    fn act_with_truth(&mut self, obs: &Observation, _truth: &Game, budget: Duration) -> Option<u8> {
        self.act(obs, budget)
    }

    /// Optional one-line debug text for the last decision (shown in replays).
    fn note(&self) -> Option<String> {
        None
    }

    /// `Some(reason)` once the bot has failed for good (an external process died, hung or never
    /// started). A failed bot sends nothing for the rest of the game. In-process bots normally
    /// keep the default.
    fn failure(&self) -> Option<String> {
        None
    }

    /// Called once after the last observation (the game is over). External bots get `end` and
    /// are shut down here.
    fn finish(&mut self) {}
}
