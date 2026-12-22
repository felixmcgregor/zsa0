//! What the ported `BotService.ProcessState` reads from a `GameState`: the cell grid, the
//! animals (in the engine's order) and the zookeepers, built either from an [`Observation`]
//! (the real input) or from a simulator [`Game`] (for the opponent model inside searches).

use zooscape::engine::game::Game;
use zsbots::obs::Observation;

/// One animal as the bot sees it (`Models/Animal.cs`, the fields the bot reads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimalView {
    pub x: i32,
    pub y: i32,
    pub score: i32,
    /// `HeldPowerUp` (`PowerUpType` integer).
    pub held: Option<u8>,
    /// `ActivePowerUp.Type` (`PowerUpType` integer).
    pub active: Option<u8>,
}

/// A `GameState` reduced to what the bot uses. `animals` are in wire order (the engine's
/// dictionary enumeration order), `zookeepers` in spawn order, `me` is the index of the bot's own
/// animal in `animals` (`None`: the bot's id is not in the state).
#[derive(Clone, Debug)]
pub struct View<'a> {
    pub tick: i32,
    pub width: i32,
    pub height: i32,
    /// `cells[y * width + x]`.
    pub cells: &'a [u8],
    pub animals: Vec<AnimalView>,
    /// `(y, x)` of every zookeeper, in wire order.
    pub zookeepers: Vec<(i32, i32)>,
    pub me: Option<usize>,
}

impl<'a> View<'a> {
    /// The view of the animal with id `me` on a published observation.
    pub fn from_obs(obs: &'a Observation, me: &str) -> View<'a> {
        let animals = obs
            .animals
            .iter()
            .map(|a| AnimalView {
                x: a.x,
                y: a.y,
                score: a.score,
                held: a.held,
                active: a.active.map(|p| p.kind),
            })
            .collect();
        View {
            tick: obs.tick,
            width: obs.width,
            height: obs.height,
            cells: &obs.cells,
            animals,
            zookeepers: obs.zookeepers.iter().map(|z| (z.y, z.x)).collect(),
            me: obs.animals.iter().position(|a| a.id == me),
        }
    }

    /// The view animal `animal` (index into `game.animals`) would get if `game` were published
    /// now (same as [`Observation::from_game`]: animals in `shared.animal_order`).
    pub fn from_game(game: &'a Game, animal: usize) -> View<'a> {
        let order = &game.shared.animal_order;
        let animals = order
            .iter()
            .map(|&i| {
                let a = &game.animals[i];
                AnimalView {
                    x: a.x,
                    y: a.y,
                    score: a.score,
                    held: a.held.map(|k| k as u8),
                    active: a.active.map(|p| p.kind as u8),
                }
            })
            .collect();
        View {
            tick: game.tick,
            width: game.width(),
            height: game.height(),
            cells: &game.cells,
            animals,
            zookeepers: game.zookeepers.iter().map(|z| (z.y, z.x)).collect(),
            me: order.iter().position(|&i| i == animal),
        }
    }
}
