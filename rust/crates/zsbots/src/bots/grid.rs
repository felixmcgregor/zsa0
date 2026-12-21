//! Small grid helpers over an [`Observation`] for the baseline bots.

use crate::bot::action;
use crate::obs::Observation;
use zooscape::engine::game::cell;

/// The four movement actions in a fixed order.
pub const DIRECTIONS: [u8; 4] = [action::UP, action::DOWN, action::LEFT, action::RIGHT];

/// `(dx, dy)` of a movement action.
#[inline]
pub fn delta(direction: u8) -> (i32, i32) {
    match direction {
        action::UP => (0, -1),
        action::DOWN => (0, 1),
        action::LEFT => (-1, 0),
        action::RIGHT => (1, 0),
        _ => (0, 0),
    }
}

/// Where an animal ends up when moving from `(x, y)` in `direction` on an empty map: animals
/// wrap around the map edges (`GameStateService.MoveAnimal`).
#[inline]
pub fn step_wrapped(obs: &Observation, x: i32, y: i32, direction: u8) -> (i32, i32) {
    let (dx, dy) = delta(direction);
    (
        (x + dx).rem_euclid(obs.width),
        (y + dy).rem_euclid(obs.height),
    )
}

/// Whether an animal can enter `(x, y)` (everything but walls and cages).
#[inline]
pub fn enterable(obs: &Observation, x: i32, y: i32) -> bool {
    cell::is_traversable(obs.cell(x, y))
}

/// Plain Manhattan distance (zookeepers do not wrap).
#[inline]
pub fn manhattan(a: (i32, i32), b: (i32, i32)) -> i32 {
    (a.0 - b.0).abs() + (a.1 - b.1).abs()
}

/// Distance from `p` to the nearest zookeeper (`i32::MAX` if there is none).
pub fn nearest_zookeeper(obs: &Observation, p: (i32, i32)) -> i32 {
    obs.zookeepers
        .iter()
        .map(|z| manhattan(p, (z.x, z.y)))
        .min()
        .unwrap_or(i32::MAX)
}
