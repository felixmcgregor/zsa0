//! The zookeeper rule, restated so the tracker can run it for any hypothesis about a
//! zookeeper's hidden state against the world the zookeeper saw at its turn.
//!
//! Mirrors `ZookeeperService.CalculateZookeeperDirection` / `PickTargetAnimal` and
//! `GameStateService.MoveZookeeper` (see `zooscape::engine::game`, which this must agree with;
//! the integration tests check it against the engine through every zookeeper event). The A*
//! first step comes from the engine's own memoised port ([`Shared::zookeeper_step`]), so path
//! tie-breaking is exact.

use zooscape::engine::game::{dir, Shared};

/// What zookeeper `z` sees of animal `i` at its turn: the position at that moment (after the
/// animal phase; caged if an earlier zookeeper captured it this tick) and `IsViable` as the
/// animal phase left it (stale `true` for an animal an earlier zookeeper captured).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimalView {
    pub x: i32,
    pub y: i32,
    pub viable: bool,
}

/// The hidden state of one zookeeper the tracker reasons about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ZkState {
    pub target: Option<usize>,
    pub counter: i32,
}

/// Result of one zookeeper turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkTurn {
    pub dir: u8,
    pub next: ZkState,
}

/// `PickTargetAnimal`: the viable animal with the strictly smallest Manhattan distance; no
/// target on a tie. `order` is the engine's enumeration order (only decides which of several
/// equally near animals is "first", which never matters because a tie means no target).
pub fn pick_target(zk: (i32, i32), animals: &[AnimalView], order: &[usize]) -> Option<usize> {
    let mut valid = [0usize; 8];
    let mut count = 0;
    for &i in order {
        if i < animals.len() && animals[i].viable && count < valid.len() {
            valid[count] = i;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    if count == 1 {
        return Some(valid[0]);
    }
    let distance =
        |i: usize| ((zk.0 - animals[i].x).abs() + (zk.1 - animals[i].y).abs()) as f64;
    let mut first = valid[0];
    for &i in &valid[1..count] {
        if distance(i) < distance(first) {
            first = i;
        }
    }
    let nearest = distance(first);
    let ties = valid[..count]
        .iter()
        .filter(|&&i| (distance(i) - nearest).abs() < 1e-10)
        .count();
    if ties > 1 {
        None
    } else {
        Some(first)
    }
}

/// `CalculateZookeeperDirection` for a zookeeper at `zk` in hidden state `state`.
pub fn zk_turn(
    shared: &Shared,
    zk: (i32, i32),
    state: ZkState,
    animals: &[AnimalView],
    retarget: i32,
) -> ZkTurn {
    let mut target = state.target;
    if target.is_none() {
        target = pick_target(zk, animals, &shared.animal_order);
    }
    let idle = |counter| ZkTurn { dir: dir::IDLE, next: ZkState { target: None, counter } };
    let Some(t) = target else {
        return idle(state.counter);
    };
    let Some(animal) = animals.get(t) else {
        return idle(state.counter);
    };
    if !animal.viable {
        return idle(state.counter);
    }
    let Some(direction) = shared.zookeeper_step(zk, (animal.x, animal.y)) else {
        return idle(state.counter);
    };
    let mut counter = state.counter.wrapping_add(1);
    let mut next_target = Some(t);
    if counter >= retarget {
        next_target = None;
        counter = 0;
    }
    ZkTurn { dir: direction, next: ZkState { target: next_target, counter } }
}

/// `GridCoords + Direction`.
#[inline]
pub fn step(x: i32, y: i32, direction: u8) -> (i32, i32) {
    match direction {
        dir::UP => (x, y - 1),
        dir::DOWN => (x, y + 1),
        dir::LEFT => (x - 1, y),
        dir::RIGHT => (x + 1, y),
        _ => (x, y),
    }
}

/// `GameStateService.MoveZookeeper`: no wrap-around.
pub fn zk_move(shared: &Shared, zk: (i32, i32), direction: u8) -> (i32, i32) {
    let (nx, ny) = step(zk.0, zk.1, direction);
    if shared.in_bounds(nx, ny) && shared.traversable[shared.index(nx, ny)] {
        (nx, ny)
    } else {
        zk
    }
}

/// `GameStateService.MoveAnimal`: wrap-around, blocked by walls and cages.
pub fn animal_move(shared: &Shared, from: (i32, i32), direction: u8) -> (i32, i32) {
    let (w, h) = (shared.width, shared.height);
    let (rx, ry) = step(from.0, from.1, direction);
    let nx = (rx + w) % w;
    let ny = (ry + h) % h;
    if !traversable(shared, nx, ny) {
        from
    } else {
        (nx, ny)
    }
}

/// The direction of a one-step zookeeper move `from -> to` (`IDLE` if it did not move, `None`
/// if `to` is not reachable in one move).
pub fn zk_move_dir(from: (i32, i32), to: (i32, i32)) -> Option<u8> {
    match (to.0 - from.0, to.1 - from.1) {
        (0, 0) => Some(dir::IDLE),
        (0, -1) => Some(dir::UP),
        (0, 1) => Some(dir::DOWN),
        (-1, 0) => Some(dir::LEFT),
        (1, 0) => Some(dir::RIGHT),
        _ => None,
    }
}

/// `IsTraversable` of the cell at `(x, y)` (static: walls and cages never change).
#[inline]
pub fn traversable(shared: &Shared, x: i32, y: i32) -> bool {
    shared.traversable[(y * shared.width + x) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::game::Game;
    use zooscape::engine::settings::Settings;

    fn shared() -> std::sync::Arc<Shared> {
        let mut s = Settings::competition();
        s.world_map = "string:1111111\n1422241\n1212121\n1223221\n1212121\n1422241\n1111111".to_string();
        Game::new(&s, 1).shared.clone()
    }

    fn view(x: i32, y: i32, viable: bool) -> AnimalView {
        AnimalView { x, y, viable }
    }

    #[test]
    fn nearest_viable_animal_or_nobody_on_a_tie() {
        let order = [0, 1];
        assert_eq!(pick_target((3, 3), &[view(1, 3, true), view(5, 3, true)], &order), None);
        assert_eq!(pick_target((3, 3), &[view(1, 3, true), view(4, 3, true)], &order), Some(1));
        assert_eq!(pick_target((3, 3), &[view(1, 3, true), view(4, 3, false)], &order), Some(0));
        assert_eq!(pick_target((3, 3), &[view(1, 3, false), view(4, 3, false)], &order), None);
        // A tie between the two nearest makes no target even with a third farther away.
        let three = [view(1, 3, true), view(5, 3, true), view(3, 0, true)];
        assert_eq!(pick_target((3, 3), &three, &[2, 0, 1]), None);
    }

    #[test]
    fn idle_turns_keep_the_counter_and_drop_the_target() {
        let sh = shared();
        let off = view(5, 5, false);
        let animals = [view(3, 1, true), off, off, off];
        // Target not viable: idle, target dropped, counter kept.
        let t = zk_turn(&sh, (3, 3), ZkState { target: Some(1), counter: 7 }, &animals, 20);
        assert_eq!(t, ZkTurn { dir: dir::IDLE, next: ZkState { target: None, counter: 7 } });
        // Target in its cage (not walkable for zookeepers): no path, idle.
        let caged = [view(1, 1, true), off, off, off];
        let t = zk_turn(&sh, (3, 3), ZkState { target: Some(0), counter: 4 }, &caged, 20);
        assert_eq!(t, ZkTurn { dir: dir::IDLE, next: ZkState { target: None, counter: 4 } });
        // No target and nobody to pick: idle.
        let none = [view(3, 1, false), off, off, off];
        let t = zk_turn(&sh, (3, 3), ZkState { target: None, counter: 3 }, &none, 20);
        assert_eq!(t, ZkTurn { dir: dir::IDLE, next: ZkState { target: None, counter: 3 } });
    }

    #[test]
    fn moves_count_up_to_the_retarget() {
        let sh = shared();
        let off = view(5, 5, false);
        let animals = [view(3, 1, true), off, off, off];
        let t = zk_turn(&sh, (3, 3), ZkState { target: None, counter: 0 }, &animals, 20);
        assert_eq!(t, ZkTurn { dir: dir::UP, next: ZkState { target: Some(0), counter: 1 } });
        // The 20th move still goes towards the target, then the target is dropped.
        let t = zk_turn(&sh, (3, 3), ZkState { target: Some(0), counter: 19 }, &animals, 20);
        assert_eq!(t, ZkTurn { dir: dir::UP, next: ZkState { target: None, counter: 0 } });
        assert_eq!(zk_move(&sh, (3, 3), dir::UP), (3, 2));
        assert_eq!(zk_move(&sh, (3, 2), dir::LEFT), (3, 2));
        // Animals wrap around and are blocked by walls and cages.
        assert_eq!(animal_move(&sh, (2, 1), dir::LEFT), (2, 1));
        assert_eq!(zk_move_dir((3, 3), (3, 2)), Some(dir::UP));
    }
}
