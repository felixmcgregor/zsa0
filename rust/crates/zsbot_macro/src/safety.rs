//! Short exact safety check: after our first move, is there a continuation that is not
//! captured for the next few ticks? Zookeepers are the engine's own (exact given their tracked
//! targets), opponents follow the model, our moves are searched depth-first (moves away from
//! the zookeepers first, one "stand still" option).

use crate::map::{MapInfo, DIRS, NONE};
use crate::sim::{self, RootInfo, Scratch, Zk};
use zooscape::engine::game::Game;

/// Ticks (out of `depth`) we can stay uncaptured when we play `action` now and the best
/// continuation afterwards. `budget` caps the number of simulated nodes; when it runs out the
/// unexplored rest counts as safe.
pub fn survival(game: &Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch, action: u8, depth: u32, budget: &mut u32) -> u32 {
    if depth == 0 {
        return 0;
    }
    let me = root.me;
    let caught = game.animals[me].captured;
    let mut g = game.clone();
    let zk = Zk::of(&g);
    sim::sim_step(&mut g, map, root, sc, &zk, action);
    if g.animals[me].captured != caught {
        return 0;
    }
    1 + escape(&g, map, root, sc, depth - 1, caught, budget)
}

fn escape(g: &Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch, depth: u32, caught: i32, budget: &mut u32) -> u32 {
    if depth == 0 || g.game_over {
        return depth;
    }
    let me = root.me;
    let a = &g.animals[me];
    let zk = Zk::of(g);
    if zk.min_manhattan(a.x, a.y) > depth as i32 + 1 || *budget == 0 {
        return depth;
    }
    // Candidate moves, the ones ending farthest from the zookeepers first; at most one
    // blocked move (= standing still).
    let mut moves: Vec<(i32, u8)> = Vec::with_capacity(5);
    let mut have_stay = false;
    for d in DIRS {
        let nb = map.step_from(a.x, a.y, d);
        if nb == NONE {
            if !have_stay {
                have_stay = true;
                moves.push((zk.min_manhattan(a.x, a.y), d));
            }
            continue;
        }
        let (nx, ny) = map.xy(nb);
        moves.push((zk.min_manhattan(nx, ny), d));
    }
    moves.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    let mut best = 0;
    for &(_, d) in &moves {
        if *budget == 0 {
            return depth;
        }
        *budget -= 1;
        if sc.out_of_time(*budget) {
            // Out of time: the unexplored rest counts as safe.
            *budget = 0;
            return depth;
        }
        let mut g2 = g.clone();
        sim::sim_step(&mut g2, map, root, sc, &zk, d);
        if g2.animals[me].captured != caught {
            continue;
        }
        let s = 1 + escape(&g2, map, root, sc, depth - 1, caught, budget);
        if s > best {
            best = s;
            if best >= depth {
                return depth;
            }
        }
    }
    best
}
