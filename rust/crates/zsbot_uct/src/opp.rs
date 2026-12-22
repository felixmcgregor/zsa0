//! Opponent model: each opponent follows a greedy path predicted once per move from the root
//! (nearest food first, preferring to keep its direction, eating as it goes). While an opponent
//! is where its path says it should be, the simulation sends the path's next direction for it;
//! once it is not (captured, blocked, ...), it falls back to the per-tick greedy policy
//! ([`crate::search::greedy_dir`]).
//!
//! Every opponent sends a fresh command every tick, like sisterbottina and the in-process
//! baselines do, so in a tie for a cell an opponent beats our own fresh command but loses to
//! our repeated one (see `Search::step`).

use crate::grid::{dir_of, is_food, reverse, Grid};

#[derive(Clone, Debug, Default)]
pub struct OppPath {
    /// `pos[t]`: the predicted cell before tick `t + 1` of the simulation (`pos[0]` = root).
    pub pos: Vec<u32>,
    /// `dirs[t]`: the direction sent for tick `t + 1`.
    pub dirs: Vec<u8>,
}

/// Greedy path of `len` moves from `start` on the root cells `cells`. With `follow` (the
/// distance field of a power-up it races for) it first walks down that field to the target.
pub fn predict_path(
    grid: &mut Grid,
    cells: &[u8],
    start: usize,
    start_dir: u8,
    holding: bool,
    len: usize,
    follow: Option<&[u16]>,
) -> OppPath {
    let mut eaten: Vec<u32> = Vec::with_capacity(len);
    let mut pos = start;
    let mut prev = start_dir;
    let mut holding = holding;
    let mut out = OppPath {
        pos: Vec::with_capacity(len + 1),
        dirs: Vec::with_capacity(len),
    };
    out.pos.push(start as u32);
    let mut follow = follow;
    for _ in 0..len {
        if let Some(field) = follow {
            // Racing: a neighbour one step nearer the target (straight on first).
            let here = if field[pos] != crate::grid::FAR {
                field[pos]
            } else {
                (0..4)
                    .map(|k| grid.nbr[pos][k] as usize)
                    .filter(|&d| d != pos)
                    .map(|d| field[d].saturating_add(1))
                    .min()
                    .unwrap_or(crate::grid::FAR)
            };
            let mut step = None;
            if here != 0 && here != crate::grid::FAR {
                let mut order = [0usize, 1, 2, 3];
                if (1..=4).contains(&prev) {
                    order.swap(0, prev as usize - 1);
                }
                for &k in &order {
                    let d = grid.nbr[pos][k] as usize;
                    if d != pos && field[d] < here {
                        step = Some(k);
                        break;
                    }
                }
            }
            match step {
                Some(k) => {
                    let next = grid.nbr[pos][k] as usize;
                    if !holding && is_food(cells[next], false) && !is_food(cells[next], true) {
                        holding = true;
                    }
                    eaten.push(next as u32);
                    out.dirs.push(dir_of(k));
                    out.pos.push(next as u32);
                    pos = next;
                    prev = dir_of(k);
                    if field[next] == 0 {
                        follow = None;
                    }
                    continue;
                }
                None => follow = None,
            }
        }
        let choice = {
            let food = |c: usize| is_food(cells[c], holding) && !eaten.contains(&(c as u32));
            // Adjacent food, straight on first, reversing last.
            let mut order = [0usize, 1, 2, 3];
            if (1..=4).contains(&prev) {
                let s = prev as usize - 1;
                order.swap(0, s);
            }
            let rev = reverse(prev);
            if rev != 0 {
                let r = rev as usize - 1;
                if let Some(pos_r) = order.iter().position(|&k| k == r) {
                    order[pos_r..].rotate_left(1);
                }
            }
            let mut choice = None;
            for &k in &order {
                let d = grid.nbr[pos][k] as usize;
                if d != pos && food(d) {
                    choice = Some(k);
                    break;
                }
            }
            if choice.is_none() {
                choice = grid.nearest_food_dir(pos, 1200, food).map(|(k, _)| k);
            }
            match choice {
                Some(k) => k,
                None => {
                    // Nothing to eat: keep going straight if possible, else any open move.
                    let mut k_any = None;
                    for &k in &order {
                        if grid.nbr[pos][k] as usize != pos {
                            k_any = Some(k);
                            break;
                        }
                    }
                    k_any.unwrap_or(0)
                }
            }
        };
        let next = grid.nbr[pos][choice] as usize;
        if !holding && is_food(cells[next], false) && !is_food(cells[next], true) {
            holding = true;
        }
        eaten.push(next as u32);
        out.dirs.push(dir_of(choice));
        out.pos.push(next as u32);
        pos = next;
        prev = dir_of(choice);
    }
    out
}
