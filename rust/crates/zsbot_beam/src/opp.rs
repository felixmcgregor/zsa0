//! Opponent prediction: a cheap policy that is rolled out once per decision (open loop) to give
//! the other animals an action for every tick of the search horizon.
//!
//! The policy walks to the nearest pellet / power pellet / power-up (when it can pick one up)
//! along a shortest path with the animals' wrap-around, keeps its current direction on ties,
//! and avoids cells within `avoid` (Manhattan) of a zookeeper when it can. It is a crude stand-in
//! for sisterbottina (which searches for pellet clusters with Dijkstra and keeps wide zookeeper
//! margins); its job is to tell the search roughly where the opponents will be, which decides
//! which pellets disappear and which animal a zookeeper picks when it retargets.

use crate::grid::{Grid, MOVES, NONE};
use crate::search::PuTarget;
use zooscape::engine::game::{action, cell, Game};

#[derive(Clone, Copy, Debug)]
pub struct OppModel {
    /// Cells within this Manhattan distance of a zookeeper are avoided when possible.
    pub avoid: i32,
    /// Prefer the current direction among equally short paths.
    pub momentum: bool,
    /// Cells a BFS may visit before giving up.
    pub limit: usize,
}

impl Default for OppModel {
    fn default() -> Self {
        OppModel {
            avoid: 2,
            momentum: true,
            limit: 900,
        }
    }
}

/// The policy's action for animal `j` in `g` (always a move).
pub fn choose(g: &Game, grid: &mut Grid, j: usize, m: &OppModel) -> u8 {
    let a = &g.animals[j];
    let start = grid.idx(a.x, a.y);
    let holding = a.held.is_some();
    let cells = &g.cells;
    let target = |c: usize| match cells[c] {
        cell::PELLET | cell::POWER_PELLET => true,
        cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE => !holding,
        _ => false,
    };
    let mut zk = [(i32::MIN, i32::MIN); 8];
    let nz = g.zookeepers.len().min(8);
    for (k, z) in g.zookeepers.iter().take(8).enumerate() {
        zk[k] = (z.x, z.y);
    }
    let w = grid.w;
    let avoid = m.avoid;
    let blocked = |c: usize| {
        let (x, y) = ((c as i32) % w, (c as i32) / w);
        zk[..nz]
            .iter()
            .any(|&(zx, zy)| (zx - x).abs() + (zy - y).abs() <= avoid)
    };
    let prefer = if m.momentum { a.dir } else { 0 };
    if avoid >= 0 {
        if let Some((d, _)) = grid.first_step_to(start, prefer, m.limit, target, blocked) {
            return d;
        }
    }
    if let Some((d, _)) = grid.first_step_to(start, prefer, m.limit, target, |_| false) {
        return d;
    }
    // Nothing to eat in reach: keep going if possible, else take the first open move.
    if (1..=4).contains(&a.dir) && grid.nbr[start][(a.dir - 1) as usize] != NONE {
        return a.dir;
    }
    for k in 0..4 {
        if grid.nbr[start][k] != NONE {
            return MOVES[k];
        }
    }
    action::UP
}

/// Enqueues one tick's commands and runs the tick. Other animals' commands (`others[j]`,
/// `None` = send nothing) are enqueued first, in index order; then ours, unless it repeats the
/// command the engine would repeat anyway (same action, empty queue, not `UseItem`): sending
/// nothing keeps the old timestamp, so our move is processed before the others' fresh commands.
/// Our fresh commands are assumed to arrive after the opponents' (we think longer).
#[inline]
pub fn step(g: &mut Game, me: usize, mine: u8, others: &[Option<u8>; 4]) -> bool {
    for (j, a) in others.iter().enumerate() {
        if j != me {
            if let Some(a) = *a {
                g.enqueue(j, a);
            }
        }
    }
    if sends(g, me, mine) {
        g.enqueue(me, mine);
    }
    g.tick()
}

/// Whether `mine` has to be sent (see [`step`]).
#[inline]
pub fn sends(g: &Game, me: usize, mine: u8) -> bool {
    let a = &g.animals[me];
    !(mine != action::USE_ITEM && a.queue.is_empty() && a.last_cmd.map(|c| c.action) == Some(mine))
}

/// Power-up races, the way sisterbottina decides them: an animal heads for a power pellet,
/// Scavenger or Big Moose Juice when no other animal is more than 2 steps closer to it. Returns
/// per animal the index into `targets` it races for.
pub fn claims(root: &Game, grid: &Grid, targets: &[PuTarget], me: usize) -> [Option<usize>; 4] {
    let mut out = [None; 4];
    let n = root.animals.len().min(4);
    let pos: Vec<usize> = root.animals.iter().map(|a| grid.idx(a.x, a.y)).collect();
    for j in 0..n {
        if j == me {
            continue;
        }
        let mut best: Option<(u16, usize)> = None;
        for (ti, t) in targets.iter().enumerate() {
            if !matches!(t.kind, cell::POWER_PELLET | cell::SCAVENGER | cell::BIG_MOOSE_JUICE) {
                continue;
            }
            let dj = t.dist[pos[j]];
            if dj == u16::MAX || dj > 80 {
                continue;
            }
            let other = (0..n).filter(|&k| k != j).map(|k| t.dist[pos[k]]).min().unwrap_or(u16::MAX);
            if dj as u32 <= other as u32 + 2 && best.is_none_or(|(d, _)| dj < d) {
                best = Some((dj, ti));
            }
        }
        out[j] = best.map(|(_, ti)| ti);
    }
    out
}

/// One step of animal `j` down the distance map of `t` (avoiding zookeepers when possible).
fn toward(g: &Game, grid: &Grid, j: usize, t: &PuTarget, m: &OppModel) -> Option<u8> {
    let a = &g.animals[j];
    let c = grid.idx(a.x, a.y);
    let here = t.dist[c];
    if here == 0 || here == u16::MAX {
        return None;
    }
    let mut best: Option<(bool, bool, u8)> = None;
    for k in 0..4 {
        let n = grid.nbr[c][k];
        if n == NONE || t.dist[n as usize] >= here {
            continue;
        }
        let (x, y) = grid.xy(n as usize);
        let safe = !g
            .zookeepers
            .iter()
            .any(|z| (z.x - x).abs() + (z.y - y).abs() <= m.avoid);
        let straight = m.momentum && a.dir == MOVES[k];
        let cand = (safe, straight, MOVES[k]);
        if best.is_none_or(|b| (cand.0, cand.1) > (b.0, b.1)) {
            best = Some(cand);
        }
    }
    best.map(|b| b.2)
}

/// Rolls the policy out for `depth` ticks from `root`: `out[k][j]` is animal `j`'s action in
/// the `k`-th tick (our own entry is the plan's or the policy's action, used only to move our
/// animal plausibly during the rollout).
#[allow(clippy::too_many_arguments)]
pub fn predict(
    root: &Game,
    scratch: &mut Game,
    grid: &mut Grid,
    me: usize,
    my_plan: &[u8],
    depth: usize,
    m: &OppModel,
    targets: &[PuTarget],
    out: &mut Vec<[Option<u8>; 4]>,
    traj: Option<&mut Vec<[(i32, i32); 4]>>,
    stop: Option<std::time::Instant>,
) {
    out.clear();
    let mut traj = traj;
    if let Some(t) = traj.as_deref_mut() {
        t.clear();
    }
    scratch.clone_from(root);
    let n = scratch.animals.len();
    let claim = claims(root, grid, targets, me);
    for k in 0..depth {
        // Past `stop` (a rollout can be slow while zookeeper paths are not cached yet) the
        // others just keep going: no command, so the engine repeats their last one.
        if stop.is_some_and(|s| std::time::Instant::now() >= s) {
            out.resize(depth, [None; 4]);
            if let Some(t) = traj.as_deref_mut() {
                let last = t.last().copied().unwrap_or_else(|| {
                    let mut p = [(0, 0); 4];
                    for (j, a) in scratch.animals.iter().enumerate().take(4) {
                        p[j] = (a.x, a.y);
                    }
                    p
                });
                t.resize(depth, last);
            }
            return;
        }
        let mut acts = [None; 4];
        for (j, slot) in acts.iter_mut().enumerate().take(n) {
            if j != me {
                let racing = claim[j]
                    .map(|ti| &targets[ti])
                    .filter(|t| scratch.cells[t.cell as usize] == t.kind)
                    .and_then(|t| toward(scratch, grid, j, t, m));
                *slot = Some(match racing {
                    Some(d) => d,
                    None => choose(scratch, grid, j, m),
                });
            }
        }
        let mine = match my_plan.get(k) {
            Some(&a) => a,
            None => choose(scratch, grid, me, m),
        };
        out.push(acts);
        if scratch.game_over {
            continue;
        }
        acts[me] = None;
        step(scratch, me, mine, &acts);
        if let Some(t) = traj.as_deref_mut() {
            let mut p = [(0, 0); 4];
            for (j, a) in scratch.animals.iter().enumerate().take(4) {
                p[j] = (a.x, a.y);
            }
            t.push(p);
        }
    }
}
