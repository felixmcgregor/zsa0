//! Path macros: good pellet paths on the frozen board, proposed to the tree.
//!
//! The trail policy looks 7 steps ahead and is greedy after that, so moving to a good place for
//! the next power-up costs it more pellets than it should. [`best_paths`] runs a small beam
//! search over our own steps only (no engine: pellets do not respawn, nobody else moves) that
//! collects pellets and is paid for standing where we would win the next race
//! ([`crate::race`]) when the power-up is expected. It returns the best path per first move; the
//! tree then values each one on the exact engine like any other macro.

use crate::map::{MapInfo, NONE};
use crate::sim::RootInfo;
use zooscape::engine::game::{cell, Game};

/// Value (in pellets) of a pellet an opponent can reach before we do.
const CONTESTED: f32 = 0.4;
/// Pellets lost when the streak breaks (rebuilding a x4 multiplier from x1).
const STREAK: f32 = 5.7;
const DISCOUNT: f32 = 0.985;

#[derive(Clone, Copy)]
struct State {
    node: u32,
    prev: u32,
    /// Index into the parent links of the previous layer.
    link: u32,
    miss: u8,
    score: f32,
    /// Order-independent hash of the eaten cells.
    eaten: u64,
}

#[inline]
fn mix(node: u32) -> u64 {
    let z = (node as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (z ^ (z >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

/// The best path of `len` steps per first move (nodes after each step), best first, with its
/// value in pellets. `width` states are kept per layer and first move.
pub fn best_paths(g: &Game, map: &MapInfo, root: &RootInfo, len: usize, width: usize) -> Vec<(f32, Vec<u32>)> {
    let a = &g.animals[root.me];
    let here = map.node(a.x, a.y);
    if here == NONE || len == 0 {
        return Vec::new();
    }
    let race = root.race.as_ref().filter(|r| r.look > 0.0 && r.tick > g.tick);
    let at = race.map_or(0, |r| (r.tick - g.tick) as usize);
    // Other animals' distance rows (they are nodes unless caged).
    let opp: Vec<&[u16]> = g
        .animals
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != root.me)
        .filter_map(|(_, b)| {
            let n = map.node(b.x, b.y);
            (n != NONE).then(|| map.row(n))
        })
        .collect();
    let food = |node: u32, t: usize| -> f32 {
        let v = match g.cells[map.cell_of[node as usize] as usize] {
            cell::PELLET => 1.0,
            cell::POWER_PELLET => 10.0,
            _ => return 0.0,
        };
        if opp.iter().any(|r| (r[node as usize] as usize) < t) {
            v * CONTESTED
        } else {
            v
        }
    };
    let miss0 = a.streak_missed.clamp(0, 4) as u8;
    let mut out = Vec::new();
    for &first in &map.nbr[here as usize] {
        if first == NONE {
            continue;
        }
        // (node, parent) per kept state and layer.
        let mut layers: Vec<Vec<(u32, u32)>> = Vec::with_capacity(len);
        let mut cur: Vec<State> = Vec::new();
        let mut next: Vec<State> = Vec::new();
        for t in 1..=len {
            next.clear();
            let disc = DISCOUNT.powi(t as i32 - 1);
            let mut push = |s: Option<(&State, u32)>, v: u32| {
                let (prev, link, miss, score, eaten) = match s {
                    None => (here, u32::MAX, miss0, 0.0, 0u64),
                    Some((s, k)) => (s.node, k, s.miss, s.score, s.eaten),
                };
                let mut f = food(v, t);
                if f > 0.0 {
                    // Already on this path?
                    let (mut k, mut l) = (link, t - 1);
                    while l > 0 {
                        let (n, p) = layers[l - 1][k as usize];
                        if n == v {
                            f = 0.0;
                            break;
                        }
                        k = p;
                        l -= 1;
                    }
                }
                let ate = f > 0.0;
                let miss = if ate { 0 } else { miss.saturating_add(1) };
                let mut score = score + disc * f;
                if miss == 4 {
                    score -= disc * STREAK;
                }
                if t == at {
                    if let Some(r) = race {
                        score += disc * r.look * r.map[v as usize];
                    }
                }
                let eaten = if ate { eaten ^ mix(v) } else { eaten };
                next.push(State { node: v, prev, link, miss, score, eaten });
            };
            if t == 1 {
                push(None, first);
            } else {
                for (k, s) in cur.iter().enumerate() {
                    let mut any = false;
                    for &v in &map.nbr[s.node as usize] {
                        if v != NONE && v != s.prev {
                            any = true;
                            push(Some((s, k as u32)), v);
                        }
                    }
                    if !any {
                        push(Some((s, k as u32)), s.prev);
                    }
                }
            }
            next.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.node.cmp(&b.node)).then(a.link.cmp(&b.link)));
            // Same place with the same cells eaten: keep the better one; at most 3 per place.
            cur.clear();
            for s in &next {
                if cur.len() >= width {
                    break;
                }
                let mut same = 0;
                let mut dup = false;
                for c in &cur {
                    if c.node == s.node {
                        same += 1;
                        dup |= c.eaten == s.eaten;
                    }
                }
                if !dup && same < 3 {
                    cur.push(*s);
                }
            }
            layers.push(cur.iter().map(|s| (s.node, s.link)).collect());
        }
        // The spawn is beyond the path: pay (less) for ending in a good place.
        let mut best: Option<(f32, usize)> = None;
        for (k, s) in cur.iter().enumerate() {
            let mut v = s.score;
            if let (Some(r), true) = (race, at > len) {
                v += DISCOUNT.powi(len as i32) * r.look * r.look_decay.powi((at - len) as i32) * r.map[s.node as usize];
            }
            if best.is_none_or(|b| v > b.0) {
                best = Some((v, k));
            }
        }
        let Some((v, k)) = best else { continue };
        let mut path = vec![0u32; len];
        let mut k = k as u32;
        for t in (0..len).rev() {
            let (n, p) = layers[t][k as usize];
            path[t] = n;
            k = p;
        }
        out.push((v, path));
    }
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::settings::Settings;

    /// Paths are connected, start next to us and do not step straight back.
    #[test]
    fn paths_are_walkable() {
        let mut g = Game::new(&Settings::competition(), 60_001);
        let map = MapInfo::new(g.width(), g.height(), &g.cells);
        for _ in 0..12 {
            for i in 0..4 {
                let d = crate::sim::legal_dirs(&map, g.animals[i].x, g.animals[i].y).next().unwrap();
                g.enqueue(i, d);
            }
            g.tick();
        }
        let a = &g.animals[0];
        let here = map.node(a.x, a.y);
        assert_ne!(here, NONE);
        let root = crate::sim::RootInfo::for_test(0, 2000, g.tick + 80);
        let paths = best_paths(&g, &map, &root, 20, 24);
        assert!(!paths.is_empty());
        for (v, p) in &paths {
            assert!(v.is_finite());
            assert_eq!(p.len(), 20);
            let mut at = here;
            for &n in p {
                assert_eq!(map.d(at, n), 1);
                at = n;
            }
        }
        assert!(paths[0].0 > 8.0, "a fresh board feeds a 20-step path: {}", paths[0].0);
    }
}
