//! The race for the next power-up: from which cells would we be the nearest animal when it
//! appears?
//!
//! Same model as the beam bot's territory term. The engine draws the spawn cell uniformly among
//! the cells of its spawn list that are empty or hold a pellet, are more than 10 (Euclidean)
//! from *every* animal and have no power-up in the 41x41 box around them
//! (`GameStateService.IsValidPowerUpSpawnPoint`). For every node `p` [`race_map`] gives the share
//! of those cells (for an animal standing on `p`) that `p` is strictly closest to by walking
//! distance, ties counting half, with the opponents where the model expects them at the spawn.

use crate::map::{MapInfo, NONE};
use crate::sim::{self, RaceTerm, RootInfo, Scratch, Zk};
use zooscape::engine::game::{cell, Game};
use zooscape::engine::settings::PowerUpType;

/// Opponents' positions at `tick` when everybody follows their model (we: the default policy).
pub fn opponents_at(root: &Game, map: &MapInfo, rinfo: &RootInfo, tick: i32) -> Vec<(i32, i32)> {
    let mut g = root.clone();
    let mut sc = Scratch::new(map.n);
    while g.tick < tick && !g.game_over {
        let zk = Zk::of(&g);
        let mine = sim::my_default(&g, map, rinfo, &mut sc, &zk);
        sim::sim_step(&mut g, map, rinfo, &mut sc, &zk, mine);
    }
    (0..g.animals.len()).filter(|&i| i != rinfo.me).map(|i| (g.animals[i].x, g.animals[i].y)).collect()
}

/// Per node: probability that an animal there wins the race for the next power-up against
/// `opp`. Needs every distance row (built on the way otherwise).
pub fn race_map(g: &Game, map: &MapInfo, opp: &[(i32, i32)]) -> Vec<f32> {
    let s = &g.settings().power_ups;
    let r = s.distance_from_other_power_ups;
    let pr2 = s.distance_from_players * s.distance_from_players;
    let mut pu: Vec<(i32, i32)> = Vec::new();
    for (c, &v) in g.cells.iter().enumerate() {
        if (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&v) {
            pu.push((c as i32 % map.w, c as i32 / map.w));
        }
    }
    let mut total = vec![0u32; map.n];
    let mut win2 = vec![0u32; map.n];
    for &c in &g.shared.spawn_cells {
        let node = map.node_of[c as usize];
        if node == NONE || !matches!(g.cells[c as usize], cell::EMPTY | cell::PELLET) {
            continue;
        }
        let (x, y) = map.xy(node);
        if pu.iter().any(|&(px, py)| (px - x).abs() <= r && (py - y).abs() <= r)
            || opp.iter().any(|&(ox, oy)| (ox - x).pow(2) + (oy - y).pow(2) <= pr2)
        {
            continue;
        }
        let m = opp.iter().map(|&(ox, oy)| map.d_from_xy(ox, oy, node)).min().unwrap_or(u16::MAX);
        let row = map.row(node);
        for (p, &d) in row.iter().enumerate() {
            let (px, py) = map.pos[p];
            let (dx, dy) = (px as i32 - x, py as i32 - y);
            let ok = (dx * dx + dy * dy > pr2) as u32;
            total[p] += ok;
            win2[p] += ok * ((d < m) as u32 + (d <= m) as u32);
        }
    }
    total.iter().zip(&win2).map(|(&t, &w)| if t == 0 { 0.0 } else { w as f32 / (2 * t) as f32 }).collect()
}

/// Expected value of the next power-up to the animal that wins the race, by the engine's
/// rarity weights: (slot free, slot blocked by a Scavenger).
pub fn next_value(root: &Game, rinfo: &RootInfo) -> (f64, f64) {
    let s = root.settings();
    let total: i32 = s.power_ups.types.iter().map(|(_, p)| p.rarity_weight.max(0)).sum();
    if total <= 0 {
        return (0.0, 0.0);
    }
    let score = root.animals[rinfo.me].score.max(0) as f64;
    let (mut free, mut blocked) = (0.0, 0.0);
    for (kind, p) in &s.power_ups.types {
        let w = p.rarity_weight.max(0) as f64 / total as f64;
        let v = match kind {
            PowerUpType::PowerPellet => s.points_per_pellet as f64 * p.value as f64 * s.score_streak.max,
            PowerUpType::Scavenger => rinfo.scav_held_value,
            PowerUpType::BigMooseJuice => rinfo.bmj_held_value,
            PowerUpType::ChameleonCloak => rinfo.cloak_held_value * score,
        };
        free += w * v;
        if *kind == PowerUpType::PowerPellet {
            blocked += w * v;
        }
    }
    (free, blocked)
}

/// The race term of one decision, or `None` when the power-up would come too late to use.
pub fn race_term(root: &Game, map: &MapInfo, rinfo: &RootInfo, tick: i32, weight: f64, look: f64, decay: f64) -> Option<RaceTerm> {
    let late = ((rinfo.max_ticks - tick - 10) as f64 / 40.0).clamp(0.0, 1.0);
    if late <= 0.0 {
        return None;
    }
    let opp = opponents_at(root, map, rinfo, tick);
    let (free, blocked) = next_value(root, rinfo);
    let s = root.settings();
    let pellet = (s.points_per_pellet as f64 * s.score_streak.max).max(1.0);
    Some(RaceTerm {
        map: race_map(root, map, &opp),
        tick,
        value: weight * late * free,
        value_blocked: weight * late * blocked,
        look: (look * late * free / pellet) as f32,
        look_decay: decay as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::settings::Settings;

    /// The vectorised map against the rule applied literally, cell by cell.
    #[test]
    fn race_map_matches_the_rule() {
        let g = Game::new(&Settings::competition(), 60_000);
        let map = MapInfo::new(g.width(), g.height(), &g.cells);
        let mid = map.xy((map.n / 2) as u32);
        let opp = vec![mid, (g.animals[1].x, g.animals[1].y)];
        let got = race_map(&g, &map, &opp);
        let mut nonzero = 0;
        for p in (0..map.n as u32).step_by(41) {
            let (px, py) = map.xy(p);
            let (mut win, mut total) = (0.0f64, 0.0f64);
            for &c in &g.shared.spawn_cells {
                let q = map.node_of[c as usize];
                let (x, y) = (c as i32 % map.w, c as i32 / map.w);
                let far = |ax: i32, ay: i32| (((ax - x).pow(2) + (ay - y).pow(2)) as f64).sqrt() > 10.0;
                if q == NONE || !far(px, py) || !opp.iter().all(|&(a, b)| far(a, b)) {
                    continue;
                }
                total += 1.0;
                let m = opp.iter().map(|&(a, b)| map.d_from_xy(a, b, q)).min().unwrap();
                let d = map.d(p, q);
                win += if d < m { 1.0 } else if d == m { 0.5 } else { 0.0 };
            }
            let want = if total > 0.0 { win / total } else { 0.0 };
            assert!((got[p as usize] as f64 - want).abs() < 1e-5, "node {p}: {} vs {want}", got[p as usize]);
            nonzero += (want > 0.0) as u32;
        }
        assert!(nonzero > 5);
    }
}
