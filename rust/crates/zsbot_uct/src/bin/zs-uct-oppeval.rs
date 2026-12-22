//! `zs-uct-oppeval REPLAY... [--every N] [--race 0|1]`: how well the opponent model
//! ([`zsbot_uct::opp::predict_path`]) predicts the animals of arena replays: for sampled ticks
//! `T` and every animal whose name does not contain "uct", the share of predictions whose
//! position after `k` ticks equals the real one, and the mean Manhattan (wrapped) error.

use zooscape::engine::game::cell;
use zooscape::engine::settings::Settings;
use zsbot_uct::grid::{Grid, FAR};
use zsbot_uct::opp::predict_path;
use zsbot_uct::replay::{game_from_state, read_replay};

const KS: [usize; 5] = [1, 3, 5, 10, 20];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut paths = Vec::new();
    let mut every = 5usize;
    let mut race = true;
    let mut k = 1;
    while k < args.len() {
        match args[k].as_str() {
            "--every" => {
                every = args[k + 1].parse().unwrap();
                k += 1;
            }
            "--race" => {
                race = args[k + 1] == "1";
                k += 1;
            }
            p => paths.push(p.to_string()),
        }
        k += 1;
    }
    let mut hits = [0u64; KS.len()];
    let mut err = [0f64; KS.len()];
    let mut total = [0u64; KS.len()];
    for path in &paths {
        let lines = read_replay(path).expect("replay");
        let seed = lines[0]["seed"].as_i64().unwrap() as i32;
        let names: Vec<String> = lines[0]["players"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["name"].as_str().unwrap_or("").to_string())
            .collect();
        let mut settings = Settings::competition();
        if let Some(m) = lines[0]["settings"].get("MaxTicks").and_then(|v| v.as_i64()) {
            settings.max_ticks = m as i32;
        }
        let states: Vec<&serde_json::Value> = lines[1..].iter().map(|l| &l["state"]).collect();
        let mut grid: Option<Grid> = None;
        let mut t = 5;
        while t + 21 < states.len() {
            let g = game_from_state(&settings, seed, states[t]);
            let grid = grid.get_or_insert_with(|| Grid::new(&g.shared));
            let (w, h) = (g.width(), g.height());
            // Power-up fields for racing opponents.
            let mut pus: Vec<(u8, Vec<u16>)> = Vec::new();
            if race {
                for c in 0..grid.n {
                    let contents = g.cells[c];
                    if matches!(contents, cell::POWER_PELLET | cell::SCAVENGER | cell::BIG_MOOSE_JUICE) {
                        let mut d = Vec::new();
                        grid.bfs(&[c], &mut d);
                        pus.push((contents, d));
                    }
                }
            }
            for (j, a) in g.animals.iter().enumerate() {
                if names[j].contains("uct") {
                    continue;
                }
                let pos = grid.idx(a.x, a.y);
                let dist_at = |f: &[u16], p: usize| -> u16 {
                    if f[p] != FAR {
                        return f[p];
                    }
                    (0..4)
                        .map(|k| grid.nbr[p][k] as usize)
                        .filter(|&d| d != p)
                        .map(|d| f[d].saturating_add(1))
                        .min()
                        .unwrap_or(FAR)
                };
                let mut follow: Option<usize> = None;
                let mut best = FAR;
                for (r, (_, f)) in pus.iter().enumerate() {
                    let dj = dist_at(f, pos);
                    if dj < best {
                        best = dj;
                        follow = Some(r);
                    }
                }
                if let Some(r) = follow {
                    let others = g
                        .animals
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != j)
                        .map(|(_, b)| dist_at(&pus[r].1, grid.idx(b.x, b.y)))
                        .min()
                        .unwrap_or(FAR);
                    if best as u32 > others as u32 + 1 {
                        follow = None;
                    }
                }
                let field = follow.map(|r| pus[r].1.clone());
                let p = predict_path(grid, &g.cells, pos, a.dir, a.held.is_some(), 21, field.as_deref());
                for (ki, &kk) in KS.iter().enumerate() {
                    let real = &states[t + kk]["animals"][j];
                    let (rx, ry) = (real["x"].as_i64().unwrap() as i32, real["y"].as_i64().unwrap() as i32);
                    let (px, py) = grid.xy(p.pos[kk] as usize);
                    let dx = (rx - px).abs().min(w - (rx - px).abs());
                    let dy = (ry - py).abs().min(h - (ry - py).abs());
                    total[ki] += 1;
                    if dx == 0 && dy == 0 {
                        hits[ki] += 1;
                    }
                    err[ki] += (dx + dy) as f64;
                }
            }
            t += every;
        }
    }
    for (ki, &kk) in KS.iter().enumerate() {
        println!(
            "k={kk:2}: exact {:.3}  mean error {:.2}  (n={})",
            hits[ki] as f64 / total[ki].max(1) as f64,
            err[ki] / total[ki].max(1) as f64,
            total[ki]
        );
    }
}
