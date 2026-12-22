//! `zs-beam-bench [seed] [ticks]`: micro-benchmarks of the pieces of a beam decision on a
//! mid-game state (all four animals driven by the opponent policy up to `ticks`).

use std::time::Instant;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_beam::bot::{build_ctx, Params};
use zsbot_beam::grid::Grid;
use zsbot_beam::opp::{self, OppModel};
use zsbot_beam::search::{leaf_value, Beam, SearchCfg};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed: i32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(7);
    let ticks: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(600);
    let mut g = Game::new(&Settings::competition(), seed);
    let mut grid = Grid::new(&g.shared);
    let m = OppModel::default();
    while g.tick < ticks && !g.game_over {
        let mut acts = [None; 4];
        for j in 0..4 {
            acts[j] = Some(opp::choose(&g, &mut grid, j, &m));
        }
        for j in 0..4 {
            g.enqueue(j, acts[j].unwrap());
        }
        g.tick();
    }
    println!("state at tick {} zookeepers {} respawn list {} pellets {}", g.tick, g.zookeepers.len(), g.respawn.len(), g.pellet_count);
    let n = 200_000;
    let mut h = g.clone();
    let t = Instant::now();
    for _ in 0..n {
        h.clone_from(&g);
        std::hint::black_box(&h);
    }
    println!("clone_from: {:.0} ns", t.elapsed().as_nanos() as f64 / n as f64);
    // warm the zookeeper cache along the policy's trajectory
    let t = Instant::now();
    let mut k = 0;
    for i in 0..n {
        if i % 50 == 0 {
            h.clone_from(&g);
        }
        for j in 0..4 {
            let a = 1 + ((i + j * 7 + k) % 4) as u8;
            h.enqueue(j, a);
        }
        k += 1;
        h.tick();
    }
    println!("random-walk tick (incl. cold zk cache): {:.0} ns", t.elapsed().as_nanos() as f64 / n as f64);
    let t = Instant::now();
    for i in 0..n {
        if i % 50 == 0 {
            h.clone_from(&g);
        }
        for j in 0..4 {
            let a = 1 + ((i + j * 7) % 4) as u8;
            h.enqueue(j, a);
        }
        h.tick();
    }
    println!("random-walk tick (warmer): {:.0} ns", t.elapsed().as_nanos() as f64 / n as f64);
    let p = Params::default();
    let ctx = build_ctx(&p, &g, 0, &mut grid, 40);
    let t = Instant::now();
    let mut s = 0.0;
    for _ in 0..n {
        s += leaf_value(&g, &ctx, &mut grid, 20, 0);
    }
    println!("leaf_value: {:.0} ns ({s:.0})", t.elapsed().as_nanos() as f64 / n as f64);
    let mut ops = Vec::new();
    let mut scratch = g.clone();
    let t = Instant::now();
    for _ in 0..100 {
        opp::predict(&g, &mut scratch, &mut grid, 0, &[], 40, &m, &ctx.targets, &mut ops, None, None);
    }
    println!("opponent rollout (40 ticks): {:.0} us", t.elapsed().as_micros() as f64 / 100.0);
    {
        use zsbot_beam::search::{advance, Meta};
        let n2 = 100_000;
        let mut child = g.clone();
        let mut m = Meta::root(&g, 0);
        // inner loop pieces, from the same parent
        let t = Instant::now();
        for i in 0..n2 {
            child.clone_from(&g);
            opp::step(&mut child, 0, 1 + (i % 4) as u8, &ops[0]);
        }
        println!("clone+step from root: {:.0} ns", t.elapsed().as_nanos() as f64 / n2 as f64);
        let t = Instant::now();
        for i in 0..n2 {
            child.clone_from(&g);
            opp::step(&mut child, 0, 1 + (i % 4) as u8, &ops[0]);
            advance(&mut m, &child, &ctx, 1, false);
            m.f += leaf_value(&child, &ctx, &mut grid, 1, 0);
        }
        println!("clone+step+advance+leaf from root: {:.0} ns", t.elapsed().as_nanos() as f64 / n2 as f64);
        // deeper parent: 20 ticks along the rollout
        let mut deep = g.clone();
        for k in 0..20 { opp::step(&mut deep, 0, 1 + (k % 4) as u8, &ops[k]); }
        let t = Instant::now();
        for i in 0..n2 {
            child.clone_from(&deep);
            opp::step(&mut child, 0, 1 + (i % 4) as u8, &ops[20]);
        }
        println!("clone+step from depth 20: {:.0} ns", t.elapsed().as_nanos() as f64 / n2 as f64);
        let t = Instant::now();
        for _ in 0..n2 {
            child.clone_from(&deep);
            child.tick();
        }
        println!("clone+tick (no commands) from depth 20: {:.0} ns", t.elapsed().as_nanos() as f64 / n2 as f64);
        let t = Instant::now();
        for _ in 0..n2 {
            child.clone_from(&deep);
        }
        println!("clone only from depth 20: {:.0} ns", t.elapsed().as_nanos() as f64 / n2 as f64);
    }
    {
        // Uncached zookeeper A* (what a first-step memo miss costs).
        let cells: Vec<(i32, i32)> = (0..grid.n).filter(|&c| grid.trav[c]).map(|c| grid.xy(c)).collect();
        let mut state = 12345u64;
        let mut next = || { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (state >> 33) as usize };
        let n = 2000;
        let pairs: Vec<((i32, i32), (i32, i32))> = (0..n).map(|_| (cells[next() % cells.len()], cells[next() % cells.len()])).collect();
        let t = Instant::now();
        let mut k = 0u32;
        for &(a, b) in &pairs {
            if g.shared.zookeeper_step_uncached(a, b).is_some() { k += 1; }
        }
        println!("uncached zookeeper A*: {:.1} us per call ({} random pairs, {} with a path)", t.elapsed().as_secs_f64() * 1e6 / n as f64, n, k);
    }
    {
        use zsbot_beam::grid::AllPairs;
        let t = Instant::now();
        let mut ap = AllPairs::new(&grid);
        while !ap.ready() { ap.advance(&grid, 100); }
        println!("all-pairs ({} cells): {:.1} ms", ap.len(), t.elapsed().as_secs_f64() * 1000.0);
        let opp: Vec<(i32, i32)> = g.animals.iter().skip(1).map(|a| (a.x, a.y)).collect();
        let mut v = Vec::new();
        let t = Instant::now();
        zsbot_beam::territory::race_map(&ap, &grid, &g, &opp, &mut v);
        println!("race_map: {:.2} ms; me at ({},{}) v={:.2}; opponents {:?}", t.elapsed().as_secs_f64() * 1000.0, g.animals[0].x, g.animals[0].y, v[grid.idx(g.animals[0].x, g.animals[0].y)], opp);
        for y in (0..g.height()).step_by(2) {
            let line: String = (0..g.width()).map(|x| {
                if g.animals.iter().any(|a| a.x == x && a.y == y) { return 'A'; }
                let c = g.cell(x, y);
                if (5..=8).contains(&c) { return 'P'; }
                if !grid.trav[grid.idx(x, y)] { return ' '; }
                let q = v[grid.idx(x, y)];
                std::char::from_digit(((q * 9.99) as u32).min(9), 10).unwrap()
            }).collect();
            println!("{line}");
        }
    }
    let mut beam = Beam::new();
    for &w in &[50usize, 150, 400] {
        let cfg = SearchCfg { width: w, depth: 40, deadline: None, ns_per_sim: 1000.0, top: 6, fill: false };
        let t = Instant::now();
        let reps = 5;
        let mut sims = 0;
        for _ in 0..reps {
            let out = beam.search(&g, &ctx, &mut grid, &ops, &cfg, &[]);
            sims += out.sims;
        }
        let el = t.elapsed().as_nanos() as f64;
        println!("beam width {w}: {:.1} ms/search, {:.0} sims/search, {:.0} ns/sim", el / reps as f64 / 1e6, sims as f64 / reps as f64, el / sims as f64);
    }
    // Same searches again (zookeeper first-step cache now warm for these positions).
    for &w in &[50usize, 150, 400] {
        let cfg = SearchCfg { width: w, depth: 40, deadline: None, ns_per_sim: 1000.0, top: 6, fill: false };
        let t = Instant::now();
        let out = beam.search(&g, &ctx, &mut grid, &ops, &cfg, &[]);
        let el = t.elapsed().as_nanos() as f64;
        println!("warm beam width {w}: {:.1} ms/search, {} sims, {:.0} ns/sim; expand {:.1} ms select {:.1} ms resim {:.1} ms", el / 1e6, out.sims, el / out.sims as f64, out.t_expand/1e6, out.t_select/1e6, out.t_resim/1e6);
    }
    let mut nz = g.clone();
    nz.zookeepers.clear();
    nz.ticks_until_zookeeper = 100000;
    for &w in &[50usize, 150, 400] {
        let cfg = SearchCfg { width: w, depth: 40, deadline: None, ns_per_sim: 1000.0, top: 6, fill: false };
        let t = Instant::now();
        let out = beam.search(&nz, &ctx, &mut grid, &ops, &cfg, &[]);
        let el = t.elapsed().as_nanos() as f64;
        println!("no-zookeeper beam width {w}: {:.1} ms/search, {} sims, {:.0} ns/sim", el / 1e6, out.sims, el / out.sims as f64);
    }
}
