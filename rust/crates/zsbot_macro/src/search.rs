//! MCTS over macro-actions on the exact simulator.
//!
//! A macro is a goal plus a way to reach it, executed tick by tick through the engine
//! ([`run_macro`]): eat along a trail starting with a given move, fetch a power-up, walk to a
//! dense region, activate the held power-up (now, or at a chosen cell: the densest Scavenger
//! box, right before a power pellet with Big Moose Juice), or run from zookeepers. A tree node
//! is the state after a sequence of macros; every new node is valued by running the default
//! policy ([`sim::rollout`]) to a fixed absolute horizon and scoring the end state
//! ([`sim::leaf_value`]). Transitions are deterministic (opponents follow a model, zookeepers
//! and scoring are the engine's), so nodes keep their state, values are backed up as maxima,
//! and UCB on max-normalised values picks where to deepen.

use crate::map::{MapInfo, FAR, NONE};
use crate::sim::{self, RootInfo, Scratch, Zk, USE};
use std::time::Instant;
use zooscape::engine::game::{cell, Game};
use zooscape::engine::settings::PowerUpType;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Macro {
    Root,
    /// Eat along the greedy trail for `len` ticks, the first move being `first`.
    Trail { first: u8, len: u8 },
    /// Fetch the power-up on `node` (cell contents `kind`); ends when it is gone or reached.
    Fetch { node: u32, kind: u8, max: u16 },
    /// Walk to a dense region.
    Go { node: u32, max: u16 },
    /// Follow path `id` of the search ([`crate::paths`]); `first` is its first node.
    Path { id: u32, first: u32 },
    /// Drift, eating, to a cell from which we would win the race for the next power-up; ends
    /// at the expected spawn tick `until`.
    Position { node: u32, until: i32 },
    /// Activate the held power-up now (the animal keeps moving in its direction).
    UseNow,
    /// Walk to `node` and activate the held power-up when arriving.
    UseAt { node: u32, max: u16 },
    /// Run away from the zookeepers.
    Flee { len: u8 },
}

impl Macro {
    pub fn describe(&self, map: &MapInfo) -> String {
        let at = |n: u32| {
            let (x, y) = map.xy(n);
            format!("({x},{y})")
        };
        match *self {
            Macro::Root => "root".into(),
            Macro::Trail { first, len } => format!("trail{}x{len}", dir_char(first)),
            Macro::Fetch { node, kind, .. } => format!("fetch-{}{}", kind_name(kind), at(node)),
            Macro::Go { node, .. } => format!("go{}", at(node)),
            Macro::Path { first, .. } => format!("path{}", at(first)),
            Macro::Position { node, .. } => format!("pos{}", at(node)),
            Macro::UseNow => "use".into(),
            Macro::UseAt { node, .. } => format!("use-at{}", at(node)),
            Macro::Flee { len } => format!("flee{len}"),
        }
    }

    /// Same plan (for hysteresis between ticks).
    pub fn same_plan(&self, other: &Macro) -> bool {
        match (self, other) {
            (Macro::Trail { first: a, .. }, Macro::Trail { first: b, .. }) => a == b,
            (Macro::Fetch { node: a, .. }, Macro::Fetch { node: b, .. }) => a == b,
            (Macro::Go { node: a, .. }, Macro::Go { node: b, .. }) => a == b,
            (Macro::Path { first: a, .. }, Macro::Path { first: b, .. }) => a == b,
            (Macro::Position { node: a, .. }, Macro::Position { node: b, .. }) => a == b,
            (Macro::UseAt { node: a, .. }, Macro::UseAt { node: b, .. }) => a == b,
            (Macro::Flee { .. }, Macro::Flee { .. }) => true,
            _ => false,
        }
    }
}

pub fn dir_char(d: u8) -> char {
    match d {
        1 => 'U',
        2 => 'D',
        3 => 'L',
        4 => 'R',
        5 => '*',
        _ => '.',
    }
}

pub fn kind_name(kind: u8) -> &'static str {
    match kind {
        cell::POWER_PELLET => "pp",
        cell::CHAMELEON_CLOAK => "cloak",
        cell::SCAVENGER => "scav",
        cell::BIG_MOOSE_JUICE => "bmj",
        _ => "?",
    }
}

/// Search parameters.
#[derive(Clone, Debug)]
pub struct SearchParams {
    pub horizon: i32,
    pub max_depth: u8,
    pub c: f64,
    pub trail_len: u8,
    pub regions: usize,
    pub scav_spots: usize,
    /// Value bonus for repeating last tick's root plan.
    pub keep_bonus: f64,
    /// Position macros per node (0 = none).
    pub positions: usize,
    /// Path macros: steps (0 = none), beam width per first move, tree depths that get them.
    pub path_len: usize,
    pub path_width: usize,
    pub path_depth: u8,
}

/// The macro's action for this tick, or `None` when it is finished (`t` = ticks it has run).
fn macro_action(game: &Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch, m: &Macro, t: u32, zk: &Zk) -> Option<u8> {
    let me = root.me;
    let a = &game.animals[me];
    match *m {
        Macro::Root => None,
        Macro::Trail { first, len } => {
            if t >= len as u32 {
                None
            } else if t == 0 && map.step_from(a.x, a.y, first) != NONE {
                Some(first)
            } else {
                Some(sim::my_default(game, map, root, sc, zk))
            }
        }
        Macro::Fetch { node, kind, max } => {
            let here = map.node(a.x, a.y);
            if t >= max as u32 || here == node || game.cells[map.cell_of[node as usize] as usize] != kind {
                None
            } else {
                Some(sim::fetch_action(game, map, me, node, zk, root.slot.free_dist))
            }
        }
        Macro::Go { node, max } => {
            if t >= max as u32 || map.node(a.x, a.y) == node {
                None
            } else if root.go_beta > 0.0 {
                Some(sim::drift_toward(game, map, me, node, zk, root.look.max(3), root.go_beta))
            } else {
                Some(sim::step_toward(game, map, me, node, zk))
            }
        }
        Macro::Path { id, .. } => {
            let next = *sc.paths[id as usize].get(t as usize)?;
            let (nx, ny) = map.xy(next);
            // Off the path (blocked, captured) or a zookeeper in the way: over.
            if zk.danger(nx, ny) {
                return None;
            }
            crate::map::DIRS.into_iter().find(|&d| map.step_from(a.x, a.y, d) == next)
        }
        Macro::Position { node, until } => {
            if game.tick >= until || map.node(a.x, a.y) == node {
                None
            } else {
                Some(sim::drift_toward(game, map, me, node, zk, root.look.max(3), root.pos_beta))
            }
        }
        Macro::UseNow => {
            if t == 0 && a.held.is_some() {
                Some(USE)
            } else {
                None
            }
        }
        Macro::UseAt { node, max } => {
            if t >= max as u32 || a.held.is_none() {
                return None;
            }
            let d = map.d_from_xy(a.x, a.y, node);
            if d == 0 {
                return Some(USE);
            }
            let step = sim::step_toward(game, map, me, node, zk);
            if d == 1 && step == a.dir {
                Some(USE)
            } else {
                Some(step)
            }
        }
        Macro::Flee { len } => {
            if t >= len as u32 {
                None
            } else {
                Some(sim::flee_dir(game, map, me, zk))
            }
        }
    }
}

/// Runs `m` on `game` until it finishes or the horizon. Returns the first action it chose.
pub fn run_macro(game: &mut Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch, m: &Macro) -> Option<u8> {
    let mut first = None;
    let mut t = 0u32;
    while game.tick < root.horizon_tick && !game.game_over {
        let zk = Zk::of(game);
        let Some(action) = macro_action(game, map, root, sc, m, t, &zk) else { break };
        if t == 0 {
            first = Some(action);
        }
        sim::sim_step(game, map, root, sc, &zk, action);
        t += 1;
    }
    first
}

struct Node {
    mac: Macro,
    depth: u8,
    state: Game,
    /// Value credited along the macros from the root to this node (spawn coverage).
    acc: f64,
    /// First action of the root-level macro this node descends from.
    first: Option<u8>,
    children: Vec<u32>,
    untried: Vec<Macro>,
    generated: bool,
    visits: u32,
    best: f64,
    /// No further expansion possible below this node.
    done: bool,
    /// The horizon or the end of the game is reached (done at any depth limit).
    terminal: bool,
}

/// Result of one decision.
#[derive(Clone, Debug)]
pub struct Decision {
    pub action: u8,
    pub mac: Macro,
    pub value: f64,
    /// Best value per root child: (macro, first action, value, visits).
    pub root: Vec<(Macro, Option<u8>, f64, u32)>,
    pub iterations: u32,
    pub nodes: usize,
    pub sim_ticks: u64,
    pub max_depth: u8,
    /// Best plan (macro sequence) found.
    pub plan: Vec<Macro>,
}

pub struct Search<'a> {
    map: &'a MapInfo,
    root: &'a RootInfo,
    params: &'a SearchParams,
    nodes: Vec<Node>,
    scratch: Game,
    pub sc: Scratch,
    prev: Option<Macro>,
    /// What is left of last tick's path when last tick chose a path macro.
    prev_path: Vec<u32>,
    max_depth_seen: u8,
    /// Current depth limit (raised when the tree is exhausted and work remains).
    max_depth: u8,
}

impl<'a> Search<'a> {
    pub fn new(map: &'a MapInfo, root: &'a RootInfo, params: &'a SearchParams, state: Game, prev: Option<Macro>) -> Search<'a> {
        let scratch = state.clone();
        let root_node = Node {
            mac: Macro::Root,
            depth: 0,
            state,
            acc: 0.0,
            first: None,
            children: Vec::new(),
            untried: Vec::new(),
            generated: false,
            visits: 0,
            best: f64::NEG_INFINITY,
            done: false,
            terminal: false,
        };
        Search {
            map,
            root,
            params,
            nodes: vec![root_node],
            scratch,
            sc: Scratch::new(map.n),
            prev,
            prev_path: Vec::new(),
            max_depth_seen: 0,
            max_depth: params.max_depth,
        }
    }

    /// Offers the rest of last tick's path again (as "last tick's plan").
    pub fn set_prev_path(&mut self, rest: Vec<u32>) {
        self.prev = rest.first().map(|&first| Macro::Path { id: 0, first });
        self.prev_path = rest;
    }

    /// Candidate macros from a node's state.
    fn generate(&mut self, id: usize) -> Vec<Macro> {
        let map = self.map;
        let root = self.root;
        let p = self.params;
        let state = &self.nodes[id].state;
        let me = root.me;
        let a = &state.animals[me];
        let (x, y) = (a.x, a.y);
        let mut out = Vec::new();
        if state.tick >= root.horizon_tick || state.game_over {
            return out;
        }
        let zk = Zk::of(state);
        let in_cage = a.x == a.spawn_x && a.y == a.spawn_y;
        let remaining = (root.horizon_tick - state.tick).max(1) as u16;
        // Items on the board.
        for &(node, kind) in &root.items {
            if state.cells[map.cell_of[node as usize] as usize] != kind {
                continue;
            }
            let d = map.d_from_xy(x, y, node);
            if d == FAR || d as i32 > (root.horizon_tick - state.tick) {
                continue;
            }
            let ok = match kind {
                cell::SCAVENGER => true,
                cell::POWER_PELLET => d <= 30,
                cell::BIG_MOOSE_JUICE => d <= root.slot.bmj_fetch && !root.slot.reserved(state.tick),
                cell::CHAMELEON_CLOAK => d <= root.slot.cloak_fetch && !root.slot.reserved(state.tick),
                _ => false,
            };
            if ok {
                out.push(Macro::Fetch { node, kind, max: (d + 8).min(remaining) });
            }
        }
        // The held power-up.
        if let Some(held) = a.held {
            if !in_cage {
                out.push(Macro::UseNow);
            }
            match held {
                PowerUpType::Scavenger => {
                    for node in self.scav_spots(x, y) {
                        let d = map.d_from_xy(x, y, node);
                        out.push(Macro::UseAt { node, max: (d + 4).min(remaining) });
                    }
                }
                PowerUpType::BigMooseJuice => {
                    for &(node, kind) in &root.items {
                        if kind == cell::POWER_PELLET && state.cells[map.cell_of[node as usize] as usize] == kind {
                            let d = map.d_from_xy(x, y, node);
                            if d <= 25 {
                                out.push(Macro::UseAt { node, max: (d + 4).min(remaining) });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if p.path_len > 0 && self.nodes[id].depth < p.path_depth {
            let len = p.path_len.min(remaining as usize);
            if self.nodes[id].depth == 0 && self.prev_path.len() >= 3 {
                let first = self.prev_path[0];
                if sim::legal_dirs(map, x, y).any(|d| map.step_from(x, y, d) == first) {
                    out.push(Macro::Path { id: self.sc.paths.len() as u32, first });
                    self.sc.paths.push(self.prev_path.clone());
                }
            }
            let found = crate::paths::best_paths(&self.nodes[id].state, map, root, len, p.path_width);
            for (_, path) in found {
                out.push(Macro::Path { id: self.sc.paths.len() as u32, first: path[0] });
                self.sc.paths.push(path);
            }
        }
        // Trails, one per first move.
        for d in sim::legal_dirs(map, x, y) {
            out.push(Macro::Trail { first: d, len: p.trail_len });
        }
        // Dense regions.
        for node in self.regions(x, y) {
            let d = map.d_from_xy(x, y, node);
            out.push(Macro::Go { node, max: (d + 4).min(remaining) });
        }
        for m in self.positions(x, y, state.tick) {
            out.push(m);
        }
        if zk.min_manhattan(x, y) <= 6 {
            out.push(Macro::Flee { len: 8 });
        }
        // Expansion order: last tick's plan first, then items, then the rest.
        if let (0, Some(prev)) = (self.nodes[id].depth, self.prev) {
            if let Some(k) = out.iter().position(|m| m.same_plan(&prev)) {
                let m = out.remove(k);
                out.insert(0, m);
            }
        }
        out.reverse(); // popped from the back
        out
    }

    /// The best Scavenger boxes within reach of `(x, y)`, at least 5 apart.
    fn scav_spots(&self, x: i32, y: i32) -> Vec<u32> {
        let map = self.map;
        let mut picks: Vec<(u16, u32)> = Vec::new();
        let dists = map.dists_from_xy(x, y);
        for node in 0..map.n as u32 {
            let d = dists[node as usize];
            if d == FAR || d > 18 {
                continue;
            }
            let v = self.root.boxv[map.cell_of[node as usize] as usize];
            // Prefer near spots among equal boxes: one box pellet is worth about 2 steps.
            let score = (v as i32 * 2 - d as i32).max(0) as u16;
            picks.push((score, node));
        }
        picks.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut out: Vec<u32> = Vec::new();
        for &(_, node) in &picks {
            if out.len() >= self.params.scav_spots {
                break;
            }
            let (nx, ny) = map.xy(node);
            if out.iter().all(|&o| {
                let (ox, oy) = map.xy(o);
                (ox - nx).abs() + (oy - ny).abs() >= 5
            }) {
                out.push(node);
            }
        }
        out
    }

    /// Dense pellet regions 6 to 35 steps away, at least 8 apart.
    fn regions(&self, x: i32, y: i32) -> Vec<u32> {
        let map = self.map;
        if self.params.regions == 0 {
            return Vec::new();
        }
        let dists = map.dists_from_xy(x, y);
        let mut picks: Vec<(i32, u32)> = Vec::new();
        for node in 0..map.n as u32 {
            let d = dists[node as usize];
            if d == FAR || !(6..=35).contains(&d) {
                continue;
            }
            let v = self.root.dens[map.cell_of[node as usize] as usize] as i32;
            picks.push((v * 4 - d as i32 * 2, node));
        }
        picks.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut out: Vec<u32> = Vec::new();
        for &(_, node) in &picks {
            if out.len() >= self.params.regions {
                break;
            }
            let (nx, ny) = map.xy(node);
            if out.iter().all(|&o| {
                let (ox, oy) = map.xy(o);
                (ox - nx).abs() + (oy - ny).abs() >= 8
            }) {
                out.push(node);
            }
        }
        out
    }

    /// Cells worth drifting to before the next spawn: the best race probability net of the
    /// walk, reachable in time, at least 6 apart.
    fn positions(&self, x: i32, y: i32, tick: i32) -> Vec<Macro> {
        let map = self.map;
        let Some(rt) = self.root.race.as_ref() else { return Vec::new() };
        let left = rt.tick - tick;
        if self.params.positions == 0 || left < 3 {
            return Vec::new();
        }
        let dists = map.dists_from_xy(x, y);
        let mut picks: Vec<(f32, u32)> = Vec::new();
        for node in 0..map.n as u32 {
            let d = dists[node as usize];
            if d == FAR || d < 3 || d as i32 > left {
                continue;
            }
            // Half a pellet lost per step walked.
            picks.push((rt.map[node as usize] * rt.value as f32 - d as f32 * 128.0, node));
        }
        picks.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut out: Vec<u32> = Vec::new();
        for &(_, node) in &picks {
            if out.len() >= self.params.positions {
                break;
            }
            let (nx, ny) = map.xy(node);
            if out.iter().all(|&o| {
                let (ox, oy) = map.xy(o);
                (ox - nx).abs() + (oy - ny).abs() >= 6
            }) {
                out.push(node);
            }
        }
        out.into_iter().map(|node| Macro::Position { node, until: rt.tick }).collect()
    }

    /// Expands `mac` below `id`, values the new node with a rollout; returns (child, value).
    /// `None` when the rollout ran out of time (nothing is added).
    fn expand(&mut self, id: usize, mac: Macro) -> Option<(usize, f64)> {
        let map = self.map;
        let root = self.root;
        let mut state = self.nodes[id].state.clone();
        self.sc.acc = 0.0;
        let first = sim_first(run_macro(&mut state, map, root, &mut self.sc, &mac));
        let acc = self.nodes[id].acc + self.sc.acc;
        self.scratch.clone_from(&state);
        self.sc.acc = 0.0;
        sim::rollout(&mut self.scratch, map, root, &mut self.sc);
        if self.sc.aborted {
            return None;
        }
        let mut value = sim::leaf_value(&self.scratch, map, root) + acc + self.sc.acc;
        let depth = self.nodes[id].depth + 1;
        if depth == 1 {
            if let Some(prev) = self.prev {
                if mac.same_plan(&prev) {
                    value += self.params.keep_bonus;
                }
            }
        }
        let terminal = state.tick >= root.horizon_tick || state.game_over;
        let done = terminal || depth >= self.max_depth;
        let child = Node {
            mac,
            depth,
            state,
            acc,
            first: if depth == 1 { first } else { self.nodes[id].first },
            children: Vec::new(),
            untried: Vec::new(),
            generated: false,
            visits: 0,
            best: f64::NEG_INFINITY,
            done,
            terminal,
        };
        self.max_depth_seen = self.max_depth_seen.max(depth);
        let cid = self.nodes.len();
        self.nodes.push(child);
        self.nodes[id].children.push(cid as u32);
        Some((cid, value))
    }

    /// One iteration: select, expand one macro, roll out, back up. `false` if nothing is left.
    pub fn iterate(&mut self) -> bool {
        for _ in 0..64 {
            match self.descend() {
                Some(progress) => return progress,
                None => continue, // a subtree turned out exhausted: select again
            }
        }
        false
    }

    /// `Some(true)`: expanded a node; `Some(false)`: the whole tree is exhausted; `None`: a
    /// subtree was found exhausted and marked done.
    fn descend(&mut self) -> Option<bool> {
        let mut path: Vec<usize> = vec![0];
        let mut id = 0usize;
        loop {
            if self.nodes[id].done {
                return Some(false);
            }
            if !self.nodes[id].generated {
                let cands = self.generate(id);
                let node = &mut self.nodes[id];
                node.untried = cands;
                node.generated = true;
            }
            if let Some(mac) = self.nodes[id].untried.pop() {
                let Some((cid, value)) = self.expand(id, mac) else {
                    // Out of time: the caller stops.
                    self.nodes[id].untried.push(mac);
                    return Some(true);
                };
                path.push(cid);
                self.backup(&path, value);
                return Some(true);
            }
            // Fully expanded: descend.
            let parent_visits = self.nodes[id].visits.max(1) as f64;
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &c in &self.nodes[id].children {
                let n = &self.nodes[c as usize];
                if !n.done {
                    lo = lo.min(n.best);
                    hi = hi.max(n.best);
                }
            }
            let mut pick: Option<(f64, usize)> = None;
            let span = (hi - lo).max(1000.0);
            for &c in &self.nodes[id].children {
                let n = &self.nodes[c as usize];
                if n.done {
                    continue;
                }
                let q = (n.best - lo) / span;
                let u = q + self.params.c * (parent_visits.ln() / n.visits.max(1) as f64).sqrt();
                if pick.is_none_or(|p| u > p.0) {
                    pick = Some((u, c as usize));
                }
            }
            match pick {
                Some((_, c)) => {
                    id = c;
                    path.push(id);
                }
                None => {
                    // Every child is done: so is this node.
                    self.nodes[id].done = true;
                    return if id == 0 { Some(false) } else { None };
                }
            }
        }
    }

    fn backup(&mut self, path: &[usize], value: f64) {
        for &id in path {
            let n = &mut self.nodes[id];
            n.visits += 1;
            if value > n.best {
                n.best = value;
            }
        }
    }

    /// Runs iterations until `iters` (if > 0) or the deadline. When the tree is exhausted at
    /// the current depth limit and work remains, the limit is raised (up to `deepen_to`).
    pub fn run(&mut self, iters: u32, deadline: Option<Instant>, deepen_to: u8) -> u32 {
        let mut done = 0u32;
        loop {
            if iters > 0 && done >= iters {
                break;
            }
            if let Some(dl) = deadline {
                // Always finish the root's first expansions.
                if done >= 1 && Instant::now() >= dl {
                    break;
                }
            }
            let progress = self.iterate();
            if self.sc.aborted {
                break;
            }
            if !progress {
                if self.max_depth >= deepen_to {
                    break;
                }
                self.max_depth += 1;
                for n in self.nodes.iter_mut() {
                    n.done = n.terminal;
                }
                continue;
            }
            done += 1;
        }
        done
    }

    /// The depth limit the search ended with.
    pub fn depth_limit(&self) -> u8 {
        self.max_depth
    }

    /// The decision: the root child with the best backed-up value.
    pub fn decide(&self, iterations: u32) -> Option<Decision> {
        let root = &self.nodes[0];
        let mut rows = Vec::new();
        let mut best: Option<(f64, usize)> = None;
        for &c in &root.children {
            let n = &self.nodes[c as usize];
            rows.push((n.mac, n.first, n.best, n.visits));
            if n.first.is_some() && best.is_none_or(|b| n.best > b.0) {
                best = Some((n.best, c as usize));
            }
        }
        let (value, id) = best?;
        let n = &self.nodes[id];
        // Best plan: follow the best child repeatedly.
        let mut plan = vec![n.mac];
        let mut cur = id;
        loop {
            let mut next: Option<(f64, usize)> = None;
            for &c in &self.nodes[cur].children {
                let cn = &self.nodes[c as usize];
                if next.is_none_or(|b| cn.best > b.0) {
                    next = Some((cn.best, c as usize));
                }
            }
            match next {
                Some((v, c)) if v >= self.nodes[cur].best - 1e-9 => {
                    plan.push(self.nodes[c].mac);
                    cur = c;
                }
                _ => break,
            }
        }
        Some(Decision {
            action: n.first.unwrap_or(1),
            mac: n.mac,
            value,
            root: rows,
            iterations,
            nodes: self.nodes.len(),
            sim_ticks: self.sc.ticks,
            max_depth: self.max_depth_seen,
            plan,
        })
    }
}

#[inline]
fn sim_first(a: Option<u8>) -> Option<u8> {
    a
}
