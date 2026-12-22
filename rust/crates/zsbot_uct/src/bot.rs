//! [`UctBot`]: the [`Bot`] implementation (tracker -> determinized roots -> UCT -> command).

use crate::grid::{box_pellets_all, dir_of, is_food, Grid, FAR};
use crate::opp::predict_path;
use crate::params::Params;
use crate::search::{legal_mask, on_map_value, p_win, powerup_value, slot_target, MoveCtx, PowerUpInfo, Search, NA, USE};
use crate::territory::{race_map, AllPairs};
use zooscape::engine::settings::PowerUpType;
use std::time::{Duration, Instant};
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{action, cell, Game};
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::greedy::Greedy;
use zsbots::obs::Observation;
use zsbots::rng::Rng64;
use zstracker::Tracker;

/// Per-game statistics (printed by `finish` when `ZS_UCT_STATS` is set, and in notes).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub moves: u64,
    pub iterations: u64,
    pub sim_ticks: u64,
    pub think_ms_sum: f64,
    pub think_ms_max: f64,
    pub tracker_ms_sum: f64,
    pub tracker_ms_max: f64,
    pub fallbacks: u64,
    pub nothing_sent: u64,
    /// Ticks on which a command of ours was still queued (`drain`: nothing sent, no search).
    pub queue_waits: u64,
    /// Items used by the slot rule.
    pub slot_uses: u64,
    /// Every move's think time (ms), for percentiles.
    pub think_ms: Vec<f32>,
}

pub struct UctBot {
    p: Params,
    ctx: Option<BotContext>,
    tracker: Option<Tracker>,
    grid: Option<Grid>,
    search: Option<Search>,
    roots: Vec<Game>,
    ap: Option<AllPairs>,
    fallback: Greedy,
    last_reply: Option<u8>,
    last_sent: Option<u8>,
    last_captured: i32,
    note: Option<String>,
    /// Tree reuse: (tick decided, root child taken, where it should have taken us).
    reuse: Option<(i32, usize, (i32, i32))>,
    pub stats: Stats,
}

/// Distance of `pos` in `field`, stepping out of a cage (cages are not traversable, so a BFS
/// never reaches them).
fn dist_at(field: &[u16], grid: &Grid, pos: usize) -> u16 {
    if field[pos] != FAR {
        return field[pos];
    }
    let mut best = FAR;
    for k in 0..4 {
        let d = grid.nbr[pos][k] as usize;
        if d != pos && field[d] != FAR {
            best = best.min(field[d] + 1);
        }
    }
    best
}

/// The slot rule: we hold a cloak (or, with a Scavenger to fetch, a juice), the chosen move `k`
/// goes straight on, which `UseItem` does as well, and the slot is wanted: a Scavenger is up and
/// ours to win, or (cloak only) a spawn is due.
fn slot_use(g: &Game, me: usize, k: usize, ctx: &MoveCtx, grid: &Grid, p: &Params) -> bool {
    let a = &g.animals[me];
    let pos = grid.idx(a.x, a.y);
    if a.dir != dir_of(k) || grid.nbr[pos][k] as usize == pos || a.active.is_some_and(|x| x.kind != PowerUpType::ChameleonCloak) {
        return false;
    }
    let cloak = match a.held {
        Some(PowerUpType::ChameleonCloak) => true,
        Some(PowerUpType::BigMooseJuice) => false,
        _ => return false,
    };
    let fetch = ctx.powerups.iter().any(|pu| {
        pu.contents == cell::SCAVENGER && {
            let d = dist_at(&pu.dist, grid, pos);
            d != FAR && d <= pu.opp_dist.saturating_add(2)
        }
    });
    fetch || (cloak && g.ticks_until_powerup <= p.slot_due)
}

const ACTION_CHARS: [char; NA] = ['U', 'D', 'L', 'R', '*'];

impl UctBot {
    pub fn new(p: Params) -> UctBot {
        UctBot {
            p,
            ctx: None,
            tracker: None,
            grid: None,
            search: None,
            roots: Vec::new(),
            ap: None,
            fallback: Greedy::new(1, false),
            last_reply: None,
            last_sent: None,
            last_captured: 0,
            note: None,
            reuse: None,
            stats: Stats::default(),
        }
    }

    pub fn params(&self) -> &Params {
        &self.p
    }

    /// Per-move search data from the point-estimate root.
    fn move_ctx(&mut self, me: usize, point: &Game) -> MoveCtx {
        let grid = self.grid.as_mut().expect("grid");
        let n = grid.n;
        // Food field.
        let food: Vec<usize> = (0..n).filter(|&c| is_food(point.cells[c], false)).collect();
        let mut food_dist = Vec::new();
        grid.bfs(&food, &mut food_dist);
        // Power-ups and the distances to them.
        let mut powerups = Vec::new();
        for c in 0..n {
            let contents = point.cells[c];
            if (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&contents) {
                let mut dist = Vec::new();
                grid.bfs(&[c], &mut dist);
                let mut opp_dist = FAR;
                for (j, a) in point.animals.iter().enumerate() {
                    if j != me {
                        opp_dist = opp_dist.min(dist_at(&dist, grid, grid.idx(a.x, a.y)));
                    }
                }
                powerups.push(PowerUpInfo { cell: c, contents, dist, opp_dist });
            }
        }
        // Opponent paths: race for the nearest power pellet / Scavenger / Big Moose Juice when
        // no other animal is clearly nearer (sisterbottina's rule, roughly), else greedy.
        let len = self.p.horizon as usize + 2;
        let mut opp_paths = Vec::with_capacity(point.animals.len());
        for (j, a) in point.animals.iter().enumerate() {
            if j == me {
                opp_paths.push(None);
                continue;
            }
            let pos = grid.idx(a.x, a.y);
            let mut target: Option<usize> = None;
            if self.p.opp_race {
                let mut best_d = FAR;
                for (r, pu) in powerups.iter().enumerate() {
                    if pu.contents == cell::CHAMELEON_CLOAK {
                        continue;
                    }
                    let dj = dist_at(&pu.dist, grid, pos);
                    if dj < best_d {
                        best_d = dj;
                        target = Some(r);
                    }
                }
                if let Some(r) = target {
                    let pu = &powerups[r];
                    let others = point
                        .animals
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != j)
                        .map(|(_, b)| dist_at(&pu.dist, grid, grid.idx(b.x, b.y)))
                        .min()
                        .unwrap_or(FAR);
                    if best_d as u32 > others as u32 + 1 {
                        target = None;
                    }
                }
            }
            let follow = target.map(|r| powerups[r].dist.as_slice());
            opp_paths.push(Some(predict_path(
                grid,
                &point.cells,
                pos,
                a.dir,
                a.held.is_some(),
                len,
                follow,
            )));
        }
        // Best Scavenger box within reach.
        let mine = &point.animals[me];
        let mut my_dist = Vec::new();
        let my_pos = grid.idx(mine.x, mine.y);
        let mut sources = vec![my_pos];
        if !grid.trav[my_pos] {
            sources = (0..4)
                .map(|k| grid.nbr[my_pos][k] as usize)
                .filter(|&d| d != my_pos)
                .collect();
        }
        grid.bfs(&sources, &mut my_dist);
        let mut boxes = Vec::new();
        box_pellets_all(&point.cells, grid.w, grid.h, 5, 10, &mut boxes);
        let mut scav_best = 0i32;
        for c in 0..n {
            if my_dist[c] <= self.p.scav_radius {
                scav_best = scav_best.max(boxes[c]);
            }
        }
        let mut mctx = MoveCtx {
            me,
            opp_paths,
            food_dist,
            powerups,
            scav_best: scav_best as f64,
            max_ticks: point.settings().max_ticks,
            race: None,
            shun_cloak: self.p.slot && point.ticks_until_powerup <= self.p.slot_due,
            scav_field: Vec::new(),
            terr: Vec::new(),
            terr_value: 0.0,
        };
        if self.p.scav_decay > 0.0 {
            mctx.scav_field = grid.decayed_max(&boxes, self.p.scav_decay as f32);
            // Per-step discount from where we stand, so both parts of the value agree.
            let here = mctx.scav_field[my_pos] as f64;
            if here > 0.0 {
                mctx.scav_best = here; // (0 in a cage)
            }
        }
        // Territory for the next spawn (beam's term), with the opponents on their paths.
        const TERR_REACH: i32 = 30;
        let s = point.ticks_until_powerup.max(1);
        if self.p.terr > 0.0 && s <= self.p.horizon as i32 + TERR_REACH {
            if let Some(ap) = self.ap.as_ref().filter(|ap| ap.ready()) {
                let opp: Vec<(i32, i32)> = mctx
                    .opp_paths
                    .iter()
                    .flatten()
                    .map(|path| grid.xy(path.pos[(s as usize).min(path.pos.len() - 1)] as usize))
                    .collect();
                race_map(ap, grid, point, &opp, &mut mctx.terr);
                let types = &point.settings().power_ups.types;
                let total: f64 = types.iter().map(|(_, q)| q.rarity_weight.max(0) as f64).sum();
                let v: f64 = types
                    .iter()
                    .map(|(k, q)| {
                        q.rarity_weight.max(0) as f64 * powerup_value(*k, &mctx, mine.score, mine.streak_mult, &self.p)
                    })
                    .sum();
                mctx.terr_value = self.p.terr * v / total.max(1.0);
            }
        }
        // The race our rollouts run for: the best value * P(win) * discount at the root.
        let mut best = self.p.race_min;
        for (r, pu) in mctx.powerups.iter().enumerate() {
            if pu.contents != cell::POWER_PELLET && mine.held.is_some() && !slot_target(&self.p, pu, mine.held) {
                continue;
            }
            let dme = dist_at(&pu.dist, grid, my_pos);
            if dme == FAR {
                continue;
            }
            let v = on_map_value(pu, &mctx, mine.score, mine.streak_mult, &self.p)
                * p_win(pu.opp_dist as f64 - dme as f64, &self.p)
                * self.p.race_gamma.powi(dme as i32);
            if v > best {
                best = v;
                mctx.race = Some(r);
            }
        }
        mctx
    }

    /// Runs the search from `self.roots` and returns the reply (`None`: no decision possible).
    fn decide(
        &mut self,
        tick: i32,
        start: Instant,
        budget: Duration,
        me: usize,
        point: &Game,
    ) -> Option<Option<u8>> {
        if self.grid.is_none() {
            self.grid = Some(Grid::new(&point.shared));
        }
        if self.search.is_none() {
            self.search = Some(Search::new(point));
        }
        if self.p.drain && !point.animals[me].queue.is_empty() {
            // Anything sent now would run behind the queued command, no earlier than the same
            // command sent next tick, and sending every tick would keep the delay for good.
            self.reuse = None;
            self.stats.queue_waits += 1;
            self.note = Some(format!("{} queued: send nothing", point.animals[me].queue.len()));
            return Some(None);
        }
        let terr = self.p.terr > 0.0;
        if terr {
            let grid = self.grid.as_ref().expect("grid");
            let ap = self.ap.get_or_insert_with(|| AllPairs::new(grid));
            let mut done = 0;
            // In slices, within a fifth of the budget.
            while done < self.p.ap_rows
                && !ap.ready()
                && (self.p.iters.is_some() || start.elapsed() < budget.mul_f64(0.2))
            {
                done += ap.advance(grid, 10);
            }
        }
        // With the territory term, spawns inside the horizon are valued by it, not simulated.
        let spawn_t: Vec<u32> = self
            .roots
            .iter_mut()
            .map(|g| {
                if !terr {
                    return 0;
                }
                std::mem::replace(&mut g.ticks_until_powerup, i32::MAX / 4).max(1) as u32
            })
            .collect();
        let mctx = self.move_ctx(me, point);
        let grid = self.grid.as_mut().expect("grid");
        let search = self.search.as_mut().expect("search");
        let mut reused = 0u32;
        match self.reuse.take() {
            Some((t, child, expect))
                if self.p.reuse > 0.0
                    && t + 1 == tick
                    && expect == (point.animals[me].x, point.animals[me].y) =>
            {
                search.reroot(child, self.p.reuse);
                reused = search.nodes[0].n;
            }
            _ => search.reset(),
        }
        let budget_ms = self.p.ms.unwrap_or(budget.as_secs_f64() * 1000.0);
        let deadline = start + Duration::from_secs_f64(((budget_ms - self.p.margin_ms).max(1.0)) / 1000.0);
        let mut rng = Rng64::from_parts(&[self.p.seed, tick as u64, 0x7563_7400]);
        let max_iters = self.p.iters.unwrap_or(u32::MAX);
        let mut i = 0u32;
        while i < max_iters {
            if self.p.iters.is_none() && i > 0 && Instant::now() >= deadline {
                break;
            }
            let r = i as usize % self.roots.len();
            let root = &self.roots[r];
            search.iterate(root, spawn_t[r], &mctx, grid, &self.p, &mut rng);
            i += 1;
        }
        let legal = legal_mask(point, me, grid, self.p.stay_zk);
        let best = search.best_action(legal);
        self.stats.iterations += search.iterations as u64;
        self.stats.sim_ticks += search.sim_ticks;
        let mut k = best?;
        if self.p.slot && k != USE && slot_use(point, me, k, &mctx, grid, &self.p) {
            k = USE;
            self.stats.slot_uses += 1;
        }
        let act = if k == USE { action::USE_ITEM } else { dir_of(k) };
        let a = &point.animals[me];
        // Where this action takes us (if our command is applied on time).
        let pos = grid.idx(a.x, a.y);
        let next = if k == USE {
            if (1..=4).contains(&a.dir) {
                grid.nbr[pos][a.dir as usize - 1] as usize
            } else {
                pos
            }
        } else {
            grid.nbr[pos][k] as usize
        };
        self.reuse = Some((tick, search.nodes[0].child[k] as usize, grid.xy(next)));
        let repeat = act != action::USE_ITEM
            && a.queue.is_empty()
            && a.last_cmd.map(|c| c.action) == Some(act)
            && self.last_sent == Some(act);
        // Note: root children and the principal line.
        let root = &search.nodes[0];
        let mut kids = String::new();
        for kk in 0..NA {
            let c = root.child[kk] as usize;
            if legal & (1 << kk) != 0 && c != 0 {
                let nd = &search.nodes[c];
                kids.push_str(&format!(" {}{}:{:.0}", ACTION_CHARS[kk], nd.n, nd.q()));
            }
        }
        let line: String = search.principal_line(10).iter().map(|&k| ACTION_CHARS[k]).collect();
        let pu: String = mctx
            .powerups
            .iter()
            .filter(|p| p.contents != cell::POWER_PELLET)
            .map(|p| {
                format!(
                    " pu{}@{}:{}v{}",
                    p.contents,
                    p.cell,
                    dist_at(&p.dist, grid, grid.idx(a.x, a.y)),
                    p.opp_dist
                )
            })
            .collect();
        self.note = Some(format!(
            "{}{} it={}+{} dep={} [{}] pv={}{} {:.0}ms",
            ACTION_CHARS[k],
            if repeat { "(=)" } else { "" },
            search.iterations,
            reused,
            search.max_depth,
            kids.trim(),
            line,
            pu,
            start.elapsed().as_secs_f64() * 1000.0,
        ));
        if repeat {
            self.stats.nothing_sent += 1;
            Some(None)
        } else {
            Some(Some(act))
        }
    }

    fn finish_move(&mut self, start: Instant, reply: Option<u8>, captured: i32) {
        if captured != self.last_captured {
            self.last_sent = None;
        }
        self.last_captured = captured;
        self.last_reply = reply;
        if let Some(r) = reply {
            self.last_sent = Some(r);
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        self.stats.moves += 1;
        self.stats.think_ms_sum += ms;
        self.stats.think_ms_max = self.stats.think_ms_max.max(ms);
        self.stats.think_ms.push(ms as f32);
    }
}

impl UctBot {
    /// Diagnostics: feeds one observation to the tracker without searching, as if
    /// `my_last_action` had been our reply to the previous one.
    pub fn feed(&mut self, obs: &Observation, my_last_action: Option<u8>) {
        if let Some(t) = self.tracker.as_mut() {
            t.update(obs, my_last_action);
        }
        self.last_reply = my_last_action;
        if my_last_action.is_some() {
            self.last_sent = my_last_action;
        }
    }

    /// Diagnostics: the reply `act` would use for the previous observation.
    pub fn set_last_reply(&mut self, a: Option<u8>) {
        self.last_reply = a;
        if a.is_some() {
            self.last_sent = a;
        }
    }

    /// Diagnostics: the tracker.
    pub fn tracker(&self) -> Option<&Tracker> {
        self.tracker.as_ref()
    }
}

impl Bot for UctBot {
    fn name(&self) -> String {
        if self.p.truth {
            "uct-truth".to_string()
        } else {
            "uct".to_string()
        }
    }

    fn init(&mut self, ctx: &BotContext) {
        self.ctx = Some(ctx.clone());
        self.tracker = Some(Tracker::new(ctx));
        self.fallback.init(ctx);
    }

    fn act(&mut self, obs: &Observation, budget: Duration) -> Option<u8> {
        let start = Instant::now();
        let me_id = self.ctx.as_ref().map(|c| c.me.clone()).unwrap_or_default();
        let captured = obs.animal(&me_id).map(|a| a.captured).unwrap_or(0);
        if captured != self.last_captured {
            // A capture clears the engine's remembered command.
            self.last_sent = None;
        }
        let tracker = self.tracker.as_mut()?;
        tracker.update(obs, self.last_reply);
        let tms = start.elapsed().as_secs_f64() * 1000.0;
        self.stats.tracker_ms_sum += tms;
        self.stats.tracker_ms_max = self.stats.tracker_ms_max.max(tms);
        if !tracker.is_tracking() {
            self.stats.fallbacks += 1;
            let reply = self.fallback.act(obs, budget);
            self.note = Some(format!("fallback (tracker not tracking): {:?}", reply));
            self.finish_move(start, reply, captured);
            return reply;
        }
        let me = tracker.me();
        let point = tracker.root();
        self.roots.clear();
        for k in 0..self.p.roots {
            let seed = Rng64::from_parts(&[self.p.seed, obs.tick as u64, k as u64, 0x726f_6f74]).next_u64();
            self.roots.push(tracker.sample_root(seed));
        }
        let reply = match self.decide(obs.tick, start, budget, me, &point) {
            Some(r) => r,
            None => {
                self.stats.fallbacks += 1;
                self.fallback.act(obs, budget)
            }
        };
        self.finish_move(start, reply, captured);
        reply
    }

    fn act_with_truth(&mut self, obs: &Observation, truth: &Game, budget: Duration) -> Option<u8> {
        if !self.p.truth {
            return self.act(obs, budget);
        }
        let start = Instant::now();
        let me_id = self.ctx.as_ref().map(|c| c.me.clone()).unwrap_or_default();
        let Some(mine) = obs.animal(&me_id) else {
            return None;
        };
        let captured = mine.captured;
        if captured != self.last_captured {
            self.last_sent = None;
        }
        let Some(me) = truth
            .animals
            .iter()
            .position(|a| a.spawn_x == mine.spawn_x && a.spawn_y == mine.spawn_y)
        else {
            return None;
        };
        // The truth with a fresh engine RNG per root: hidden state exact, future spawns unknown.
        self.roots.clear();
        for k in 0..self.p.roots {
            let seed = Rng64::from_parts(&[self.p.seed, obs.tick as u64, k as u64, 0x7472_7574]).next_u64();
            let mut g = truth.clone();
            g.rng = DotNetRandom::new((seed >> 33) as i32);
            self.roots.push(g);
        }
        let reply = self.decide(obs.tick, start, budget, me, truth).unwrap_or_else(|| {
            self.stats.fallbacks += 1;
            self.fallback.act(obs, budget)
        });
        self.finish_move(start, reply, captured);
        reply
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }

    fn finish(&mut self) {
        if std::env::var_os("ZS_UCT_STATS").is_some() {
            let s = &self.stats;
            let m = s.moves.max(1) as f64;
            let mut t = s.think_ms.clone();
            t.sort_by(|a, b| a.total_cmp(b));
            let pct = |q: f64| -> f32 {
                if t.is_empty() {
                    0.0
                } else {
                    t[((t.len() - 1) as f64 * q).round() as usize]
                }
            };
            eprintln!(
                "[uct] moves={} iters/move={:.0} sim_ticks/move={:.0} think_ms mean={:.1} p50={:.1} p95={:.1} p99={:.1} max={:.1} over180={} tracker_ms mean={:.2} max={:.2} fallbacks={} nothing={} queue_waits={} slot_uses={}",
                s.moves,
                s.iterations as f64 / m,
                s.sim_ticks as f64 / m,
                s.think_ms_sum / m,
                pct(0.5),
                pct(0.95),
                pct(0.99),
                s.think_ms_max,
                t.iter().filter(|&&x| x > 180.0).count(),
                s.tracker_ms_sum / m,
                s.tracker_ms_max,
                s.fallbacks,
                s.nothing_sent,
                s.queue_waits,
                s.slot_uses
            );
        }
    }
}
