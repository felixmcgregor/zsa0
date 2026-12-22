//! `zs-sister-eval`: measurements for the sisterbottina port.
//!
//! ```text
//! zs-sister-eval shadow --driver SPEC [--others SPEC] [--seats 0,1,2,3] [--shadow SPEC]...
//!                [--games N] [--seed S] [--jobs J] [--max-ticks T] [--out DIR]
//!                [--model-every N] [--model-k 1,5,10]
//! ```
//!
//! Plays games (fixed timing: every reply is applied in the next tick, random order per tick)
//! in which the driver bot controls `--seats` (other seats: `--others`), feeds every `--shadow`
//! bot the same observations for those seats and compares actions state by state, broken down
//! by situation (zookeeper distance, held/active power-up, far from everything, first state)
//! and by the branch the port took. With `--model-every N` it also evaluates the opponent model
//! every N states: from the true game state it simulates the next ticks with the exact engine and
//! all driver seats modelled by [`SisterModel`]s, and compares predicted actions and positions
//! k ticks ahead with what the drivers really did (plus the cheap plan-following prediction).
//! Writes `<out>/games.jsonl` and `<out>/summary.json`.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_sister::model::SisterModel;
use zsbot_sister::service::{Branch, Work};
use zsbot_sister::Mode;
use zsbots::arena::PlayerSpec;
use zsbots::bot::{Bot, BotContext};
use zsbots::external::{ExternalBot, ExternalOptions};
use zsbots::obs::{animal_guid, Observation};
use zsbots::rng::{hash_str, Rng64};

#[derive(Clone, Debug)]
struct Cfg {
    driver: PlayerSpec,
    others: PlayerSpec,
    seats: Vec<usize>,
    shadows: Vec<PlayerSpec>,
    seeds: Vec<i32>,
    jobs: usize,
    max_ticks: Option<i32>,
    out: PathBuf,
    model_every: i32,
    model_k: Vec<usize>,
    settings: Settings,
    trace: Option<PathBuf>,
    /// Seat whose observation stream feeds a zstracker; model predictions are then also made
    /// from the tracker's root (the state a search bot in that seat would have) for the other
    /// modelled seats, and the true-root statistics are restricted to those seats too.
    model_observer: Option<usize>,
}

/// Agreement counters.
#[derive(Clone, Debug, Default)]
struct Agree {
    n: u64,
    ok: u64,
}

impl Agree {
    fn add(&mut self, ok: bool) {
        self.n += 1;
        self.ok += ok as u64;
    }
    fn merge(&mut self, o: &Agree) {
        self.n += o.n;
        self.ok += o.ok;
    }
    fn json(&self) -> Value {
        let p = if self.n > 0 { self.ok as f64 / self.n as f64 } else { f64::NAN };
        // Wilson 95% interval.
        let (lo, hi) = if self.n > 0 {
            let n = self.n as f64;
            let z = 1.96;
            let c = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
            let h = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt()) / (1.0 + z * z / n);
            (c - h, c + h)
        } else {
            (f64::NAN, f64::NAN)
        };
        json!({"n": self.n, "agree": self.ok, "rate": p, "ci95": [lo, hi]})
    }
}

#[derive(Clone, Debug, Default)]
struct ShadowStats {
    overall: Agree,
    by: BTreeMap<String, Agree>,
    mismatches: Vec<Value>,
    think_us: Vec<u32>,
}

impl ShadowStats {
    fn add(&mut self, cats: &[String], ok: bool) {
        self.overall.add(ok);
        for c in cats {
            self.by.entry(c.clone()).or_default().add(ok);
        }
    }
    fn merge(&mut self, o: &ShadowStats) {
        self.overall.merge(&o.overall);
        for (k, v) in &o.by {
            self.by.entry(k.clone()).or_default().merge(v);
        }
        if self.mismatches.len() < 200 {
            self.mismatches.extend(o.mismatches.iter().take(200 - self.mismatches.len()).cloned());
        }
        self.think_us.extend_from_slice(&o.think_us);
    }
}

#[derive(Clone, Debug, Default)]
struct ModelStats {
    /// k -> agreement of the full-simulation prediction (action at t+k-1, position at t+k).
    sim_action: BTreeMap<usize, Agree>,
    sim_pos: BTreeMap<usize, Agree>,
    plan_action: BTreeMap<usize, Agree>,
    plan_pos: BTreeMap<usize, Agree>,
    trk_action: BTreeMap<usize, Agree>,
    trk_pos: BTreeMap<usize, Agree>,
    calls: u64,
    call_ns: u128,
    clone_ns: u128,
    clones: u64,
}

impl ModelStats {
    fn merge(&mut self, o: &ModelStats) {
        for (dst, src) in [
            (&mut self.sim_action, &o.sim_action),
            (&mut self.sim_pos, &o.sim_pos),
            (&mut self.plan_action, &o.plan_action),
            (&mut self.plan_pos, &o.plan_pos),
            (&mut self.trk_action, &o.trk_action),
            (&mut self.trk_pos, &o.trk_pos),
        ] {
            for (k, v) in src {
                dst.entry(*k).or_default().merge(v);
            }
        }
        self.calls += o.calls;
        self.call_ns += o.call_ns;
        self.clone_ns += o.clone_ns;
        self.clones += o.clones;
    }
}

/// A prediction made at tick `origin` for tick `target` (action) / `target + 1` (position).
#[derive(Clone, Debug)]
struct Pred {
    /// 0: simulated from the true state, 1: from the observer's tracker root.
    root: u8,
    k: usize,
    seat: usize,
    sim_action: Option<u8>,
    sim_pos: (i32, i32),
    plan_action: Option<Option<u8>>,
    plan_pos: Option<(i32, i32)>,
}

fn make_bot(cfg: &Cfg, spec: &PlayerSpec, game: usize, seed: i32, seat: usize, tag: &str) -> Result<Box<dyn Bot>, String> {
    match spec {
        PlayerSpec::Builtin { name, params } => {
            let bot_seed = Rng64::from_parts(&[seed as u32 as u64, game as u64, seat as u64, hash_str(&spec.label()), hash_str(tag)]).next_u64();
            zsbot_sister::registry().make(&zsbots::bots::BotArgs { name: name.clone(), params: params.clone(), seed: bot_seed })
        }
        PlayerSpec::Stdio { label, command } => {
            let work = cfg.out.join("work").join(format!("g{game:04}_s{seat}{tag}"));
            let _ = std::fs::create_dir_all(&work);
            let mut opts = ExternalOptions {
                workdir: Some(work.clone()),
                stderr_log: Some(work.join("stderr.log")),
                reply_timeout: Duration::from_secs(20),
                ..ExternalOptions::default()
            };
            opts.env.push(("ZS_ARENA_WORKDIR".into(), work.display().to_string()));
            opts.env.push(("ZS_ARENA_SEAT".into(), seat.to_string()));
            opts.env.push(("ZS_ARENA_SEED".into(), seed.to_string()));
            opts.env.push(("ZS_ARENA_GAME".into(), game.to_string()));
            Ok(Box::new(ExternalBot::new(label, command, opts)))
        }
    }
}

fn situation(obs: &Observation, me: &str) -> Vec<String> {
    let mut cats = Vec::new();
    let Some(a) = obs.animal(me) else {
        return vec!["absent".into()];
    };
    if obs.tick == 1 {
        cats.push("first_state".into());
    }
    let zk = obs.zookeepers.iter().map(|z| (z.x - a.x).abs() + (z.y - a.y).abs()).min().unwrap_or(i32::MAX);
    cats.push(
        match zk {
            d if d < 5 => "zk<5",
            d if d < 10 => "zk5-9",
            _ => "zk>=10",
        }
        .into(),
    );
    match a.held {
        Some(h) => cats.push(format!("held:{}", ["power_pellet", "cloak", "scavenger", "moose"].get(h as usize).unwrap_or(&"?"))),
        None => cats.push("held:none".into()),
    }
    if let Some(p) = a.active {
        cats.push(format!("active:{}", ["power_pellet", "cloak", "scavenger", "moose"].get(p.kind as usize).unwrap_or(&"?")));
    }
    let mut pu_near = false;
    for y in 0..obs.height {
        for x in 0..obs.width {
            let c = obs.cell(x, y);
            if (5..=8).contains(&c) && (x - a.x).abs() + (y - a.y).abs() <= 10 {
                pu_near = true;
            }
        }
    }
    if pu_near {
        cats.push("powerup<=10".into());
    }
    if zk >= 10 && a.held.is_none() && a.active.is_none() && !pu_near {
        cats.push("far_from_everything".into());
    }
    cats
}

struct GameOut {
    line: Value,
    shadows: Vec<ShadowStats>,
    /// Agreement between shadows i < j (same order as `shadow_pairs`).
    pairs: Vec<ShadowStats>,
    model: ModelStats,
}

/// The pairs `(i, j)`, `i < j`, of `n` shadows.
fn shadow_pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect()
}

fn play(cfg: &Cfg, game_index: usize, seed: i32) -> Result<GameOut, String> {
    let started = Instant::now();
    let mut settings = cfg.settings.clone();
    settings.number_of_bots = 4;
    if let Some(t) = cfg.max_ticks {
        settings.max_ticks = t;
    }
    let mut game = Game::try_new(&settings, seed).map_err(|e| format!("{e}"))?;
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let specs: Vec<&PlayerSpec> = (0..4).map(|s| if cfg.seats.contains(&s) { &cfg.driver } else { &cfg.others }).collect();
    let nicks: Vec<String> = specs.iter().map(|s| s.nickname()).collect();
    let ctx = |seat: usize| BotContext { me: ids[seat].clone(), tick_ms: 200, settings: settings.clone() };
    let mut drivers: Vec<Box<dyn Bot>> = Vec::new();
    for (seat, spec) in specs.iter().enumerate() {
        let mut b = make_bot(cfg, spec, game_index, seed, seat, "")?;
        b.init(&ctx(seat));
        if let Some(f) = b.failure() {
            return Err(format!("driver seat {seat} failed to start: {f}"));
        }
        drivers.push(b);
    }
    let mut shadows: Vec<Vec<(usize, Box<dyn Bot>)>> = Vec::new();
    for (k, spec) in cfg.shadows.iter().enumerate() {
        let mut v = Vec::new();
        for &seat in &cfg.seats {
            let mut b = make_bot(cfg, spec, game_index, seed, seat, &format!("-shadow{k}"))?;
            b.init(&ctx(seat));
            v.push((seat, b));
        }
        shadows.push(v);
    }
    let mut sstats: Vec<ShadowStats> = vec![ShadowStats::default(); cfg.shadows.len()];
    let pair_list = shadow_pairs(cfg.shadows.len());
    let mut pstats: Vec<ShadowStats> = vec![ShadowStats::default(); pair_list.len()];
    let mut mstats = ModelStats::default();
    let budget = Duration::from_millis(150);
    let mut prng = Rng64::from_parts(&[seed as u32 as u64, game_index as u64, 0xfeed]);
    let mut pending: Vec<(usize, u8)> = Vec::new();

    // Opponent-model evaluation state.
    let model_on = cfg.model_every > 0;
    let kmax = cfg.model_k.iter().copied().max().unwrap_or(1);
    let model_seed = Rng64::from_parts(&[seed as u32 as u64, game_index as u64, 0x30de1]).next_u64();
    let mut models: Vec<(usize, SisterModel)> = cfg
        .seats
        .iter()
        .map(|&s| (s, SisterModel::new(&ids[s], Mode::Random { seed: model_seed ^ ((s as u64 + 1) * 0x9e37_79b9_7f4a_7c15) })))
        .collect();
    let mut work = Work::default();
    let mut preds: BTreeMap<i32, Vec<Pred>> = BTreeMap::new();
    let mut real_pos: BTreeMap<i32, [(i32, i32); 4]> = BTreeMap::new();
    let mut tracker = cfg.model_observer.filter(|_| model_on).map(|s| zstracker::Tracker::new(&ctx(s)));
    let mut prev_actions: [Option<u8>; 4] = [None; 4];

    let mut ticks = 0;
    // Golden trace: per tick the commands in enqueue order, per state every seat's reply.
    let mut tr_enq: Vec<Value> = Vec::new();
    let mut tr_act: Vec<Value> = Vec::new();
    loop {
        prng.shuffle(&mut pending);
        if cfg.trace.is_some() {
            tr_enq.push(json!(pending.iter().map(|&(s, a)| [s as u32, a as u32]).collect::<Vec<_>>()));
        }
        for (seat, a) in pending.drain(..) {
            game.enqueue(seat, a);
        }
        if game.tick() {
            break;
        }
        let t = game.tick;
        ticks = t;
        let obs = Observation::from_game(&game, &ids, &nicks);
        let mut pos = [(0, 0); 4];
        for (i, a) in game.animals.iter().enumerate() {
            pos[i] = (a.y, a.x);
        }
        real_pos.insert(t, pos);
        if let (Some(tr), Some(o)) = (tracker.as_mut(), cfg.model_observer) {
            tr.update(&obs, prev_actions[o]);
        }

        // Model predictions from the true state after tick t, before the models see it.
        if model_on && t % cfg.model_every == 0 {
            let mut roots: Vec<(u8, Game)> = vec![(0, game.clone())];
            if let Some(tr) = tracker.as_ref().filter(|tr| tr.is_tracking()) {
                roots.push((1, tr.root()));
            }
            for (root, mut sim) in roots {
                // Seat -> index of that animal in the root (the tracker's registration order
                // should match, but map through the spawn cells to be safe).
                let index_of = |seat: usize| -> Option<usize> {
                    let a = &game.animals[seat];
                    sim.animals.iter().position(|b| (b.spawn_x, b.spawn_y) == (a.spawn_x, a.spawn_y))
                };
                let map: Vec<(usize, Option<usize>)> = models.iter().map(|(s, _)| (*s, index_of(*s))).collect();
                let c0 = Instant::now();
                let mut sim_models: Vec<(usize, SisterModel)> = models.clone();
                mstats.clone_ns += c0.elapsed().as_nanos();
                mstats.clones += 1;
                for j in 0..kmax {
                    let mut acts: Vec<(usize, u8)> = Vec::new();
                    let mut step_preds = Vec::new();
                    for (mi, (seat, m)) in sim_models.iter_mut().enumerate() {
                        let Some(idx) = map[mi].1 else { continue };
                        let c = Instant::now();
                        let a = m.act_on_game(&sim, idx, &mut work);
                        mstats.call_ns += c.elapsed().as_nanos();
                        mstats.calls += 1;
                        if let Some(a) = a {
                            acts.push((idx, a));
                        }
                        step_preds.push((*seat, idx, a));
                    }
                    for &(idx, a) in &acts {
                        sim.enqueue(idx, a);
                    }
                    sim.tick();
                    if cfg.model_k.contains(&(j + 1)) {
                        for (seat, idx, a) in step_preds {
                            if cfg.model_observer == Some(seat) {
                                continue;
                            }
                            let an = &sim.animals[idx];
                            preds.entry(t + j as i32).or_default().push(Pred {
                                root,
                                k: j + 1,
                                seat,
                                sim_action: a,
                                sim_pos: (an.y, an.x),
                                plan_action: None,
                                plan_pos: None,
                            });
                        }
                    }
                    if sim.game_over {
                        break;
                    }
                }
            }
        }

        // Drivers.
        let mut actions: [Option<u8>; 4] = [None; 4];
        for seat in 0..4 {
            let a = drivers[seat].act(&obs, budget);
            actions[seat] = a;
            if let Some(a) = a {
                pending.push((seat, a));
            }
        }
        if cfg.trace.is_some() {
            tr_act.push(json!(actions.to_vec()));
        }
        prev_actions = actions;

        // Models see the real state (keeps them in sync); plan-following predictions.
        if model_on {
            for (seat, m) in models.iter_mut() {
                m.observe(&obs, &mut work);
                if t % cfg.model_every == 0 {
                    for &k in &cfg.model_k {
                        let pa = m.plan_action(k - 1, obs.width, obs.height);
                        let pp = m.plan().get(k).copied();
                        if let Some(v) = preds.get_mut(&(t + k as i32 - 1)) {
                            if let Some(p) = v.iter_mut().find(|p| p.root == 0 && p.seat == *seat && p.k == k) {
                                p.plan_action = Some(pa);
                                p.plan_pos = pp;
                            }
                        }
                    }
                }
            }
            // Score predictions that target this tick's action (and the position after it,
            // which is known one tick later: scored below with real_pos of t + 1).
            if let Some(v) = preds.get(&t) {
                for p in v {
                    let real = actions[p.seat];
                    if p.root == 1 {
                        mstats.trk_action.entry(p.k).or_default().add(p.sim_action == real);
                        continue;
                    }
                    mstats.sim_action.entry(p.k).or_default().add(p.sim_action == real);
                    if let Some(pa) = p.plan_action {
                        mstats.plan_action.entry(p.k).or_default().add(pa == real);
                    }
                }
            }
            if let Some(v) = preds.remove(&(t - 1)) {
                for p in v {
                    let real = pos[p.seat];
                    if p.root == 1 {
                        mstats.trk_pos.entry(p.k).or_default().add(p.sim_pos == real);
                        continue;
                    }
                    mstats.sim_pos.entry(p.k).or_default().add(p.sim_pos == real);
                    if p.plan_action.is_some() {
                        mstats.plan_pos.entry(p.k).or_default().add(p.plan_pos == Some(real));
                    }
                }
            }
        }

        // Shadows.
        let mut sh_acts: Vec<Vec<(Option<u8>, Vec<String>)>> = vec![Vec::new(); shadows.len()];
        for (k, sh) in shadows.iter_mut().enumerate() {
            for (seat, b) in sh.iter_mut() {
                let c = Instant::now();
                let a = b.act(&obs, budget);
                let us = c.elapsed().as_micros().min(u32::MAX as u128) as u32;
                let st = &mut sstats[k];
                st.think_us.push(us);
                let real = actions[*seat];
                let ok = a == real;
                let mut cats = situation(&obs, &ids[*seat]);
                if let Some(note) = b.note() {
                    // Port shadows: the branch is the second field of the note.
                    if let Some(branch) = note.split('|').nth(1).and_then(|s| s.split_whitespace().next()) {
                        cats.push(format!("port_branch:{branch}"));
                    }
                    if let Some(exc) = note.strip_prefix("threw ").and_then(|s| s.split_whitespace().next()) {
                        cats.push(format!("port_exception:{exc}"));
                    }
                    if note.starts_with("use ") {
                        cats.push("port_action:use".into());
                    }
                }
                if !ok && st.mismatches.len() < 50 {
                    st.mismatches.push(json!({"game": game_index, "seed": seed, "tick": t, "seat": seat, "driver": real, "shadow": a, "cats": cats, "note": b.note()}));
                }
                st.add(&cats, ok);
                sh_acts[k].push((a, cats));
            }
        }
        for (pi, &(i, j)) in pair_list.iter().enumerate() {
            for (x, y) in sh_acts[i].iter().zip(&sh_acts[j]) {
                // Situation categories without the port-only ones (those come from shadow i).
                let cats: Vec<String> = x.1.iter().filter(|c| !c.starts_with("port_")).cloned().collect();
                pstats[pi].add(&cats, x.0 == y.0);
            }
        }
    }
    for b in drivers.iter_mut() {
        b.finish();
    }
    for sh in shadows.iter_mut() {
        for (_, b) in sh.iter_mut() {
            b.finish();
        }
    }
    if let Some(dir) = &cfg.trace {
        let _ = std::fs::create_dir_all(dir);
        let t = json!({"seed": seed, "max_ticks": settings.max_ticks, "driver": cfg.driver.label(),
                       "enqueue": tr_enq, "actions": tr_act,
                       "scores": game.animals.iter().map(|a| a.score).collect::<Vec<_>>()});
        let _ = std::fs::write(dir.join(format!("trace_seed{seed}.json")), t.to_string());
    }
    let scores: Vec<i32> = game.animals.iter().map(|a| a.score).collect();
    let captured: Vec<i32> = game.animals.iter().map(|a| a.captured).collect();
    let line = json!({
        "game": game_index, "seed": seed, "ticks": ticks, "scores": scores, "captured": captured,
        "power_ups_used": game.animals.iter().map(|a| a.power_ups_used).collect::<Vec<_>>(),
        "wall_s": started.elapsed().as_secs_f64(),
        "shadows": sstats.iter().map(|s| s.overall.json()).collect::<Vec<_>>(),
        "shadow_pairs": pstats.iter().map(|s| s.overall.json()).collect::<Vec<_>>(),
    });
    let _ = Branch::None;
    Ok(GameOut { line, shadows: sstats, pairs: pstats, model: mstats })
}

fn percentile(sorted: &[u32], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1] as f64
}

fn parse_list<T: std::str::FromStr>(s: &str) -> Result<Vec<T>, String> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse::<T>().map_err(|_| format!("bad list item '{x}'"))).collect()
}

/// `bench`: 4x sister-rs in-process on one thread; think time per decision (first decision of
/// each bot separately: it also computes the dead ends and warp points) and the cost of the
/// one-off map analysis.
fn bench(games: usize, seed: i32, max_ticks: Option<i32>) {
    let mut settings = Settings::competition();
    if let Some(t) = max_ticks {
        settings.max_ticks = t;
    }
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let nicks: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
    let mut times: Vec<u32> = Vec::new();
    let mut first: Vec<u32> = Vec::new();
    let mut map_us: Vec<f64> = Vec::new();
    let mut scores: Vec<i32> = Vec::new();
    let t0 = Instant::now();
    for g in 0..games {
        let seed = seed + g as i32;
        let mut game = Game::new(&settings, seed);
        let mut bots: Vec<zsbot_sister::SisterBot> = (0..4)
            .map(|i| zsbot_sister::SisterBot::new(Mode::Random { seed: (seed as u64) << 8 | i as u64 }))
            .collect();
        for (i, b) in bots.iter_mut().enumerate() {
            b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() });
        }
        let mut prng = Rng64::from_parts(&[seed as u32 as u64, 0xbe7c]);
        let mut pending: Vec<(usize, u8)> = Vec::new();
        let mut firsts = [true; 4];
        loop {
            prng.shuffle(&mut pending);
            for (seat, a) in pending.drain(..) {
                game.enqueue(seat, a);
            }
            if game.tick() {
                break;
            }
            let obs = Observation::from_game(&game, &ids, &nicks);
            if game.tick == 1 {
                let mut grid = zsbot_sister::grid::Grid::default();
                let mut pu = Vec::new();
                grid.load(obs.width, obs.height, &obs.cells, &mut pu);
                let c = Instant::now();
                let d = zsbot_sister::grid::find_dead_ends(&grid);
                let w = zsbot_sister::grid::Warps::new(&grid, zsbot_sister::grid::check_warp(&grid));
                map_us.push(c.elapsed().as_secs_f64() * 1e6);
                std::hint::black_box((d, w));
            }
            for (i, b) in bots.iter_mut().enumerate() {
                let c = Instant::now();
                let a = b.act(&obs, Duration::from_millis(150));
                let us = c.elapsed().as_micros() as u32;
                if firsts[i] {
                    firsts[i] = false;
                    first.push(us);
                } else {
                    times.push(us);
                }
                if let Some(a) = a {
                    pending.push((i, a));
                }
            }
        }
        scores.extend(game.animals.iter().map(|a| a.score));
    }
    times.sort_unstable();
    first.sort_unstable();
    let mean = |v: &[u32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64;
    let out = json!({
        "games": games, "decisions": times.len(), "wall_s": t0.elapsed().as_secs_f64(),
        "think_ms": {"mean": mean(&times) / 1000.0, "p50": percentile(&times, 0.5) / 1000.0,
                     "p90": percentile(&times, 0.9) / 1000.0, "p99": percentile(&times, 0.99) / 1000.0,
                     "p999": percentile(&times, 0.999) / 1000.0,
                     "max": times.last().copied().unwrap_or(0) as f64 / 1000.0},
        "first_decision_ms": {"mean": mean(&first) / 1000.0, "max": first.last().copied().unwrap_or(0) as f64 / 1000.0},
        "map_analysis_ms_mean": map_us.iter().sum::<f64>() / map_us.len().max(1) as f64 / 1000.0,
        "mean_score": scores.iter().map(|&s| s as f64).sum::<f64>() / scores.len().max(1) as f64,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}

/// `fuzz`: feeds the same sequences of (mutated) observations to the deterministic C# oracle and
/// to the port in deterministic mode and compares every action. Mutations push the bot into rare
/// branches: only dead-end pellets left (EscapeZookeeper), zookeepers next to the bot, random
/// held/active power-ups, power-up cells, late ticks, score jumps.
fn fuzz(oracle: &str, cases: usize, seed: u64, len: usize, out: &std::path::Path) {
    use zsbot_sister::grid;
    let settings = Settings::competition();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let nicks: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
    let mut total = 0u64;
    let mut agree = 0u64;
    let mut branch_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut mismatches: Vec<Value> = Vec::new();
    let _ = std::fs::create_dir_all(out);
    for case in 0..cases {
        let mut rng = Rng64::from_parts(&[seed, case as u64, 0xf022]);
        let game_seed = 1 + (rng.below(1_000_000) as i32);
        let mut game = Game::new(&settings, game_seed);
        let me_seat = rng.below(4) as usize;
        // Warm-up: random legal-ish play for 0..400 ticks.
        let warm = rng.below(400) as i32;
        for _ in 0..warm {
            for seat in 0..4 {
                if rng.below(4) == 0 {
                    game.enqueue(seat, 1 + rng.below(4) as u8);
                }
            }
            if game.tick() {
                break;
            }
        }
        let work = out.join(format!("work/c{case:04}"));
        let _ = std::fs::create_dir_all(&work);
        let mut opts = ExternalOptions { workdir: Some(work.clone()), stderr_log: Some(work.join("stderr.log")), reply_timeout: Duration::from_secs(20), ..ExternalOptions::default() };
        opts.env.push(("ZS_ARENA_WORKDIR".into(), work.display().to_string()));
        let mut ext = ExternalBot::new("oracle", oracle, opts);
        let ctx = BotContext { me: ids[me_seat].clone(), tick_ms: 200, settings: settings.clone() };
        ext.init(&ctx);
        if let Some(f) = ext.failure() {
            eprintln!("oracle failed to start: {f}");
            return;
        }
        let mut port = zsbot_sister::SisterBot::new(Mode::Det { seed: 12345 });
        port.init(&ctx);
        let mut dead: Option<grid::DeadEnds> = None;
        for step in 0..len {
            let mut obs = Observation::from_game(&game, &ids, &nicks);
            let w = obs.width;
            let h = obs.height;
            if dead.is_none() {
                let mut g = grid::Grid::default();
                let mut pu = Vec::new();
                g.load(w, h, &obs.cells, &mut pu);
                dead = Some(grid::find_dead_ends(&g));
            }
            let de = dead.as_ref().unwrap();
            let me_idx = obs.animals.iter().position(|a| a.id == ids[me_seat]).unwrap();
            let (mx, my) = (obs.animals[me_idx].x, obs.animals[me_idx].y);
            // Mutations.
            if rng.below(4) == 0 {
                // Keep only pellets in dead ends (sometimes none at all).
                let keep_frac = rng.below(3);
                for i in 0..obs.cells.len() {
                    if obs.cells[i] == 2 && (!de.member[i] || keep_frac == 0) {
                        obs.cells[i] = 0;
                    }
                }
            }
            if rng.below(3) == 0 && !obs.zookeepers.is_empty() {
                // Move a zookeeper close to the bot.
                for _ in 0..20 {
                    let dx = rng.below(7) as i32 - 3;
                    let dy = rng.below(7) as i32 - 3;
                    let (zx, zy) = (mx + dx, my + dy);
                    if zx >= 0 && zx < w && zy >= 0 && zy < h && obs.cell(zx, zy) != 1 && (dx, dy) != (0, 0) {
                        let k = rng.below(obs.zookeepers.len() as u64) as usize;
                        obs.zookeepers[k].x = zx;
                        obs.zookeepers[k].y = zy;
                        break;
                    }
                }
            }
            if rng.below(4) == 0 {
                obs.animals[me_idx].held = if rng.below(4) == 0 { None } else { Some(rng.below(4) as u8) };
            }
            if rng.below(6) == 0 {
                obs.animals[me_idx].active = Some(zsbots::obs::ObsActive { kind: rng.below(4) as u8, ticks: 1 + rng.below(20) as i32, value: 1.0 });
            }
            if rng.below(3) == 0 {
                for _ in 0..(1 + rng.below(4)) {
                    let x = (mx + rng.below(31) as i32 - 15).clamp(0, w - 1);
                    let y = (my + rng.below(31) as i32 - 15).clamp(0, h - 1);
                    let i = obs.index(x, y);
                    if obs.cells[i] == 0 || obs.cells[i] == 2 {
                        obs.cells[i] = 5 + rng.below(4) as u8;
                    }
                }
            }
            if rng.below(10) == 0 {
                obs.tick = 975 + rng.below(30) as i32;
            }
            if rng.below(4) == 0 {
                // No power-ups on the board (pellet A* branch when few pellets are left).
                for c in obs.cells.iter_mut() {
                    if (5..=8).contains(c) {
                        *c = 0;
                    }
                }
            }
            if rng.below(8) == 0 {
                // Jump to another cell (capture/wrap detection), sometimes onto a power-up.
                for _ in 0..20 {
                    let x = (mx + rng.below(9) as i32 - 4).rem_euclid(w);
                    let y = (my + rng.below(9) as i32 - 4).rem_euclid(h);
                    let i = obs.index(x, y);
                    if obs.cells[i] != 1 {
                        obs.animals[me_idx].x = x;
                        obs.animals[me_idx].y = y;
                        if rng.below(3) == 0 && obs.cells[i] != 4 && obs.cells[i] != 3 {
                            obs.cells[i] = 5 + rng.below(4) as u8;
                        }
                        break;
                    }
                }
            }
            if rng.below(5) == 0 {
                // Another animal right next to the bot.
                let k = (me_idx + 1 + rng.below(3) as usize) % obs.animals.len();
                let (bx, by) = (obs.animals[me_idx].x, obs.animals[me_idx].y);
                let (dx, dy) = [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)][rng.below(5) as usize];
                let (ax, ay) = ((bx + dx).rem_euclid(w), (by + dy).rem_euclid(h));
                if obs.cell(ax, ay) != 1 {
                    obs.animals[k].x = ax;
                    obs.animals[k].y = ay;
                }
            }
            if rng.below(3) == 0 {
                obs.animals[me_idx].score += rng.below(500) as i32;
            }
            let a_or = ext.act(&obs, Duration::from_millis(150));
            let a_port = port.act(&obs, Duration::from_millis(150));
            total += 1;
            let note = port.note().unwrap_or_default();
            let branch = note.split('|').nth(1).and_then(|s| s.split_whitespace().next()).unwrap_or("?").to_string();
            *branch_counts.entry(branch.clone()).or_default() += 1;
            if let Some(e) = note.strip_prefix("threw ").and_then(|s| s.split_whitespace().next()) {
                *branch_counts.entry(format!("exception:{e}")).or_default() += 1;
            }
            if a_or == a_port {
                agree += 1;
            } else if mismatches.len() < 50 {
                mismatches.push(json!({"case": case, "step": step, "game_seed": game_seed, "oracle": a_or, "port": a_port, "note": note}));
            }
            if ext.failure().is_some() {
                eprintln!("case {case}: oracle failed: {:?}", ext.failure());
                break;
            }
            // Advance the real game (the bot's own action from the port, random others).
            for seat in 0..4 {
                if seat == me_seat {
                    if let Some(a) = a_port {
                        game.enqueue(seat, a);
                    }
                } else if rng.below(3) == 0 {
                    game.enqueue(seat, 1 + rng.below(4) as u8);
                }
            }
            if game.tick() {
                break;
            }
        }
        ext.finish();
        if case % 20 == 19 {
            println!("{} cases: {agree}/{total} agree", case + 1);
        }
    }
    let outj = json!({"cases": cases, "states": total, "agree": agree, "branches": branch_counts, "mismatches": mismatches});
    let text = serde_json::to_string_pretty(&outj).unwrap();
    std::fs::write(out.join("fuzz.json"), &text).expect("fuzz.json");
    println!("{text}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "fuzz" {
        let mut oracle = String::new();
        let mut cases = 100;
        let mut seed = 1u64;
        let mut len = 40;
        let mut out = PathBuf::from("runs/bots/sister/fuzz");
        let mut it = args.into_iter().skip(2);
        while let Some(flag) = it.next() {
            let v = it.next().expect("value");
            match flag.as_str() {
                "--oracle" => oracle = v,
                "--cases" => cases = v.parse().expect("cases"),
                "--seed" => seed = v.parse().expect("seed"),
                "--len" => len = v.parse().expect("len"),
                "--out" => out = PathBuf::from(v),
                other => panic!("unknown option {other}"),
            }
        }
        fuzz(&oracle, cases, seed, len, &out);
        return;
    }
    if args.len() >= 2 && args[1] == "bench" {
        let mut games = 10;
        let mut seed = 1;
        let mut max_ticks = None;
        let mut it = args.into_iter().skip(2);
        while let Some(flag) = it.next() {
            let v = it.next().expect("value");
            match flag.as_str() {
                "--games" => games = v.parse().expect("games"),
                "--seed" => seed = v.parse().expect("seed"),
                "--max-ticks" => max_ticks = Some(v.parse().expect("max-ticks")),
                other => panic!("unknown option {other}"),
            }
        }
        bench(games, seed, max_ticks);
        return;
    }
    if args.len() < 2 || args[1] != "shadow" {
        eprintln!("usage: zs-sister-eval shadow --driver SPEC [--others SPEC] [--seats 0,1,2,3] [--shadow SPEC]... [--games N] [--seed S | --seeds a,b] [--jobs J] [--max-ticks T] [--out DIR] [--model-every N] [--model-k 1,5,10] [--model-observer SEAT] [--settings FILE] [--trace DIR]");
        std::process::exit(2);
    }
    let mut it = args.into_iter().skip(2);
    let mut driver = None;
    let mut others = "builtin:refbot".to_string();
    let mut seats = vec![0, 1, 2, 3];
    let mut shadows = Vec::new();
    let mut games = 1usize;
    let mut seed = 1i32;
    let mut seeds: Option<Vec<i32>> = None;
    let mut jobs = 1usize;
    let mut max_ticks = None;
    let mut out = PathBuf::from("runs/bots/sister/eval");
    let mut model_every = 0;
    let mut model_k = vec![1, 5, 10];
    let mut settings = Settings::competition();
    let mut trace = None;
    let mut model_observer = None;
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--driver" => driver = Some(val()),
            "--others" => others = val(),
            "--seats" => seats = parse_list(&val()).expect("seats"),
            "--shadow" => shadows.push(val()),
            "--games" => games = val().parse().expect("games"),
            "--seed" => seed = val().parse().expect("seed"),
            "--seeds" => seeds = Some(parse_list(&val()).expect("seeds")),
            "--jobs" => jobs = val().parse().expect("jobs"),
            "--max-ticks" => max_ticks = Some(val().parse().expect("max-ticks")),
            "--out" => out = PathBuf::from(val()),
            "--model-every" => model_every = val().parse().expect("model-every"),
            "--model-k" => model_k = parse_list(&val()).expect("model-k"),
            "--settings" => settings = zsbots::stdio::load_settings(&val()).expect("settings"),
            "--trace" => trace = Some(PathBuf::from(val())),
            "--model-observer" => model_observer = Some(val().parse().expect("model-observer")),
            other => {
                eprintln!("unknown option {other}");
                std::process::exit(2);
            }
        }
    }
    let seeds: Vec<i32> = match seeds {
        Some(s) => (0..games.max(s.len())).map(|i| s[i % s.len()]).collect(),
        None => (0..games).map(|i| seed + i as i32).collect(),
    };
    let cfg = Cfg {
        driver: PlayerSpec::parse(&driver.expect("--driver is required")).expect("driver spec"),
        others: PlayerSpec::parse(&others).expect("others spec"),
        seats,
        shadows: shadows.iter().map(|s| PlayerSpec::parse(s).expect("shadow spec")).collect(),
        seeds,
        jobs,
        max_ticks,
        out: out.clone(),
        model_every,
        model_k,
        settings,
        trace,
        model_observer,
    };
    std::fs::create_dir_all(&out).expect("out dir");
    let log = Mutex::new(std::fs::File::create(out.join("games.jsonl")).expect("games.jsonl"));
    let next = AtomicUsize::new(0);
    let npairs = shadow_pairs(cfg.shadows.len()).len();
    /// Per shadow, the model, the per-game lines, per shadow pair.
    type Totals = (Vec<ShadowStats>, ModelStats, Vec<Value>, Vec<ShadowStats>);
    let total: Mutex<Totals> = Mutex::new((
        vec![ShadowStats::default(); cfg.shadows.len()],
        ModelStats::default(),
        Vec::new(),
        vec![ShadowStats::default(); npairs],
    ));
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..cfg.jobs.max(1) {
            scope.spawn(|| loop {
                let g = next.fetch_add(1, Ordering::SeqCst);
                if g >= cfg.seeds.len() {
                    break;
                }
                let seed = cfg.seeds[g];
                match play(&cfg, g, seed) {
                    Ok(r) => {
                        {
                            use std::io::Write;
                            let mut f = log.lock().unwrap();
                            let _ = writeln!(f, "{}", r.line);
                        }
                        println!("game {g} seed {seed}: {}", r.line["shadows"]);
                        let mut tot = total.lock().unwrap();
                        for (k, s) in r.shadows.iter().enumerate() {
                            tot.0[k].merge(s);
                        }
                        tot.1.merge(&r.model);
                        tot.2.push(r.line);
                        for (k, s) in r.pairs.iter().enumerate() {
                            tot.3[k].merge(s);
                        }
                    }
                    Err(e) => eprintln!("game {g} seed {seed} failed: {e}"),
                }
            });
        }
    });
    let (mut sh, model, lines, pairs) = total.into_inner().unwrap();
    let mut summary = json!({
        "driver": cfg.driver.label(), "others": cfg.others.label(), "seats": cfg.seats,
        "games": lines.len(), "wall_s": t0.elapsed().as_secs_f64(),
    });
    let mut shadow_out = Vec::new();
    for (k, s) in sh.iter_mut().enumerate() {
        s.think_us.sort_unstable();
        let mean = s.think_us.iter().map(|&x| x as f64).sum::<f64>() / s.think_us.len().max(1) as f64;
        shadow_out.push(json!({
            "shadow": cfg.shadows[k].label(),
            "overall": s.overall.json(),
            "by_situation": s.by.iter().map(|(c, a)| (c.clone(), a.json())).collect::<serde_json::Map<String, Value>>(),
            "think_ms": {"mean": mean / 1000.0, "p50": percentile(&s.think_us, 0.5) / 1000.0, "p99": percentile(&s.think_us, 0.99) / 1000.0, "max": s.think_us.last().copied().unwrap_or(0) as f64 / 1000.0},
            "mismatch_samples": s.mismatches.iter().take(30).cloned().collect::<Vec<_>>(),
        }));
    }
    summary["shadows"] = Value::Array(shadow_out);
    summary["shadow_pairs"] = Value::Array(
        shadow_pairs(cfg.shadows.len())
            .iter()
            .zip(&pairs)
            .map(|(&(i, j), s)| {
                json!({
                    "a": i, "b": j, "a_spec": cfg.shadows[i].label(), "b_spec": cfg.shadows[j].label(),
                    "overall": s.overall.json(),
                    "by_situation": s.by.iter().map(|(c, a)| (c.clone(), a.json())).collect::<serde_json::Map<String, Value>>(),
                })
            })
            .collect(),
    );
    if cfg.model_every > 0 {
        let m = |map: &BTreeMap<usize, Agree>| map.iter().map(|(k, a)| (k.to_string(), a.json())).collect::<serde_json::Map<String, Value>>();
        summary["model"] = json!({
            "every": cfg.model_every,
            "sim_action": m(&model.sim_action), "sim_position": m(&model.sim_pos),
            "plan_action": m(&model.plan_action), "plan_position": m(&model.plan_pos),
            "observer": cfg.model_observer,
            "tracker_root_action": m(&model.trk_action), "tracker_root_position": m(&model.trk_pos),
            "decision_us_mean": model.call_ns as f64 / model.calls.max(1) as f64 / 1000.0,
            "calls": model.calls,
            "clone_us_mean": model.clone_ns as f64 / model.clones.max(1) as f64 / 1000.0,
        });
    }
    let text = serde_json::to_string_pretty(&summary).unwrap();
    std::fs::write(out.join("summary.json"), &text).expect("summary");
    println!("{text}");
}
