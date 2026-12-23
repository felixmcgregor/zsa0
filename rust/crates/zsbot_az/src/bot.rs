//! `builtin:az`: the network + decoupled PUCT bot.
//!
//! Every state: feed the observation to the [`Tracker`], take its point-estimate root (the
//! bot's own pending command and the zookeeper/streak/respawn estimates included), search with
//! the network, send the most visited root action of our animal through [`command_for`].
//! Opponents are modelled either as searchers with their own decoupled statistics and the
//! network's priors (`opp=decoupled`, AlphaZero-style, the default) or by the greedy policy
//! (`opp=greedy`; then only our animal is evaluated by the network).
//!
//! # Work per move
//!
//! * `sims=0` (default, play): time-limited. Budget = `min(arena budget, ms)` minus `safety`
//!   milliseconds; the search stops early when the next simulation would not fit.
//! * `sims=N` (gates, evaluations): **fixed work**, exactly `N` simulations per move whatever
//!   the machine load, so results are reproducible (an earlier version kept the wall-clock limit
//!   as well and silently cut moves short on a loaded machine; review finding,
//!   `tests/review_sys_bot.rs::sims_parameter_gives_that_many_simulations`). `timecap=1` restores
//!   the time limit as a hard cap; moves it cuts short are counted (`trunc=` in the note).
//!
//! # Backlog after a late reply
//!
//! When a reply reaches the engine after the next tick has started, it waits in the animal's
//! queue and every later command is applied a tick late until the bot sends nothing for a tick
//! (PLAN.md, "Commands can lag a tick"). Whenever the tracker root shows our own queue
//! non-empty, the bot therefore sends nothing ("drain", no search): the queued command is
//! applied next tick whatever we send, so sending nothing loses nothing, and the next decision
//! reaches the engine on time again. Without this rule a low-simulation search followed the
//! network's "keep going" prior, which at a backlogged root is the reverse of the queued move,
//! and reversed back and forth for up to 22 ticks (review finding,
//! `tests/review_sys_bot.rs::send_nothing_matches_the_true_engine_state_with_late_replies`).
//!
//! The model is loaded and warmed up in `init` (cached per path, so arena games share one
//! copy). `truth=1` searches from the true engine state instead of the tracker root: an
//! arena-only diagnostic of what tracking errors cost, never available on the real engine.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::Game;
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::BotArgs;
use zsbots::obs::Observation;
use zsbots::rng::Rng64;
use zstracker::Tracker;

use crate::evaluator::NetEvaluator;
use crate::features::{legal_mask, ACTION_NAMES};
use crate::net::Net;
use crate::search::{command_for, OppModel, Search, SearchConfig};

#[derive(Clone, Debug)]
pub struct AzParams {
    pub model: String,
    pub ms: u64,
    /// `0`: time-limited search; `N > 0`: exactly `N` simulations per move (module docs).
    pub sims: usize,
    pub c_puct: f32,
    pub fpu: f32,
    pub fpu_visits: f32,
    pub max_depth: usize,
    /// Weights of points and placement in the search (`search`, "Points").
    pub points_w: f32,
    pub place_w: f32,
    pub prior_temp: f32,
    /// Fresh dice for every simulation ([`SearchConfig::reroll`]).
    pub reroll: bool,
    pub opp: OppModel,
    pub safety_ms: u64,
    pub temperature: f32,
    pub truth: bool,
    /// No search: play the network's most probable legal action.
    pub policy_only: bool,
    pub seed: u64,
    /// With `sims > 0`: also stop at the time budget (moves cut short are counted).
    pub time_cap: bool,
}

/// The `builtin:az` options (registry help text).
pub const AZ_HELP: &str = "AlphaZero-style network + decoupled PUCT on the tracker root [model=PATH ms=150 sims=0 (N>0: exactly N per move) timecap=0|1 opp=decoupled|greedy cpuct=1.5 fpu=0.2 fpuv=1 depth=64 points=0 place=1 ptemp=1 reroll=0|1 safety=10 temp=0 truth=0|1 policy=0|1]";

impl AzParams {
    pub fn from_args(a: &BotArgs) -> Result<AzParams, String> {
        a.only(&["model", "ms", "sims", "timecap", "cpuct", "fpu", "fpuv", "depth", "points", "place", "ptemp", "reroll", "opp", "safety", "temp", "truth", "policy"])?;
        let model = match a.get_str("model") {
            Some(m) => m.to_string(),
            None => std::env::var("ZSAZ_MODEL").map_err(|_| "builtin:az needs model=PATH (or ZSAZ_MODEL)".to_string())?,
        };
        let opp = match a.get_str("opp").unwrap_or("decoupled") {
            "decoupled" => OppModel::Decoupled,
            "greedy" => OppModel::Greedy,
            o => return Err(format!("opp={o}: expected decoupled or greedy")),
        };
        let max_depth = a.get_u64("depth", 64)? as usize;
        if max_depth == 0 {
            // A depth-0 search would run simulations that never leave the root (no visits).
            return Err("depth must be at least 1".into());
        }
        Ok(AzParams {
            model,
            ms: a.get_u64("ms", 150)?,
            sims: a.get_u64("sims", 0)? as usize,
            c_puct: a.get_f64("cpuct", 1.5)? as f32,
            fpu: a.get_f64("fpu", 0.2)? as f32,
            fpu_visits: a.get_f64("fpuv", 1.0)? as f32,
            max_depth,
            points_w: a.get_f64("points", 0.0)? as f32,
            place_w: a.get_f64("place", 1.0)? as f32,
            prior_temp: a.get_f64("ptemp", 1.0)? as f32,
            reroll: a.get_bool("reroll", false)?,
            opp,
            safety_ms: a.get_u64("safety", 10)?,
            temperature: a.get_f64("temp", 0.0)? as f32,
            truth: a.get_bool("truth", false)?,
            policy_only: a.get_bool("policy", false)?,
            seed: a.seed()?,
            time_cap: a.get_bool("timecap", false)?,
        })
    }
}

/// Loaded networks by path (one copy per process).
///
/// The file is parsed *outside* the cache lock, and a panic while parsing is turned into an
/// error: a corrupt model must not poison the process-wide cache, which used to make every
/// later `builtin:az` in an arena or campaign process fail, valid models included (review
/// finding, `tests/review_sys_poison.rs`).
pub fn load_cached(path: &str) -> Result<Arc<Net>, String> {
    static NETS: OnceLock<Mutex<HashMap<String, Arc<Net>>>> = OnceLock::new();
    let nets = NETS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(n) = nets.lock().unwrap_or_else(|e| e.into_inner()).get(path) {
        return Ok(n.clone());
    }
    let loaded = std::panic::catch_unwind(|| Net::load(Path::new(path)))
        .unwrap_or_else(|_| Err(format!("{path}: the model loader panicked (corrupt file?)")));
    let net = Arc::new(loaded?);
    // Two threads may load the same file at once; the first insert wins.
    let mut guard = nets.lock().unwrap_or_else(|e| e.into_inner());
    Ok(guard.entry(path.to_string()).or_insert(net).clone())
}

pub struct AzBot {
    params: AzParams,
    ev: Option<NetEvaluator>,
    search: Search,
    tracker: Option<Tracker>,
    last_sent: Option<u8>,
    rng: Rng64,
    note: String,
    error: Option<String>,
    /// Moves decided so far, moves that drained a backlog, and (with `sims > 0` and
    /// `timecap=1`) moves the time cap cut short of `sims` simulations.
    moves: u64,
    drains: u64,
    truncated: u64,
}

impl AzBot {
    pub fn new(params: AzParams) -> AzBot {
        let cfg = SearchConfig {
            sims: params.sims,
            time: None,
            c_puct: params.c_puct,
            fpu: params.fpu,
            fpu_visits: params.fpu_visits,
            dirichlet_alpha: 0.0,
            dirichlet_frac: 0.0,
            max_depth: params.max_depth,
            points_w: params.points_w,
            place_w: params.place_w,
            prior_temp: params.prior_temp,
            reroll: params.reroll,
        };
        let seed = params.seed;
        AzBot {
            params,
            ev: None,
            search: Search::new(cfg, seed),
            tracker: None,
            last_sent: None,
            rng: Rng64::new(seed ^ 0xa2),
            note: String::new(),
            error: None,
            moves: 0,
            drains: 0,
            truncated: 0,
        }
    }

    fn decide(&mut self, root: &Game, me: usize, started: Instant, budget: Duration) -> Option<u8> {
        let ev = self.ev.as_mut()?;
        self.moves += 1;
        // Backlog (module docs): our own queue is not empty, so whatever we send now would be
        // applied a tick late, after the queued command. Send nothing and let it drain.
        let queue = &root.animals[me].queue;
        if let Some(back) = queue.back() {
            self.drains += 1;
            let a = if back.action == zooscape::engine::game::action::USE_ITEM { crate::features::USE } else { (back.action as usize).saturating_sub(1).min(3) };
            self.note = format!("az {}(keep) drain q={} sims=0 drains={} {:.1}ms", ACTION_NAMES[a], queue.len(), self.drains, started.elapsed().as_secs_f64() * 1000.0);
            return None;
        }
        if self.params.policy_only {
            let legal = legal_mask(root, me);
            let out = ev.forward(root, &[me])[0];
            let pri = out.priors(legal);
            let a = (0..pri.len()).filter(|&k| legal & (1 << k) != 0).max_by(|&x, &y| pri[x].total_cmp(&pri[y])).unwrap_or(0);
            let cmd = command_for(root, me, a);
            self.note = format!("az-policy {} p{:.2} v{:+.2} {}us", ACTION_NAMES[a], pri[a], out.utility(), started.elapsed().as_micros());
            return cmd;
        }
        let fixed = self.params.sims > 0;
        let limit = budget.min(Duration::from_millis(self.params.ms)).saturating_sub(Duration::from_millis(self.params.safety_ms));
        // Fixed work (`sims > 0`) ignores the clock unless `timecap=1` (module docs).
        self.search.config.time = if fixed && !self.params.time_cap { None } else { Some(limit.saturating_sub(started.elapsed())) };
        self.search.config.sims = self.params.sims;
        let searchers: Vec<usize> = match self.params.opp {
            OppModel::Decoupled => (0..root.animals.len()).collect(),
            OppModel::Greedy => vec![me],
        };
        let res = self.search.run(root, &searchers, ev, false);
        if fixed && res.sims < self.params.sims {
            self.truncated += 1;
        }
        let r = res.root(me)?;
        let a = r.sample(self.params.temperature, &mut self.rng);
        let cmd = command_for(root, me, a);
        let mut top: Vec<usize> = (0..ACTION_NAMES.len()).filter(|&k| r.legal & (1 << k) != 0).collect();
        top.sort_by(|&x, &y| r.visits[y].cmp(&r.visits[x]));
        let acts: Vec<String> = top.iter().take(3).map(|&k| format!("{}:{}/{:+.2}/p{:.2}", ACTION_NAMES[k], r.visits[k], r.q[k], r.prior[k])).collect();
        self.note = format!(
            "az {}{} v{:+.2} r{:+.2} sims={} d{:.1}/{} {} {:.1}ms{}",
            ACTION_NAMES[a],
            if cmd.is_none() { "(keep)" } else { "" },
            r.value,
            r.ret,
            res.sims,
            res.mean_depth,
            res.max_depth,
            acts.join(" "),
            started.elapsed().as_secs_f64() * 1000.0,
            if self.truncated > 0 { format!(" trunc={}", self.truncated) } else { String::new() }
        );
        cmd
    }

    /// `(moves, drained backlogs, moves cut short by timecap)` so far.
    pub fn counters(&self) -> (u64, u64, u64) {
        (self.moves, self.drains, self.truncated)
    }
}

impl Bot for AzBot {
    fn name(&self) -> String {
        "az".into()
    }

    fn init(&mut self, ctx: &BotContext) {
        self.tracker = Some(Tracker::new(ctx));
        self.last_sent = None;
        match load_cached(&self.params.model) {
            Ok(net) => {
                let mut ev = NetEvaluator::new(net);
                // Warm-up: allocate the workspaces, touch the weights, run a short search.
                let game = Game::new(&ctx.settings, 12345);
                let mut warm = Search::new(SearchConfig { sims: 16, ..self.search.config.clone() }, 1);
                let all: Vec<usize> = (0..game.animals.len()).collect();
                warm.run(&game, &all, &mut ev, false);
                self.ev = Some(ev);
            }
            Err(e) => {
                self.error = Some(format!("az: cannot load model {}: {e}", self.params.model));
                eprintln!("{}", self.error.as_ref().unwrap());
            }
        }
    }

    fn act(&mut self, obs: &Observation, budget: Duration) -> Option<u8> {
        let started = Instant::now();
        let tracker = self.tracker.as_mut()?;
        tracker.update(obs, self.last_sent);
        let root = tracker.root();
        let me = tracker.me();
        let cmd = self.decide(&root, me, started, budget);
        self.last_sent = cmd;
        cmd
    }

    fn act_with_truth(&mut self, obs: &Observation, truth: &Game, budget: Duration) -> Option<u8> {
        if !self.params.truth {
            return self.act(obs, budget);
        }
        let started = Instant::now();
        let tracker = self.tracker.as_mut()?;
        tracker.update(obs, self.last_sent);
        let me = tracker.me();
        let mut root = truth.clone();
        root.rng = DotNetRandom::new(self.rng.next_u64() as i32);
        let cmd = self.decide(&root, me, started, budget);
        self.last_sent = cmd;
        cmd
    }

    fn note(&self) -> Option<String> {
        if self.note.is_empty() {
            None
        } else {
            Some(self.note.clone())
        }
    }

    fn failure(&self) -> Option<String> {
        self.error.clone()
    }
}
