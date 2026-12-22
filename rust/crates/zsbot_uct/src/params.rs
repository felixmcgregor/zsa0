//! Tunable parameters of the UCT bot, read from the bot spec (`uct:key=value,...`).

use zsbots::bots::BotArgs;

#[derive(Clone, Debug)]
pub struct Params {
    /// Fixed work: MCTS iterations per move (overrides the wall-clock budget).
    pub iters: Option<u32>,
    /// Wall-clock budget per move in ms (default: the budget the driver passes, 150 ms).
    pub ms: Option<f64>,
    /// Safety margin subtracted from the wall-clock budget (ms).
    pub margin_ms: f64,
    /// Determinized roots (`Tracker::sample_root`) per move.
    pub roots: usize,
    /// Simulated ticks per iteration (tree + rollout), then the leaf potential.
    pub horizon: u32,
    /// UCB exploration constant, in points (at least; see `explore_rel`).
    pub explore: f64,
    /// Exploration grows to `explore_rel * std(root returns)` when returns spread widely.
    pub explore_rel: f64,
    /// Every root action gets at least `root_min * sqrt(N)` visits.
    pub root_min: f64,
    /// Tree reuse between moves: decay of the kept subtree's statistics (0 = off, the
    /// default: with reuse the stale visit counts decided too many moves, see the crate docs).
    pub reuse: f64,
    /// Search from the true engine state in `act_with_truth` (diagnostic only).
    pub truth: bool,
    pub seed: u64,
    /// Extra penalty per capture on top of the 10% score loss (points).
    pub cap_pen: f64,
    /// Leaf value of the streak multiplier: `k_streak * (multiplier - 1)`.
    pub k_streak: f64,
    /// Leaf value per pellet in the 7x7 box around the animal.
    pub k_dens: f64,
    /// Leaf cost per move of distance to the nearest food.
    pub k_food: f64,
    /// Standing still is an option only with a zookeeper within this Manhattan distance.
    pub stay_zk: i32,
    /// Held Scavenger at the leaf: at least `scav_here` times its use value right there
    /// (0 = only the constant `powerup_value`).
    pub scav_here: f64,
    /// Held Scavenger: fraction of the best reachable box value that holding it is worth.
    pub scav_frac: f64,
    /// Search radius (moves) for the best Scavenger box from the root position.
    pub scav_radius: u16,
    /// Per-tick discount of power-up values: a power-up still on the map at the leaf counts
    /// `race_gamma^(depth + our distance)`, one we picked up in the simulation
    /// `race_gamma^(pickup tick)` (so picking it up now beats picking it up later, which the
    /// rollouts would do anyway).
    pub race_gamma: f64,
    /// Temperature (moves) of the race win probability `sigmoid((lead - 0.5) / race_temp)`.
    pub race_temp: f64,
    /// Smallest root race value (points) for which our rollouts run for the power-up.
    pub race_min: f64,
    /// Probability that a rollout step follows the race target.
    pub race_follow: f64,
    /// Value of a held / won Big Moose Juice and Chameleon Cloak (points); the cloak also gets
    /// `cloak_frac * score`.
    pub bmj_value: f64,
    pub cloak_value: f64,
    pub cloak_frac: f64,
    /// Leaf danger: a zookeeper targeting us at Manhattan distance 1 / 2 costs this fraction
    /// of a capture.
    pub danger1: f64,
    pub danger2: f64,
    /// Opponent model: noise of the greedy fallback policy.
    pub opp_noise: f64,
    /// Opponent model: opponents race for the nearest power pellet / Scavenger / Big Moose
    /// Juice when no other animal is clearly nearer.
    pub opp_race: bool,
    /// Discount a power-up we pick up in the simulation by the chance of really winning the
    /// race to it (`p_win(opponent distance - pickup tick)`).
    pub pickup_race: bool,
    /// Rollout policy: random noise added to move scores.
    pub roll_noise: f64,
    /// Send nothing (and do not search) while a command of ours is still queued, so that a
    /// late command delays one tick instead of every later one.
    pub drain: bool,
    /// Item-slot policy: the slot is a resource. Rollouts do not seek cloaks while a spawn is
    /// due, a held cloak / juice does not hide the Scavengers on the map from the leaf value or
    /// the race choice, and a held cloak is used at the first free moment (we go straight on
    /// anyway, which `UseItem` does too) when a Scavenger is up and reachable or a spawn is due.
    pub slot: bool,
    /// "A spawn is due": the tracker's median spawn time is at most this many ticks away.
    pub slot_due: i32,
    /// Weight of the next-spawn territory term ([`crate::territory`]; 0 = off).
    pub terr: f64,
    /// All-pairs rows computed per move until the table is complete (`terr` only).
    pub ap_rows: usize,
    /// Held Scavenger valued by where we are: the best box from here, discounted by this much
    /// per move of distance (0 = off: the best box within `scav_radius` of the root).
    pub scav_decay: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            iters: None,
            ms: None,
            margin_ms: 12.0,
            roots: 8,
            horizon: 20,
            explore: 1500.0,
            explore_rel: 0.7,
            root_min: 1.0,
            reuse: 0.0,
            truth: false,
            seed: 1,
            cap_pen: 1500.0,
            k_streak: 120.0,
            k_dens: 15.0,
            k_food: 120.0,
            stay_zk: 4,
            scav_here: 0.0,
            scav_frac: 0.7,
            scav_radius: 20,
            race_gamma: 0.98,
            race_temp: 1.0,
            race_min: 1500.0,
            race_follow: 0.9,
            bmj_value: 1500.0,
            cloak_value: 800.0,
            cloak_frac: 0.005,
            danger1: 0.5,
            danger2: 0.15,
            opp_noise: 0.0,
            opp_race: true,
            pickup_race: true,
            roll_noise: 0.9,
            drain: false,
            slot: false,
            slot_due: 15,
            terr: 0.0,
            ap_rows: 100,
            scav_decay: 0.0,
        }
    }
}

pub const KEYS: &[&str] = &[
    "iters",
    "ms",
    "margin_ms",
    "roots",
    "horizon",
    "explore",
    "explore_rel",
    "root_min",
    "truth",
    "reuse",
    "cap_pen",
    "k_streak",
    "k_dens",
    "k_food",
    "stay_zk",
    "scav_here",
    "scav_frac",
    "scav_radius",
    "race_gamma",
    "race_temp",
    "race_min",
    "race_follow",
    "bmj_value",
    "cloak_value",
    "cloak_frac",
    "danger1",
    "danger2",
    "opp_noise",
    "opp_race",
    "pickup_race",
    "roll_noise",
    "drain",
    "slot",
    "slot_due",
    "terr",
    "ap_rows",
    "scav_decay",
];

impl Params {
    pub fn from_args(a: &BotArgs) -> Result<Params, String> {
        a.only(KEYS)?;
        let d = Params::default();
        let iters = match a.get_u64("iters", 0)? {
            0 => None,
            n => Some(n as u32),
        };
        let ms = match a.get_f64("ms", 0.0)? {
            x if x > 0.0 => Some(x),
            _ => None,
        };
        let p = Params {
            iters,
            ms,
            margin_ms: a.get_f64("margin_ms", d.margin_ms)?,
            roots: a.get_u64("roots", d.roots as u64)?.max(1) as usize,
            horizon: a.get_u64("horizon", d.horizon as u64)?.max(1) as u32,
            explore: a.get_f64("explore", d.explore)?,
            explore_rel: a.get_f64("explore_rel", d.explore_rel)?,
            root_min: a.get_f64("root_min", d.root_min)?,
            truth: a.get_bool("truth", d.truth)?,
            reuse: a.get_f64("reuse", d.reuse)?,
            seed: a.seed()?,
            cap_pen: a.get_f64("cap_pen", d.cap_pen)?,
            k_streak: a.get_f64("k_streak", d.k_streak)?,
            k_dens: a.get_f64("k_dens", d.k_dens)?,
            k_food: a.get_f64("k_food", d.k_food)?,
            stay_zk: a.get_i64("stay_zk", d.stay_zk as i64)? as i32,
            scav_here: a.get_f64("scav_here", d.scav_here)?,
            scav_frac: a.get_f64("scav_frac", d.scav_frac)?,
            scav_radius: a.get_u64("scav_radius", d.scav_radius as u64)?.min(1000) as u16,
            race_gamma: a.get_f64("race_gamma", d.race_gamma)?,
            race_temp: a.get_f64("race_temp", d.race_temp)?.max(0.05),
            race_min: a.get_f64("race_min", d.race_min)?,
            race_follow: a.get_f64("race_follow", d.race_follow)?,
            bmj_value: a.get_f64("bmj_value", d.bmj_value)?,
            cloak_value: a.get_f64("cloak_value", d.cloak_value)?,
            cloak_frac: a.get_f64("cloak_frac", d.cloak_frac)?,
            danger1: a.get_f64("danger1", d.danger1)?,
            danger2: a.get_f64("danger2", d.danger2)?,
            opp_noise: a.get_f64("opp_noise", d.opp_noise)?,
            opp_race: a.get_bool("opp_race", d.opp_race)?,
            pickup_race: a.get_bool("pickup_race", d.pickup_race)?,
            roll_noise: a.get_f64("roll_noise", d.roll_noise)?,
            drain: a.get_bool("drain", d.drain)?,
            slot: a.get_bool("slot", d.slot)?,
            slot_due: a.get_i64("slot_due", d.slot_due as i64)? as i32,
            terr: a.get_f64("terr", d.terr)?,
            ap_rows: a.get_u64("ap_rows", d.ap_rows as u64)? as usize,
            scav_decay: a.get_f64("scav_decay", d.scav_decay)?.clamp(0.0, 0.9999),
        };
        Ok(p)
    }
}
