//! Belief over the engine's `PelletsToRespawn`.
//!
//! A pellet eaten in tick `t` is scheduled for tick `t + d`, `d = (int)N(100, 10)` clamped to
//! `[50, 150]` (competition settings), drawn from the unknowable RNG. In that tick it comes back
//! if its cell is `Empty` and no animal stands on it, else the entry is dropped for good. Every
//! tick in which the pellet does not appear rules out "scheduled for this tick", unless the
//! respawn would have been blocked then; the posterior over the scheduled tick is kept per
//! entry as a weight vector over absolute ticks.

use crate::dist::{IntervalDist, SplitMix};

#[derive(Clone, Debug)]
pub struct Eaten {
    /// Cell index (`y * width + x`).
    pub cell: u32,
    /// Absolute tick of `w[0]`.
    pub lo: i32,
    /// Unnormalised weight of "scheduled for tick `lo + k`".
    pub w: Vec<f32>,
    /// The tick the pellet was eaten in is known exactly.
    pub exact: bool,
}

impl Eaten {
    /// Eaten in tick `tick`.
    pub fn exact(cell: u32, tick: i32, prior: &IntervalDist) -> Eaten {
        Eaten {
            cell,
            lo: tick.wrapping_add(prior.lo),
            w: prior.p.iter().map(|&p| p as f32).collect(),
            exact: true,
        }
    }

    /// Eaten in an unknown tick of `eaten_lo..=eaten_hi` (all equally likely): the prior
    /// convolved with a uniform eating tick (prefix sums, linear time).
    pub fn uncertain(cell: u32, eaten_lo: i32, eaten_hi: i32, prior: &IntervalDist) -> Eaten {
        let eaten_hi = eaten_hi.max(eaten_lo);
        let span = (eaten_hi as i64 - eaten_lo as i64 + 1).clamp(1, 1 << 16) as usize;
        let lo = eaten_lo.wrapping_add(prior.lo);
        let n = prior.p.len();
        // prefix[k] = p[0] + ... + p[k - 1]
        let mut prefix = Vec::with_capacity(n + 1);
        prefix.push(0.0f64);
        for &p in &prior.p {
            prefix.push(prefix.last().copied().unwrap_or(0.0) + p);
        }
        let mass = |k: i64| prefix[k.clamp(0, n as i64) as usize];
        let len = span + n - 1;
        let w = (0..len as i64)
            .map(|k| ((mass(k + 1) - mass(k + 1 - span as i64)) / span as f64) as f32)
            .collect();
        Eaten { cell, lo, w, exact: span == 1 }
    }

    /// Last tick the respawn can be scheduled for.
    pub fn hi(&self) -> i32 {
        self.lo + self.w.len() as i32 - 1
    }

    /// The pellet did not appear in tick `tick`; `blocked`: a respawn scheduled for `tick`
    /// would have been dropped (cell not empty or an animal on it).
    pub fn observe_absent(&mut self, tick: i32, blocked: bool) {
        if blocked {
            return;
        }
        let k = tick as i64 - self.lo as i64;
        if k >= 0 && (k as usize) < self.w.len() {
            self.w[k as usize] = 0.0;
        }
    }

    fn masses(&self, now: i32) -> (f64, f64) {
        let mut past = 0.0f64;
        let mut future = 0.0f64;
        for (k, &w) in self.w.iter().enumerate() {
            if self.lo + k as i32 > now {
                future += w as f64;
            } else {
                past += w as f64;
            }
        }
        (past, future)
    }

    /// Probability that the entry is still waiting after tick `now`.
    pub fn alive(&self, now: i32) -> f64 {
        let (past, future) = self.masses(now);
        if past + future <= 0.0 {
            0.0
        } else {
            future / (past + future)
        }
    }

    /// No future tick is possible any more.
    pub fn expired(&self, now: i32) -> bool {
        self.hi() <= now || self.masses(now).1 <= 0.0
    }

    /// Median of the scheduled tick given that it is after `now`.
    pub fn median_future(&self, now: i32) -> Option<i32> {
        let (_, future) = self.masses(now);
        if future <= 0.0 {
            return None;
        }
        let mut acc = 0.0f64;
        for (k, &w) in self.w.iter().enumerate() {
            let tick = self.lo + k as i32;
            if tick <= now {
                continue;
            }
            acc += w as f64;
            if acc >= 0.5 * future {
                return Some(tick);
            }
        }
        Some(self.hi())
    }

    /// Mean of the scheduled tick given that it is after `now`.
    pub fn mean_future(&self, now: i32) -> Option<f64> {
        let mut total = 0.0f64;
        let mut acc = 0.0f64;
        for (k, &w) in self.w.iter().enumerate() {
            let tick = self.lo + k as i32;
            if tick > now {
                total += w as f64;
                acc += w as f64 * tick as f64;
            }
        }
        (total > 0.0).then(|| acc / total)
    }

    /// A draw from the posterior: `Some(tick)` if still waiting, `None` if it was dropped.
    pub fn sample(&self, now: i32, rng: &mut SplitMix) -> Option<i32> {
        let weights: Vec<f64> = self.w.iter().map(|&w| w as f64).collect();
        let k = rng.weighted(&weights);
        let tick = self.lo + k as i32;
        (tick > now).then_some(tick)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::settings::SpawnIntervals;
    use crate::dist::Rounding;

    #[test]
    fn uncertain_is_the_convolution() {
        let prior = IntervalDist::new(&SpawnIntervals::new(100, 10.0, 50, 150), Rounding::Truncate);
        let e = Eaten::uncertain(3, 20, 26, &prior);
        assert_eq!((e.lo, e.hi()), (70, 176));
        for k in 0..e.w.len() {
            let mut expect = 0.0;
            for d in 0..7usize {
                if k >= d && k - d < prior.p.len() {
                    expect += prior.p[k - d] / 7.0;
                }
            }
            assert!((e.w[k] as f64 - expect).abs() < 1e-6, "{k}");
        }
        let one = Eaten::uncertain(3, 20, 20, &prior);
        assert!(one.exact);
        assert_eq!(one.lo, Eaten::exact(3, 20, &prior).lo);
    }

    #[test]
    fn absent_ticks_shift_the_posterior() {
        let prior = IntervalDist::new(&SpawnIntervals::new(100, 10.0, 50, 150), Rounding::Truncate);
        let mut e = Eaten::exact(7, 10, &prior);
        assert_eq!((e.lo, e.hi()), (60, 160));
        assert!((e.alive(59) - 1.0).abs() < 1e-9);
        let m0 = e.median_future(10).unwrap();
        assert!((108..=110).contains(&m0), "{m0}");
        for t in 60..=115 {
            e.observe_absent(t, false);
        }
        assert!((e.alive(115) - 1.0).abs() < 1e-9);
        assert!(e.median_future(115).unwrap() > 115);
        // A blocked tick keeps "it was scheduled then (and dropped)" possible.
        e.observe_absent(116, true);
        assert!(e.alive(116) < 1.0);
        for t in 117..=160 {
            e.observe_absent(t, false);
        }
        assert!(e.expired(160));
    }
}
