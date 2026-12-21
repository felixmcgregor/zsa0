//! Discrete distributions of the engine's random intervals and the forward filters the tracker
//! runs over its hidden countdowns (power-up, obstacle and zookeeper spawn timers).

use zooscape::engine::csharp::{double_to_int, math_max, math_min, math_round};
use zooscape::engine::settings::SpawnIntervals;

/// How the engine turns `NormalNextDouble(...)` into ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// `(int)value`: pellet respawn delay, zookeeper spawn interval.
    Truncate,
    /// `(int)Math.Round(value)` (banker's): power-up and obstacle spawn intervals.
    Bankers,
}

/// The distribution of one engine interval draw: `P(value == lo + k) = p[k]`.
///
/// Every possible value `v` of the engine's transform (`Math.Max(Math.Min(mean + sd * z, max),
/// min)`, then truncation or banker's rounding) gets the normal mass of the `z` interval that
/// maps to it, including the clamped tails, integrated numerically per value. The Box-Muller
/// draw is treated as an exact normal (its real tails end near 6.5 sd).
#[derive(Clone, Debug)]
pub struct IntervalDist {
    pub lo: i32,
    pub p: Vec<f64>,
}

/// Standard normal probability of `[za, zb]` (composite Simpson rule on the density; the
/// intervals used here are short or far in a tail, where this is accurate to ~1e-12).
fn normal_mass(za: f64, zb: f64) -> f64 {
    const Z_MAX: f64 = 12.0;
    const N: usize = 64;
    let (a, b) = (za.max(-Z_MAX), zb.min(Z_MAX));
    if !(b > a) {
        return 0.0;
    }
    let h = (b - a) / N as f64;
    let f = |z: f64| (-0.5 * z * z).exp();
    let mut sum = f(a) + f(b);
    for k in 1..N {
        sum += if k % 2 == 1 { 4.0 } else { 2.0 } * f(a + k as f64 * h);
    }
    sum * h / 3.0 / (2.0 * std::f64::consts::PI).sqrt()
}

impl IntervalDist {
    pub fn new(iv: &SpawnIntervals, rounding: Rounding) -> IntervalDist {
        let transform = |z: f64| -> i32 {
            let raw = iv.mean as f64 + iv.std_dev * z;
            let clamped = math_max(math_min(raw, iv.max as f64), iv.min as f64);
            match rounding {
                Rounding::Truncate => double_to_int(clamped),
                Rounding::Bankers => double_to_int(math_round(clamped)),
            }
        };
        let point = || IntervalDist { lo: transform(0.0), p: vec![1.0] };
        if !(iv.std_dev.is_finite() && iv.std_dev > 0.0) || iv.min > iv.max {
            return point();
        }
        let (mean, sd) = (iv.mean as f64, iv.std_dev);
        let (min, max) = (iv.min as f64, iv.max as f64);
        let last = (iv.max as i64).min(iv.min as i64 + (1 << 20)) as i32;
        let mut p = Vec::with_capacity((last as i64 - iv.min as i64 + 1) as usize);
        for v in iv.min..=last {
            let k = v as f64;
            // The clamped value that becomes `v`.
            let (mut a, mut b) = match rounding {
                Rounding::Truncate if v > 0 => (k, k + 1.0),
                Rounding::Truncate if v == 0 => (-1.0, 1.0),
                Rounding::Truncate => (k - 1.0, k),
                Rounding::Bankers => (k - 0.5, k + 0.5),
            };
            // Raw values beyond the bounds are clamped onto them.
            if a <= min {
                a = f64::NEG_INFINITY;
            }
            if b > max {
                b = f64::INFINITY;
            }
            p.push(normal_mass((a - mean) / sd, (b - mean) / sd));
        }
        let Some(first) = p.iter().position(|&x| x > 0.0) else {
            return point();
        };
        let end = p.iter().rposition(|&x| x > 0.0).map_or(p.len(), |k| k + 1);
        let mut p = p[first..end].to_vec();
        let total: f64 = p.iter().sum();
        for x in &mut p {
            *x /= total;
        }
        IntervalDist { lo: iv.min + first as i32, p }
    }

    pub fn hi(&self) -> i32 {
        self.lo + self.p.len() as i32 - 1
    }

    pub fn prob(&self, value: i32) -> f64 {
        let k = value as i64 - self.lo as i64;
        if k < 0 || k >= self.p.len() as i64 {
            0.0
        } else {
            self.p[k as usize]
        }
    }

    pub fn mean(&self) -> f64 {
        self.p
            .iter()
            .enumerate()
            .map(|(k, &w)| (self.lo as f64 + k as f64) * w)
            .sum()
    }
}

/// splitmix64; the tracker's own randomness (sampling hypotheses, seeding fresh engine RNGs).
#[derive(Clone, Debug)]
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn new(seed: u64) -> SplitMix {
        SplitMix(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    pub fn range(&mut self, low: i64, high_exclusive: i64) -> i64 {
        if high_exclusive <= low {
            return low;
        }
        low + self.below((high_exclusive - low) as u64) as i64
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }

    /// Index drawn proportionally to `weights` (uniform if they are all zero).
    pub fn weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().filter(|w| w.is_finite() && **w > 0.0).sum();
        if weights.is_empty() {
            return 0;
        }
        if total <= 0.0 {
            return self.below(weights.len() as u64) as usize;
        }
        let mut u = self.unit() * total;
        for (k, &w) in weights.iter().enumerate() {
            if w.is_finite() && w > 0.0 {
                if u < w {
                    return k;
                }
                u -= w;
            }
        }
        weights.len() - 1
    }
}

/// Belief over one of `GameStateService`'s private countdowns: `p[r]` is the probability that
/// the field holds `r` right after the latest observed tick (`r >= 1`; index 0 is unused).
///
/// Engine semantics (`ProcessPowerUpSpawning` and friends): every tick the field is decremented;
/// if it is still positive nothing happens, otherwise an attempt is made and the field is
/// redrawn from the interval distribution, whether or not the attempt succeeded.
#[derive(Clone, Debug)]
pub struct TimerBelief {
    pub p: Vec<f64>,
    pub prior: IntervalDist,
}

impl TimerBelief {
    /// The countdown right after it was (re)drawn.
    pub fn fresh(prior: &IntervalDist) -> TimerBelief {
        let mut t = TimerBelief { p: vec![0.0; prior.hi().max(1) as usize + 2], prior: prior.clone() };
        t.reset();
        t
    }

    /// Unknown phase: the stationary distribution of the renewal process,
    /// `P(r) ~ P(interval >= r)`.
    pub fn stationary(prior: &IntervalDist) -> TimerBelief {
        let mut t = TimerBelief::fresh(prior);
        let len = t.p.len();
        let mut survival = vec![0.0; len];
        for (r, slot) in survival.iter_mut().enumerate().skip(1) {
            *slot = (r as i32..=prior.hi()).map(|v| prior.prob(v)).sum();
        }
        let total: f64 = survival.iter().sum();
        if total > 0.0 {
            for (r, slot) in t.p.iter_mut().enumerate() {
                *slot = survival[r] / total;
            }
        }
        t
    }

    fn reset(&mut self) {
        for x in &mut self.p {
            *x = 0.0;
        }
        for (k, &w) in self.prior.p.iter().enumerate() {
            let value = (self.prior.lo + k as i32).max(1) as usize;
            if value < self.p.len() {
                self.p[value] += w;
            } else if let Some(last) = self.p.last_mut() {
                *last += w;
            }
        }
    }

    /// Probability that the next tick makes an attempt.
    pub fn attempt_prob(&self) -> f64 {
        self.p.get(1).copied().unwrap_or(0.0)
    }

    /// One engine tick. `observed`: `Some(true)` an attempt visibly succeeded in this tick,
    /// `Some(false)` nothing was seen, `None` attempts are invisible (obstacles). `fail_prob`:
    /// probability that an attempt in this tick fails without a visible effect.
    /// Returns `false` if the observation was impossible under the belief (it is then reset).
    pub fn step(&mut self, observed: Option<bool>, fail_prob: f64) -> bool {
        let attempt = self.attempt_prob();
        let len = self.p.len();
        for r in 1..len - 1 {
            self.p[r] = self.p[r + 1];
        }
        self.p[len - 1] = 0.0;
        self.p[0] = 0.0;
        match observed {
            Some(true) => {
                self.reset();
                attempt > 0.0
            }
            Some(false) => {
                let carried = attempt * fail_prob.clamp(0.0, 1.0);
                if carried > 0.0 {
                    let fresh = TimerBelief::fresh(&self.prior);
                    for (slot, f) in self.p.iter_mut().zip(fresh.p.iter()) {
                        *slot += carried * f;
                    }
                }
                self.normalize()
            }
            None => {
                if attempt > 0.0 {
                    let fresh = TimerBelief::fresh(&self.prior);
                    for (slot, f) in self.p.iter_mut().zip(fresh.p.iter()) {
                        *slot += attempt * f;
                    }
                }
                self.normalize()
            }
        }
    }

    fn normalize(&mut self) -> bool {
        let total: f64 = self.p.iter().sum();
        if total > 0.0 && total.is_finite() {
            for x in &mut self.p {
                *x /= total;
            }
            true
        } else {
            self.reset();
            false
        }
    }

    pub fn median(&self) -> i32 {
        let mut acc = 0.0;
        for (r, &w) in self.p.iter().enumerate() {
            acc += w;
            if acc >= 0.5 {
                return (r as i32).max(1);
            }
        }
        (self.p.len() as i32 - 1).max(1)
    }

    pub fn mean(&self) -> f64 {
        self.p.iter().enumerate().map(|(r, &w)| r as f64 * w).sum()
    }

    pub fn sample(&self, rng: &mut SplitMix) -> i32 {
        (rng.weighted(&self.p) as i32).max(1)
    }

    /// Smallest and largest value with probability above `eps`.
    pub fn support(&self, eps: f64) -> (i32, i32) {
        let lo = self.p.iter().position(|&w| w > eps).unwrap_or(1) as i32;
        let hi = self.p.iter().rposition(|&w| w > eps).unwrap_or(1) as i32;
        (lo.max(1), hi.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn competition_intervals() {
        let respawn = IntervalDist::new(&SpawnIntervals::new(100, 10.0, 50, 150), Rounding::Truncate);
        assert_eq!(respawn.lo, 50);
        assert_eq!(respawn.hi(), 150);
        assert!((respawn.p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        // (int)N(100,10): mean 99.5
        assert!((respawn.mean() - 99.5).abs() < 0.02, "{}", respawn.mean());
        let power = IntervalDist::new(&SpawnIntervals::new(50, 7.5, 25, 75), Rounding::Bankers);
        assert_eq!(power.lo, 25);
        assert_eq!(power.hi(), 75);
        assert!((power.mean() - 50.0).abs() < 0.02, "{}", power.mean());
        let zk = IntervalDist::new(&SpawnIntervals::new(250, 5.0, 225, 275), Rounding::Truncate);
        assert_eq!((zk.lo, zk.hi()), (225, 275));
        let point = IntervalDist::new(&SpawnIntervals::new(7, 0.0, 1, 9), Rounding::Truncate);
        assert_eq!((point.lo, point.p.len()), (7, 1));
    }

    /// Per-value integration agrees with pushing a fine z grid through the engine transform.
    #[test]
    fn intervals_match_the_transform_on_a_grid() {
        for (iv, rounding) in [
            (SpawnIntervals::new(100, 10.0, 50, 150), Rounding::Truncate),
            (SpawnIntervals::new(50, 7.5, 25, 75), Rounding::Bankers),
            (SpawnIntervals::new(10, 3.0, 5, 15), Rounding::Bankers),
            (SpawnIntervals::new(3, 4.0, 0, 9), Rounding::Truncate),
        ] {
            let d = IntervalDist::new(&iv, rounding);
            let transform = |z: f64| -> i32 {
                let raw = iv.mean as f64 + iv.std_dev * z;
                let c = math_max(math_min(raw, iv.max as f64), iv.min as f64);
                match rounding {
                    Rounding::Truncate => double_to_int(c),
                    Rounding::Bankers => double_to_int(math_round(c)),
                }
            };
            const STEPS: usize = 400_000;
            let dz = 18.0 / STEPS as f64;
            let mut grid = vec![0.0f64; d.p.len()];
            for k in 0..STEPS {
                let z = -9.0 + (k as f64 + 0.5) * dz;
                let v = transform(z);
                let w = (-0.5 * z * z).exp() * dz / (2.0 * std::f64::consts::PI).sqrt();
                grid[(v - d.lo) as usize] += w;
            }
            for (k, (&a, &b)) in d.p.iter().zip(&grid).enumerate() {
                assert!((a - b).abs() < 2e-5, "{iv:?} value {}: {a} vs grid {b}", d.lo + k as i32);
            }
        }
    }

    #[test]
    fn timer_filter_conditions_on_spawns() {
        let prior = IntervalDist::new(&SpawnIntervals::new(10, 0.0, 1, 20), Rounding::Bankers);
        let mut t = TimerBelief::fresh(&prior);
        assert_eq!(t.median(), 10);
        for _ in 0..9 {
            assert!(t.step(Some(false), 0.0));
        }
        assert_eq!(t.median(), 1);
        assert!((t.attempt_prob() - 1.0).abs() < 1e-12);
        assert!(t.step(Some(true), 0.0));
        assert_eq!(t.median(), 10);
        // An invisible failure keeps the attempt mass alive.
        for _ in 0..9 {
            t.step(Some(false), 0.5);
        }
        assert!(t.step(Some(false), 0.5));
        assert_eq!(t.median(), 10);
    }
}
