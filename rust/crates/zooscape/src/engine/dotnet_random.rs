//! Bit-exact port of .NET 8 `System.Random` **constructed with a seed** (`new Random(seed)`).
//!
//! A seeded `System.Random` does not use the modern xoshiro generator; for backwards
//! compatibility it uses `Random.Net5CompatSeedImpl`, a thin wrapper around the legacy
//! `CompatPrng` (Knuth's subtractive generator with the historical off-by-one quirks). The
//! engine's `GlobalSeededRandomizer` and the map generator both use it, so every number here has
//! to match exactly.
//!
//! Verified against the real runtime by `tests/primitives_rng.rs` (golden vectors).

/// `new System.Random(seed)`.
///
/// 240 bytes, no heap; cloning is a plain memcpy (search clones game states constantly).
#[derive(Clone, Debug)]
pub struct DotNetRandom {
    calls: u64,
    /// `CompatPrng._seedArray`; index 0 is never read after seeding (Knuth's 1-based table).
    seed_array: [i32; 56],
    inext: u8,
    inextp: u8,
}

impl DotNetRandom {
    /// `new Random(seed)` — `CompatPrng(int seed)`.
    pub fn new(seed: i32) -> Self {
        let mut seed_array = [0i32; 56];

        // Math.Abs(int.MinValue) would throw, so .NET special-cases it.
        let subtraction = if seed == i32::MIN {
            i32::MAX
        } else {
            seed.abs()
        };
        let mut mj = 161_803_398i32.wrapping_sub(subtraction);
        seed_array[55] = mj;
        let mut mk = 1i32;

        let mut ii = 0usize;
        for _ in 1..55 {
            ii += 21;
            if ii >= 55 {
                ii -= 55;
            }
            seed_array[ii] = mk;
            mk = mj.wrapping_sub(mk);
            if mk < 0 {
                mk = mk.wrapping_add(i32::MAX);
            }
            mj = seed_array[ii];
        }

        for _ in 1..5 {
            for i in 1..56 {
                let mut n = i + 30;
                if n >= 55 {
                    n -= 55;
                }
                seed_array[i] = seed_array[i].wrapping_sub(seed_array[1 + n]);
                if seed_array[i] < 0 {
                    seed_array[i] = seed_array[i].wrapping_add(i32::MAX);
                }
            }
        }

        DotNetRandom {
            calls: 0,
            seed_array,
            inext: 0,
            inextp: 21,
        }
    }

    /// `CompatPrng.InternalSample()`: a value in `[0, int.MaxValue)`.
    #[inline]
    fn internal_sample(&mut self) -> i32 {
        let mut loc_inext = self.inext as usize + 1;
        if loc_inext >= 56 {
            loc_inext = 1;
        }
        let mut loc_inextp = self.inextp as usize + 1;
        if loc_inextp >= 56 {
            loc_inextp = 1;
        }

        let mut ret = self.seed_array[loc_inext].wrapping_sub(self.seed_array[loc_inextp]);
        if ret == i32::MAX {
            ret -= 1;
        }
        if ret < 0 {
            ret = ret.wrapping_add(i32::MAX);
        }

        self.seed_array[loc_inext] = ret;
        self.inext = loc_inext as u8;
        self.inextp = loc_inextp as u8;
        ret
    }

    /// `CompatPrng.Sample()`: a double in `[0, 1)`.
    #[inline]
    fn sample(&mut self) -> f64 {
        self.internal_sample() as f64 * (1.0 / i32::MAX as f64)
    }

    /// `CompatPrng.GetSampleForLargeRange()`; consumes two internal samples.
    fn sample_for_large_range(&mut self) -> f64 {
        let mut result = self.internal_sample();
        if self.internal_sample() % 2 == 0 {
            result = -result;
        }
        let mut d = result as f64;
        d += (i32::MAX - 1) as f64;
        d /= (2u32 * i32::MAX as u32 - 1) as f64;
        d
    }

    /// `Random.Next()`: a value in `[0, int.MaxValue)`.
    // Named after the .NET method on purpose; this is not an iterator.
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn next(&mut self) -> i32 {
        self.calls += 1;
        self.internal_sample()
    }

    /// `Random.Next(maxValue)`: a value in `[0, max)` (`0` when `max == 0`).
    ///
    /// Panics if `max < 0` (.NET throws `ArgumentOutOfRangeException`).
    #[inline]
    pub fn next_max(&mut self, max: i32) -> i32 {
        assert!(
            max >= 0,
            "Random.Next(maxValue): maxValue must be non-negative"
        );
        self.calls += 1;
        (self.sample() * max as f64) as i32
    }

    /// `Random.Next(minValue, maxValue)`: a value in `[min, max)` (`min` when `min == max`).
    ///
    /// Ranges wider than `int.MaxValue` take .NET's "large range" path, which consumes two
    /// internal samples instead of one.
    ///
    /// Panics if `min > max` (.NET throws `ArgumentOutOfRangeException`).
    #[inline]
    pub fn next_range(&mut self, min: i32, max: i32) -> i32 {
        assert!(
            min <= max,
            "Random.Next(minValue, maxValue): minValue > maxValue"
        );
        self.calls += 1;
        let range = max as i64 - min as i64;
        if range <= i32::MAX as i64 {
            ((self.sample() * range as f64) as i32).wrapping_add(min)
        } else {
            ((self.sample_for_large_range() * range as f64) as i64 + min as i64) as i32
        }
    }

    /// `Random.NextDouble()`: a double in `[0, 1)`.
    #[inline]
    pub fn next_double(&mut self) -> f64 {
        self.calls += 1;
        self.sample()
    }

    /// Number of public calls made so far; each of [`next`](Self::next),
    /// [`next_max`](Self::next_max), [`next_range`](Self::next_range) and
    /// [`next_double`](Self::next_double) counts as one, whatever it consumes internally.
    #[inline]
    pub fn calls(&self) -> u64 {
        self.calls
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn struct_stays_small() {
        assert!(std::mem::size_of::<DotNetRandom>() <= 240);
    }

    #[test]
    fn counts_public_calls() {
        let mut rng = DotNetRandom::new(42);
        rng.next();
        rng.next_max(10);
        rng.next_range(i32::MIN, i32::MAX); // two internal samples, still one call
        rng.next_double();
        assert_eq!(rng.calls(), 4);
    }

    #[test]
    fn clone_continues_the_same_stream() {
        let mut a = DotNetRandom::new(-7);
        for _ in 0..100 {
            a.next();
        }
        let mut b = a.clone();
        for _ in 0..200 {
            assert_eq!(a.next(), b.next());
        }
    }
}
