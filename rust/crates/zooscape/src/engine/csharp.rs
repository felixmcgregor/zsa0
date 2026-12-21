//! The handful of C# / .NET numeric behaviours the engine's arithmetic depends on.

/// `(int)someDouble` as the x64 CLR (.NET 8) evaluates it (`cvttsd2si`): truncation toward
/// zero, and `int.MinValue` for NaN and out-of-range inputs (Rust's `as` saturates instead).
#[inline]
pub fn double_to_int(value: f64) -> i32 {
    if value.is_nan() || value >= 2_147_483_648.0 || value <= -2_147_483_649.0 {
        i32::MIN
    } else {
        value as i32
    }
}

/// `Math.Min(double, double)` (.NET Core 3.0+): NaN wins, and -0.0 is smaller than +0.0.
#[inline]
pub fn math_min(a: f64, b: f64) -> f64 {
    if a != b {
        if !a.is_nan() {
            return if a < b { a } else { b };
        }
        return a;
    }
    if a.is_sign_negative() {
        a
    } else {
        b
    }
}

/// `Math.Max(double, double)` (.NET Core 3.0+): NaN wins, and +0.0 is larger than -0.0.
#[inline]
pub fn math_max(a: f64, b: f64) -> f64 {
    if a != b {
        if !a.is_nan() {
            return if b < a { a } else { b };
        }
        return a;
    }
    if b.is_sign_negative() {
        a
    } else {
        b
    }
}

/// `Math.Round(double)`: banker's rounding (midpoints go to the even neighbour).
#[inline]
pub fn math_round(value: f64) -> f64 {
    value.round_ties_even()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_to_int_matches_x64_clr() {
        assert_eq!(double_to_int(57.9), 57);
        assert_eq!(double_to_int(-57.9), -57);
        assert_eq!(double_to_int(2_147_483_647.9), i32::MAX);
        assert_eq!(double_to_int(-2_147_483_648.9), i32::MIN);
        assert_eq!(double_to_int(2_147_483_648.0), i32::MIN);
        assert_eq!(double_to_int(f64::NAN), i32::MIN);
        assert_eq!(double_to_int(1e300), i32::MIN);
    }

    #[test]
    fn min_max_follow_dotnet() {
        assert_eq!(math_min(1.0, 2.0), 1.0);
        assert_eq!(math_max(1.0, 2.0), 2.0);
        assert!(math_min(f64::NAN, 1.0).is_nan());
        assert!(math_min(1.0, f64::NAN).is_nan());
        assert!(math_max(1.0, f64::NAN).is_nan());
        assert!(math_min(0.0, -0.0).is_sign_negative());
        assert!(math_max(-0.0, 0.0).is_sign_positive());
    }

    #[test]
    fn round_is_bankers() {
        assert_eq!(math_round(0.5), 0.0);
        assert_eq!(math_round(1.5), 2.0);
        assert_eq!(math_round(2.5), 2.0);
        assert_eq!(math_round(-2.5), -2.0);
        assert_eq!(math_round(46.5), 46.0);
        assert_eq!(math_round(47.5), 48.0);
    }
}
