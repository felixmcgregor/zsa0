//! Summaries of arena results: per-spec means with 95% confidence intervals and paired
//! comparisons of two specs over the games in which both played.
//!
//! Confidence intervals are taken over **games**, not player-games: a spec's per-game value is
//! the mean over its seats in that game (two copies of a bot in one game are not independent).
//! Intervals are Student-t based; paired comparisons also give a percentile bootstrap interval
//! (10,000 resamples of the games, fixed seed) and the number of games needed to resolve the
//! observed difference: `n50` = games for the 95% interval to exclude zero if the true
//! difference equals the observed one (50% power), `n80` = the same with 80% power.

use crate::arena::GameResult;
use crate::rng::Rng64;
use std::collections::BTreeMap;
use std::fmt::Write;

/// Two-sided 97.5% quantile of Student's t with `df` degrees of freedom.
pub fn t975(df: usize) -> f64 {
    const TABLE: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
        2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
        2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ];
    match df {
        0 => f64::NAN,
        1..=30 => TABLE[df - 1],
        _ => {
            // Cornish-Fisher expansion around the normal quantile.
            let z = 1.959_964f64;
            let d = df as f64;
            z + (z.powi(3) + z) / (4.0 * d)
                + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * d * d)
        }
    }
}

/// Mean, standard deviation and 95% t-interval half-width of a sample.
#[derive(Clone, Copy, Debug, Default)]
pub struct Interval {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub half: f64,
}

impl Interval {
    pub fn of(values: &[f64]) -> Interval {
        let n = values.len();
        if n == 0 {
            return Interval::default();
        }
        let mean = values.iter().sum::<f64>() / n as f64;
        if n == 1 {
            return Interval {
                n,
                mean,
                sd: 0.0,
                half: f64::NAN,
            };
        }
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        let sd = var.sqrt();
        Interval {
            n,
            mean,
            sd,
            half: t975(n - 1) * sd / (n as f64).sqrt(),
        }
    }

    pub fn lo(&self) -> f64 {
        self.mean - self.half
    }

    pub fn hi(&self) -> f64 {
        self.mean + self.half
    }

    /// Games needed for the 95% interval to exclude zero at this mean and sd: `(n50, n80)`.
    pub fn games_needed(&self) -> Option<(u64, u64)> {
        if self.mean == 0.0 || !self.sd.is_finite() || self.n < 2 {
            return None;
        }
        let ratio = self.sd / self.mean.abs();
        let n50 = (1.959_964 * ratio).powi(2).ceil().max(2.0) as u64;
        let n80 = ((1.959_964 + 0.841_621) * ratio).powi(2).ceil().max(2.0) as u64;
        Some((n50, n80))
    }
}

/// Percentile bootstrap 95% interval of the mean.
pub fn bootstrap_mean(values: &[f64], resamples: usize, seed: u64) -> Option<(f64, f64)> {
    if values.len() < 2 {
        return None;
    }
    let mut rng = Rng64::new(seed);
    let n = values.len();
    let mut means: Vec<f64> = (0..resamples)
        .map(|_| {
            (0..n)
                .map(|_| values[rng.below(n as u64) as usize])
                .sum::<f64>()
                / n as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let at = |q: f64| means[((q * resamples as f64) as usize).min(resamples - 1)];
    Some((at(0.025), at(0.975)))
}

/// Per-spec figures.
#[derive(Clone, Debug, Default)]
pub struct SpecSummary {
    pub spec: String,
    pub games: usize,
    pub player_games: usize,
    pub score: Interval,
    pub placement: Interval,
    pub win_rate: f64,
    pub captures: f64,
    pub power_ups: f64,
    pub think_mean: f64,
    pub think_p95: f64,
    pub think_max: f64,
    pub late_rate: f64,
    pub queued_rate: f64,
    pub failures: usize,
}

/// Per-game mean of a seat figure over the seats of `spec`.
fn per_game(r: &GameResult, spec: &str, f: impl Fn(&crate::arena::SeatResult) -> f64) -> Option<f64> {
    let v: Vec<f64> = r.seats.iter().filter(|s| s.spec == spec).map(f).collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

pub fn spec_summaries(results: &[GameResult]) -> Vec<SpecSummary> {
    let mut specs: Vec<String> = Vec::new();
    for r in results {
        for s in &r.seats {
            if !specs.contains(&s.spec) {
                specs.push(s.spec.clone());
            }
        }
    }
    let mut out = Vec::new();
    for spec in specs {
        let games: Vec<&GameResult> = results
            .iter()
            .filter(|r| r.seats.iter().any(|s| s.spec == spec))
            .collect();
        let seats: Vec<&crate::arena::SeatResult> = games
            .iter()
            .flat_map(|r| r.seats.iter().filter(|s| s.spec == spec))
            .collect();
        let pg = seats.len().max(1) as f64;
        let score: Vec<f64> = games
            .iter()
            .filter_map(|r| per_game(r, &spec, |s| s.score as f64))
            .collect();
        let placement: Vec<f64> = games
            .iter()
            .filter_map(|r| per_game(r, &spec, |s| s.placement as f64))
            .collect();
        let enqueued: u64 = seats.iter().map(|s| s.enqueued as u64).sum();
        out.push(SpecSummary {
            spec: spec.clone(),
            games: games.len(),
            player_games: seats.len(),
            score: Interval::of(&score),
            placement: Interval::of(&placement),
            win_rate: seats.iter().filter(|s| s.placement == 1).count() as f64 / pg,
            captures: seats.iter().map(|s| s.captured as f64).sum::<f64>() / pg,
            power_ups: seats.iter().map(|s| s.power_ups_used as f64).sum::<f64>() / pg,
            think_mean: seats.iter().map(|s| s.think_ms_mean).sum::<f64>() / pg,
            think_p95: seats.iter().map(|s| s.think_ms_p95).sum::<f64>() / pg,
            think_max: seats.iter().map(|s| s.think_ms_max).fold(0.0, f64::max),
            late_rate: if enqueued > 0 {
                seats.iter().map(|s| s.late_commands as u64).sum::<u64>() as f64 / enqueued as f64
            } else {
                0.0
            },
            queued_rate: if enqueued > 0 {
                seats.iter().map(|s| s.queued_behind as u64).sum::<u64>() as f64 / enqueued as f64
            } else {
                0.0
            },
            failures: seats.iter().filter(|s| s.failed).count(),
        });
    }
    out.sort_by(|a, b| a.placement.mean.total_cmp(&b.placement.mean));
    out
}

/// Paired comparison of `a` against `b`.
#[derive(Clone, Debug, Default)]
pub struct Paired {
    pub a: String,
    pub b: String,
    /// Per game: mean placement of `a`'s seats minus `b`'s (negative = `a` placed better).
    pub placement: Interval,
    pub placement_bootstrap: Option<(f64, f64)>,
    /// Per game: mean score of `a`'s seats minus `b`'s.
    pub score: Interval,
    pub score_bootstrap: Option<(f64, f64)>,
    /// Games where `a` placed strictly better / worse than `b` (on per-game mean placement).
    pub a_ahead: usize,
    pub b_ahead: usize,
}

pub fn paired(results: &[GameResult], a: &str, b: &str) -> Option<Paired> {
    let mut dp = Vec::new();
    let mut ds = Vec::new();
    let (mut a_ahead, mut b_ahead) = (0, 0);
    for r in results {
        let (Some(pa), Some(pb)) = (
            per_game(r, a, |s| s.placement as f64),
            per_game(r, b, |s| s.placement as f64),
        ) else {
            continue;
        };
        let sa = per_game(r, a, |s| s.score as f64).unwrap_or(0.0);
        let sb = per_game(r, b, |s| s.score as f64).unwrap_or(0.0);
        dp.push(pa - pb);
        ds.push(sa - sb);
        if pa < pb {
            a_ahead += 1;
        } else if pb < pa {
            b_ahead += 1;
        }
    }
    if dp.is_empty() {
        return None;
    }
    Some(Paired {
        a: a.to_string(),
        b: b.to_string(),
        placement: Interval::of(&dp),
        placement_bootstrap: bootstrap_mean(&dp, 10_000, 0x0b00),
        score: Interval::of(&ds),
        score_bootstrap: bootstrap_mean(&ds, 10_000, 0x0b01),
        a_ahead,
        b_ahead,
    })
}

fn fmt_ci(i: &Interval, decimals: usize) -> String {
    if i.n < 2 || !i.half.is_finite() {
        format!("{:.*}", decimals, i.mean)
    } else {
        format!("{:.*} ± {:.*}", decimals, i.mean, decimals, i.half)
    }
}

/// The text summary `zs-arena` prints: a per-spec table and paired comparisons (`compare`, or
/// every pair of specs when it is empty).
pub fn format_summary(results: &[GameResult], compare: &[(String, String)]) -> String {
    let mut s = String::new();
    if results.is_empty() {
        let _ = writeln!(s, "no completed games");
        return s;
    }
    let summaries = spec_summaries(results);
    let _ = writeln!(
        s,
        "{:<34}{:>8}{:>22}{:>16}{:>7}{:>8}{:>7}{:>19}{:>8}{:>8}{:>6}",
        "spec", "games", "mean score (95% CI)", "mean place", "win%", "capt", "pwr", "think ms mean/p95", "late%", "queue%", "fail"
    );
    let _ = writeln!(s, "{}", "-".repeat(143));
    for x in &summaries {
        let _ = writeln!(
            s,
            "{:<34}{:>8}{:>22}{:>16}{:>7.1}{:>8.2}{:>7.2}{:>19}{:>8.2}{:>8.2}{:>6}",
            truncate(&x.spec, 33),
            if x.player_games == x.games {
                x.games.to_string()
            } else {
                format!("{}/{}", x.games, x.player_games)
            },
            fmt_ci(&x.score, 0),
            fmt_ci(&x.placement, 2),
            100.0 * x.win_rate,
            x.captures,
            x.power_ups,
            format!("{:.1}/{:.1}", x.think_mean, x.think_p95),
            100.0 * x.late_rate,
            100.0 * x.queued_rate,
            x.failures
        );
    }
    let _ = writeln!(
        s,
        "games: games played (/player-games when a spec had several seats); CIs over games; win% per player-game;\n\
         late% = commands applied after tick T+1; queue% = commands enqueued behind another one (engine 'Queue length > 1')."
    );

    let pairs: Vec<(String, String)> = if compare.is_empty() {
        let mut v = Vec::new();
        for i in 0..summaries.len() {
            for j in i + 1..summaries.len() {
                v.push((summaries[i].spec.clone(), summaries[j].spec.clone()));
            }
        }
        v
    } else {
        compare.to_vec()
    };
    let mut wrote_header = false;
    for (a, b) in pairs {
        let Some(p) = paired(results, &a, &b) else {
            if !compare.is_empty() {
                let _ = writeln!(s, "\n{a} vs {b}: no game with both");
            }
            continue;
        };
        if !wrote_header {
            let _ = writeln!(s, "\npaired comparisons (A minus B over games with both; placement < 0 means A ahead):");
            wrote_header = true;
        }
        let needed = |i: &Interval| match i.games_needed() {
            Some((n50, n80)) => format!("n50={n50} n80={n80}"),
            None => "n/a".to_string(),
        };
        let boot = |b: Option<(f64, f64)>, d: usize| match b {
            Some((lo, hi)) => format!("boot [{lo:.*}, {hi:.*}]", d, d),
            None => String::new(),
        };
        let _ = writeln!(
            s,
            "  {} vs {}  ({} games, A ahead {} / B ahead {})",
            a, b, p.placement.n, p.a_ahead, p.b_ahead
        );
        let _ = writeln!(
            s,
            "    placement diff {:+.3}  95% CI [{:+.3}, {:+.3}]  {}  {}",
            p.placement.mean,
            p.placement.lo(),
            p.placement.hi(),
            boot(p.placement_bootstrap, 3),
            needed(&p.placement)
        );
        let _ = writeln!(
            s,
            "    score diff     {:+.0}  95% CI [{:+.0}, {:+.0}]  {}  {}",
            p.score.mean,
            p.score.lo(),
            p.score.hi(),
            boot(p.score_bootstrap, 0),
            needed(&p.score)
        );
    }
    s
}

fn truncate(text: &str, n: usize) -> String {
    if text.chars().count() <= n {
        text.to_string()
    } else {
        let mut t: String = text.chars().take(n - 1).collect();
        t.push('…');
        t
    }
}

/// `spec -> per-game mean score`, for scripts.
pub fn scores_by_spec(results: &[GameResult]) -> BTreeMap<String, Vec<f64>> {
    let mut m: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for r in results {
        for spec in r.seats.iter().map(|s| s.spec.clone()).collect::<std::collections::BTreeSet<_>>() {
            if let Some(v) = per_game(r, &spec, |s| s.score as f64) {
                m.entry(spec).or_default().push(v);
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_quantiles() {
        assert!((t975(1) - 12.706).abs() < 1e-9);
        assert!((t975(30) - 2.042).abs() < 1e-9);
        assert!((t975(60) - 2.000).abs() < 2e-3);
        assert!((t975(120) - 1.980).abs() < 2e-3);
        assert!((t975(100_000) - 1.96).abs() < 1e-3);
    }

    #[test]
    fn interval_and_needed_games() {
        let i = Interval::of(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!((i.mean - 3.0).abs() < 1e-12);
        assert!((i.sd - 1.5811388).abs() < 1e-6);
        assert!((i.half - 2.776 * 1.5811388 / 5f64.sqrt()).abs() < 1e-6);
        let (n50, n80) = Interval::of(&[0.1, 0.3, -0.1, 0.5, 0.2]).games_needed().unwrap();
        assert!(n50 < n80);
        let (lo, hi) = bootstrap_mean(&[1.0, 2.0, 3.0, 4.0, 5.0], 2000, 1).unwrap();
        assert!(lo < 3.0 && hi > 3.0);
    }
}
