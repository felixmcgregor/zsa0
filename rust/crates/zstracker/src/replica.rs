//! The animal phase of one engine tick, restated as "events" so the tracker can test streak
//! hypotheses against observed scores.
//!
//! Mirrors the per-animal part of `WorkerService.GameLoop` (steps 4a-8):
//! `GameStateService.ActivatePowerUp`, `MoveAnimal` (the caller supplies the resulting cell),
//! `WorkerService.ApplyAnimalConsequences`, the viability update and
//! `GameStateService.ProcessPowerUps` / `ProcessScavenger`, and `Animal.AddToScore` /
//! `ScoreStreak.{Grow,CoolDown,Reset}` (see `zooscape::engine::game` for the port this must
//! agree with). Scores are not computed here; they depend on the streak, which is exactly what
//! the tracker is unsure about, so the scoring operations are returned as a list ([`Ev`]) and
//! replayed per streak hypothesis by [`apply_events`].

use zooscape::engine::csharp::{double_to_int, math_min};
use zooscape::engine::game::{cell, ActivePowerUp, Shared};
use zooscape::engine::settings::PowerUpType;

/// One operation on an animal's score and streak, in engine order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ev {
    /// `AddToScore(points, multiplier)`: `bonus` is `(int)(points * multiplier)` when Big Moose
    /// Juice was active at that moment (added first), then `(int)(points * streak)`, then
    /// `ScoreStreak.Grow`.
    Grow { points: i32, bonus: Option<i32> },
    /// `ScoreStreak.CoolDown`.
    Cool,
    /// A capture: `score = (int)(score * (100 - loss) / 100.0)`, `ScoreStreak.Reset`.
    Capture,
}

/// The streak and score settings [`apply_events`] needs.
#[derive(Clone, Copy, Debug)]
pub struct StreakParams {
    pub growth: f64,
    pub max: f64,
    pub grace: i32,
    /// `100 - ScoreLossPercentage`.
    pub kept: i32,
}

impl StreakParams {
    pub fn from_shared(shared: &Shared) -> StreakParams {
        let s = &shared.settings;
        StreakParams {
            growth: s.score_streak.multiplier_growth_factor,
            max: s.score_streak.max,
            grace: s.score_streak.reset_grace,
            kept: 100i32.wrapping_sub(s.score_loss_percentage),
        }
    }

    /// Every multiplier value a streak can hold: 1, then repeated `Grow` until it stops
    /// changing (1.0, 2.1, 3.2, 4.0 with the competition settings).
    pub fn reachable_multipliers(&self) -> Vec<f64> {
        let mut values = vec![1.0f64];
        let mut m = 1.0f64;
        for _ in 0..64 {
            let next = math_min(m + self.growth, self.max);
            if values.iter().any(|v| v.to_bits() == next.to_bits()) {
                break;
            }
            values.push(next);
            m = next;
        }
        values
    }
}

/// Replays `events` on a score and streak state; returns `(score, multiplier, missed)`.
pub fn apply_events(
    events: &[Ev],
    mut score: i32,
    mut mult: f64,
    mut missed: i32,
    p: &StreakParams,
) -> (i32, f64, i32) {
    for e in events {
        match *e {
            Ev::Grow { points, bonus } => {
                if let Some(b) = bonus {
                    score = score.wrapping_add(b);
                }
                score = score.wrapping_add(double_to_int(points as f64 * mult));
                mult = math_min(mult + p.growth, p.max);
                missed = 0;
            }
            Ev::Cool => {
                missed = missed.wrapping_add(1);
                if missed > p.grace {
                    mult = 1.0;
                    missed = 0;
                }
            }
            Ev::Capture => {
                score = double_to_int(score.wrapping_mul(p.kept) as f64 / 100.0);
                mult = 1.0;
                missed = 0;
            }
        }
    }
    (score, mult, missed)
}

/// One animal's input to its turn in the animal phase.
#[derive(Clone, Copy, Debug)]
pub struct AnimalIn {
    /// Cell after `MoveAnimal` (equal to the start cell when it did not move).
    pub m: (i32, i32),
    pub spawn: (i32, i32),
    /// The command was `UseItem` and something was held.
    pub activate: bool,
    pub held: Option<PowerUpType>,
    pub active: Option<ActivePowerUp>,
}

/// One animal's turn, as far as it does not depend on its streak.
#[derive(Clone, Debug)]
pub struct AnimalOut {
    pub events: Vec<Ev>,
    pub held: Option<PowerUpType>,
    pub active: Option<ActivePowerUp>,
    /// Position after the animal phase (the cage after a capture).
    pub pos: (i32, i32),
    /// Walked onto a zookeeper.
    pub captured: bool,
    /// `ApplyAnimalConsequences` took the "on its spawn point" branch (`TicksOnSpawn++`).
    pub on_spawn: bool,
    /// Cell index of a pellet eaten (these respawn; power pellets do not).
    pub ate_pellet: Option<u32>,
    /// Cell index of anything removed from the map by this animal.
    pub removed: Option<u32>,
    pub viable: bool,
}

/// Runs steps 4a-8 of one animal's turn on `cells` (which it updates). `zookeepers` are the
/// zookeeper positions during the animal phase (where they ended the previous tick).
pub fn process_animal(
    shared: &Shared,
    cells: &mut [u8],
    zookeepers: &[(i32, i32)],
    inp: &AnimalIn,
) -> AnimalOut {
    let settings = &shared.settings;
    let mut held = inp.held;
    let mut active = inp.active;
    let mut events = Vec::new();
    // Step 4a: GameStateService.ActivatePowerUp
    if inp.activate {
        if let Some(kind) = held {
            let params = shared.power_up_params[kind as usize];
            active = Some(ActivePowerUp {
                kind,
                ticks_remaining: params.duration,
                value: params.value as f64,
            });
            held = None;
        }
    }
    let bmj_active = |active: &Option<ActivePowerUp>| {
        matches!(active, Some(a) if a.kind == PowerUpType::BigMooseJuice)
    };
    let mut pos = inp.m;
    let mut captured = false;
    let mut on_spawn = false;
    let mut ate_pellet = None;
    let mut removed = None;
    // Step 6: ApplyAnimalConsequences
    if pos == inp.spawn {
        on_spawn = true;
    } else {
        let index = shared.index(pos.0, pos.1);
        let contents = cells[index];
        let bmj = shared.power_up_params[PowerUpType::BigMooseJuice as usize];
        if contents == cell::PELLET {
            let points = settings.points_per_pellet;
            let bonus = bmj_active(&active).then(|| double_to_int(points as f64 * bmj.value as f64));
            events.push(Ev::Grow { points, bonus });
            cells[index] = cell::EMPTY;
            ate_pellet = Some(index as u32);
            removed = Some(index as u32);
        } else {
            events.push(Ev::Cool);
        }
        if contents == cell::POWER_PELLET {
            let pp = shared.power_up_params[PowerUpType::PowerPellet as usize];
            let points = settings.points_per_pellet.wrapping_mul(pp.value);
            let bonus = bmj_active(&active).then(|| double_to_int(points as f64 * pp.value as f64));
            events.push(Ev::Grow { points, bonus });
            cells[index] = cell::EMPTY;
            removed = Some(index as u32);
        }
        if matches!(contents, cell::SCAVENGER | cell::CHAMELEON_CLOAK | cell::BIG_MOOSE_JUICE)
            && held.is_none()
        {
            held = PowerUpType::from_cell(contents);
            cells[index] = cell::EMPTY;
            removed = Some(index as u32);
        }
        if zookeepers.iter().any(|&z| z == pos) {
            events.push(Ev::Capture);
            captured = true;
            pos = inp.spawn;
        }
    }
    // Step 7: viability
    let mut viable = pos != inp.spawn;
    // Step 8: ProcessPowerUps
    if let Some(mut a) = active {
        let mut deactivated = false;
        match a.kind {
            PowerUpType::Scavenger => {
                let value = double_to_int(a.value);
                let (w, h) = (shared.width, shared.height);
                let start_x = 0.max(pos.0.wrapping_sub(value));
                let end_x = (w - 1).min(pos.0.wrapping_add(value));
                let start_y = 0.max(pos.1.wrapping_sub(value));
                let end_y = (h - 1).min(pos.1.wrapping_add(value));
                let ppp = settings.points_per_pellet;
                let pp_score = ppp.wrapping_mul(
                    shared.power_up_params[PowerUpType::PowerPellet as usize].value,
                );
                // Big Moose Juice is not the active power-up here, so there is never a bonus.
                for cx in start_x..=end_x {
                    for cy in start_y..=end_y {
                        match cells[(cy * w + cx) as usize] {
                            cell::PELLET => events.push(Ev::Grow { points: ppp, bonus: None }),
                            cell::POWER_PELLET => {
                                events.push(Ev::Grow { points: pp_score, bonus: None })
                            }
                            _ => {}
                        }
                    }
                }
            }
            PowerUpType::ChameleonCloak => viable = false,
            PowerUpType::BigMooseJuice => {}
            PowerUpType::PowerPellet => {
                active = None;
                deactivated = true;
            }
        }
        if !deactivated {
            a.ticks_remaining = a.ticks_remaining.wrapping_sub(1);
            active = if a.ticks_remaining <= 0 { None } else { Some(a) };
        }
    }
    AnimalOut { events, held, active, pos, captured, on_spawn, ate_pellet, removed, viable }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streak_values_and_scores_follow_the_engine() {
        let p = StreakParams { growth: 1.1, max: 4.0, grace: 3, kept: 90 };
        let m = p.reachable_multipliers();
        assert_eq!(m.len(), 4);
        assert_eq!(m[0], 1.0);
        assert_eq!(m[3], 4.0);
        let pellet = Ev::Grow { points: 64, bonus: None };
        let (s, mult, missed) = apply_events(&[pellet, pellet, pellet, pellet], 0, 1.0, 0, &p);
        assert_eq!(s, 64 + 134 + 204 + 256);
        assert_eq!((mult, missed), (4.0, 0));
        let (_, mult, missed) = apply_events(&[Ev::Cool; 3], 0, 4.0, 0, &p);
        assert_eq!((mult, missed), (4.0, 3));
        let (_, mult, missed) = apply_events(&[Ev::Cool; 4], 0, 4.0, 0, &p);
        assert_eq!((mult, missed), (1.0, 0));
        let (s, _, _) = apply_events(&[Ev::Capture], 1001, 4.0, 2, &p);
        assert_eq!(s, 900);
    }
}
