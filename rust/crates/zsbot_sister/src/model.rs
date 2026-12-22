//! Opponent model for search bots: what sisterbottina will do next.
//!
//! A [`SisterModel`] is the full ported bot state of one animal ([`SisterState`]), kept in sync
//! by feeding it the same observations the real animal receives ([`SisterModel::observe`]).
//! Inside a search it is cloned (cheap: static map data is shared) and stepped on simulated
//! states ([`SisterModel::act_on_game`]), which runs the real decision procedure (one
//! `ProcessState`, see the crate docs for its cost). [`SisterModel::plan_action`] is the cheap
//! alternative: follow the path the last decision planned (no search at all).
//!
//! ```ignore
//! let ids: Vec<String> = (0..4).map(zsbots::obs::animal_guid).collect();
//! let mut models = SisterModels::new(Mode::Random { seed: 1 });
//! models.update(&obs, &ids, &my_id);              // every real observation, in order
//! let mut work = Work::default();                 // one per thread
//! let mut sim = models.clone();                   // inside a simulation (does not copy buffers)
//! let a = sim.model_mut(2).unwrap().act_on_game(&game, 2, &mut work); // animal 2's next command
//! let all = sim.act_on_game(&game, &mut work);    // or every modelled animal at once
//! ```
//!
//! Cost (measured, see the crate docs): one decision is a full `ProcessState`, about 0.4 ms on
//! competition maps; cloning a model is a few hundred nanoseconds (the path `Vec` plus `Arc`s).
//!
//! Animals are identified by their index in `Game::animals` (registration index = arena seat;
//! the observation's wire order is mapped through the ids, which the arena assigns as
//! `zsbots::obs::animal_guid(seat)`).

use crate::search::Exc;
use crate::service::{SisterState, Work, DOWN, LEFT, RIGHT, UP, WAIT};
use crate::view::View;
use crate::{new_state, Mode};
use zooscape::engine::game::Game;
use zsbots::obs::Observation;

/// The ported bot of one animal, used as a model.
#[derive(Clone, Debug)]
pub struct SisterModel {
    /// The animal's id (as in observations).
    pub id: String,
    pub state: SisterState,
    /// Raw result of the last decision (`Ok(6)` = Wait).
    pub last: Option<Result<u8, Exc>>,
}

/// Maps a raw `ProcessState` result to what the bot sends (`None` = nothing).
#[inline]
pub fn sent(r: &Result<u8, Exc>) -> Option<u8> {
    match r {
        Ok(a) if (1..=5).contains(a) => Some(*a),
        _ => None,
    }
}

impl SisterModel {
    pub fn new(id: &str, mode: Mode) -> SisterModel {
        SisterModel { id: id.to_string(), state: new_state(mode), last: None }
    }

    /// Feeds a real observation (what the animal receives); returns the command the model
    /// predicts it sends in reply (`None`: nothing, so the engine repeats its last command).
    pub fn observe(&mut self, obs: &Observation, work: &mut Work) -> Option<u8> {
        let v = View::from_obs(obs, &self.id);
        let r = self.state.process_state(&v, work);
        let a = sent(&r);
        self.last = Some(r);
        a
    }

    /// Decides on a simulated state (`game` right after a tick) for animal `animal` (index into
    /// `game.animals`), advancing the model's state as the real bot would.
    pub fn act_on_game(&mut self, game: &Game, animal: usize, work: &mut Work) -> Option<u8> {
        let v = View::from_game(game, animal);
        let r = self.state.process_state(&v, work);
        let a = sent(&r);
        self.last = Some(r);
        a
    }

    /// The path the last decision planned (`[my position, next cell, ...]`).
    pub fn plan(&self) -> &[(i32, i32)] {
        &self.state.current_path
    }

    /// Cheap prediction without a search: the move from `plan[j]` to `plan[j + 1]` (`j = 0` is the
    /// move the last decision chose), `None` past the end of the plan. `width`/`height` are the
    /// map size (moves wrap around the edges).
    pub fn plan_action(&self, j: usize, width: i32, height: i32) -> Option<u8> {
        let p = &self.state.current_path;
        let (a, b) = (p.get(j)?, p.get(j + 1)?);
        let (dy, dx) = (b.0 - a.0, b.1 - a.1);
        Some(match (dy, dx) {
            (0, 1) => RIGHT,
            (0, -1) => LEFT,
            (1, 0) => DOWN,
            (-1, 0) => UP,
            (0, d) if d == -(width - 1) => RIGHT,
            (0, d) if d == width - 1 => LEFT,
            (d, 0) if d == height - 1 => UP,
            (d, 0) if d == -(height - 1) => DOWN,
            _ => return None,
        })
    }

    /// Whether the last decision was "send nothing" because the bot waited (position unchanged).
    pub fn waited(&self) -> bool {
        matches!(self.last, Some(Ok(WAIT)))
    }
}

/// Models for every animal of a game, indexed like `Game::animals`.
#[derive(Debug)]
pub struct SisterModels {
    pub mode: Mode,
    /// `models[i]` models animal `i` (`None` until its id is known, and for `skip`).
    pub models: Vec<Option<SisterModel>>,
    ids: Vec<String>,
    /// Buffers for [`SisterModels::update`]; not copied by `clone`.
    work: Work,
}

impl Clone for SisterModels {
    fn clone(&self) -> SisterModels {
        SisterModels { mode: self.mode, models: self.models.clone(), ids: self.ids.clone(), work: Work::default() }
    }
}

impl SisterModels {
    pub fn new(mode: Mode) -> SisterModels {
        SisterModels { mode, models: Vec::new(), ids: Vec::new(), work: Work::default() }
    }

    /// Feeds a real observation to every model except the one of `skip_id` (usually the search
    /// bot's own animal). `ids[i]` is the id of `Game::animals[i]` (arena: `animal_guid(i)`).
    pub fn update(&mut self, obs: &Observation, ids: &[String], skip_id: &str) {
        if self.models.len() != ids.len() {
            self.ids = ids.to_vec();
            self.models = ids
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    if id == skip_id {
                        None
                    } else {
                        let mode = match self.mode {
                            Mode::Random { seed } => Mode::Random { seed: seed ^ (0x9e37_79b9 * (i as u64 + 1)) },
                            m => m,
                        };
                        Some(SisterModel::new(id, mode))
                    }
                })
                .collect();
        }
        for m in self.models.iter_mut().flatten() {
            m.observe(obs, &mut self.work);
        }
    }

    pub fn model(&self, animal: usize) -> Option<&SisterModel> {
        self.models.get(animal).and_then(|m| m.as_ref())
    }

    pub fn model_mut(&mut self, animal: usize) -> Option<&mut SisterModel> {
        self.models.get_mut(animal).and_then(|m| m.as_mut())
    }

    /// The last command predicted for every modelled animal (`None` for unmodelled ones or
    /// "send nothing").
    pub fn last_actions(&self) -> Vec<Option<u8>> {
        self.models.iter().map(|m| m.as_ref().and_then(|m| m.last.as_ref().and_then(sent))).collect()
    }

    /// Steps every model on a simulated state; returns their commands (index = animal).
    pub fn act_on_game(&mut self, game: &Game, work: &mut Work) -> Vec<Option<u8>> {
        let mut out = vec![None; self.models.len()];
        for (i, m) in self.models.iter_mut().enumerate() {
            if let Some(m) = m {
                out[i] = m.act_on_game(game, i, work);
            }
        }
        out
    }
}
