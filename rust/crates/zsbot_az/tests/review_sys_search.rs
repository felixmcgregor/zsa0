//! Adversarial review (search and systems lens): the PUCT search core.
//!
//! Each test must fail if the suspected defect it names is real.
//! `cargo test --release -p zsbot_az --test review_sys_search -- --nocapture`

use std::cell::RefCell;
use std::collections::BTreeSet;

use zooscape::engine::game::{action, Game};
use zooscape::engine::settings::Settings;
use zsbot_az::features::{legal_mask, N_ACTIONS, USE};
use zsbot_az::search::{command_for, Eval, Evaluator, Search, SearchConfig};
use zsbots::rng::Rng64;

/// A value in [-0.9, 0.9] that depends only on a cell (a deterministic "net").
fn cell_value(x: i32, y: i32, salt: u64) -> f32 {
    let mut h = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ salt;
    h ^= h >> 31;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 29;
    ((h % 1801) as f32 / 1000.0) - 0.9
}

/// Walks animal 0 out of its cage to a cell with at least three legal moves.
fn open_position(settings: &Settings, seed: i32) -> Game {
    let mut game = Game::new(settings, seed);
    let mut rng = Rng64::new(seed as u64);
    for _ in 0..400 {
        let legal = legal_mask(&game, 0) & 0xf;
        if legal.count_ones() >= 3 && !game.animals[0].on_spawn() && game.tick > 3 {
            return game;
        }
        let moves: Vec<u8> = (0..4).filter(|a| legal & (1 << a) != 0).collect();
        let m = moves[rng.below(moves.len() as u64) as usize];
        for i in 0..game.animals.len() {
            game.enqueue(i, if i == 0 { m + 1 } else { action::UP });
        }
        game.tick();
    }
    panic!("no open position found");
}

/// Priors fixed per animal, value = cell_value of that animal's own cell.
struct PosEval {
    prior: [f32; N_ACTIONS],
    calls: usize,
}
impl Evaluator for PosEval {
    fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
        self.calls += 1;
        for (k, &i) in animals.iter().enumerate() {
            let a = &game.animals[i];
            out[k] = Eval { prior: self.prior, value: cell_value(a.x, a.y, i as u64), ret: 0.0 };
        }
    }
}

/// Defect suspected: the PUCT rule differs from the documented
/// `Q + c_puct * P * sqrt(N) / (1 + N(a))` with FPU `Q = V(node) - fpu` (wrong sqrt(N) at N=0,
/// priors not renormalised over legal moves, FPU sign, ...). A reference implementation of the
/// documented rule must reproduce the visit counts exactly (one animal, depth 1, so every
/// simulation is root selection + one leaf evaluation).
#[test]
fn puct_visit_counts_match_a_reference_implementation_of_the_documented_formula() {
    let mut settings = Settings::competition();
    settings.number_of_bots = 1;
    for (seed, prior, c_puct, fpu, sims) in [
        (11, [0.1f32, 0.4, 0.2, 0.3, 0.0], 1.5f32, 0.2f32, 300usize),
        (13, [0.05, 0.05, 0.6, 0.3, 0.0], 1.0, 0.0, 200),
        (17, [0.7, 0.1, 0.1, 0.1, 0.0], 3.0, 0.5, 257),
    ] {
        let root = open_position(&settings, seed);
        let legal = legal_mask(&root, 0);
        // Leaf value of every action: step a clone exactly as the search does.
        let mut leaf = [0.0f32; N_ACTIONS];
        for a in 0..N_ACTIONS {
            if legal & (1 << a) == 0 {
                continue;
            }
            let mut g = root.clone();
            if let Some(c) = command_for(&g, 0, a) {
                g.enqueue(0, c);
            }
            g.tick();
            leaf[a] = cell_value(g.animals[0].x, g.animals[0].y, 0);
        }
        let v0 = cell_value(root.animals[0].x, root.animals[0].y, 0);
        // Reference PUCT (f32, same operation order as documented).
        let sum: f32 = (0..N_ACTIONS).filter(|&a| legal & (1 << a) != 0).map(|a| prior[a]).sum();
        let mut p = [0.0f32; N_ACTIONS];
        for a in 0..N_ACTIONS {
            if legal & (1 << a) != 0 {
                p[a] = prior[a] / sum;
            }
        }
        let psum: f32 = (0..N_ACTIONS).filter(|&a| legal & (1 << a) != 0).map(|a| p[a]).sum();
        let (mut n, mut w) = ([0u32; N_ACTIONS], [0.0f32; N_ACTIONS]);
        for _ in 0..sims {
            let total: u32 = n.iter().sum();
            let sqrt_n = (total.max(1) as f32).sqrt();
            let mut best = (f32::NEG_INFINITY, 0usize);
            for a in 0..N_ACTIONS {
                if legal & (1 << a) == 0 {
                    continue;
                }
                let q = if n[a] > 0 { w[a] / n[a] as f32 } else { v0 - fpu };
                let s = q + c_puct * (p[a] / psum) * sqrt_n / (1.0 + n[a] as f32);
                if s > best.0 {
                    best = (s, a);
                }
            }
            n[best.1] += 1;
            w[best.1] += leaf[best.1];
        }
        let cfg = SearchConfig { sims, c_puct, fpu, max_depth: 1, ..SearchConfig::default() };
        let mut s = Search::new(cfg, 5);
        let mut ev = PosEval { prior, calls: 0 };
        let r = s.run(&root, &[0], &mut ev, false);
        let got = r.roots[0].visits;
        println!("seed {seed}: legal {legal:05b} leaf {leaf:?} v0 {v0:.3} reference {n:?} search {got:?}");
        assert_eq!(got, n, "visit counts differ from the documented PUCT rule (seed {seed})");
        for a in 0..N_ACTIONS {
            if n[a] > 0 {
                assert!((r.roots[0].q[a] - leaf[a]).abs() < 1e-5, "Q of action {a}");
            }
        }
        assert_eq!(ev.calls, sims + 1, "one evaluation per simulation plus the root");
    }
}

/// Records which animals were evaluated and which got the fixed policy.
struct Spy {
    fixed_calls: RefCell<BTreeSet<usize>>,
    eval_sizes: Vec<usize>,
    salt_const: f32,
}
impl Evaluator for Spy {
    fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
        assert!(!game.game_over, "the evaluator was asked to evaluate a finished game");
        self.eval_sizes.push(animals.len());
        for (k, &i) in animals.iter().enumerate() {
            let a = &game.animals[i];
            // Animal 1: constant; animal 3: depends on its own cell only; others: -0.9.
            let value = match i {
                1 => self.salt_const,
                3 => cell_value(a.x, a.y, 3),
                _ => -0.9,
            };
            out[k] = Eval { prior: [0.25, 0.25, 0.25, 0.25, 0.0], value, ret: 0.0 };
        }
    }
    fn fixed_action(&mut self, game: &Game, animal: usize, rng: &mut Rng64) -> usize {
        self.fixed_calls.borrow_mut().insert(animal);
        zsbot_az::search::default_fixed_action(game, animal, rng)
    }
}

/// Defects suspected: (a) the backup mixes up searcher slot `k` and animal index `i`
/// (`values[k]` instead of `values[searchers[k]]`), so an animal backs up another animal's
/// value; (b) the fixed policy is used for searchers or not for the others. Searchers are
/// given out of order (`[3, 1]`) so that `k != i` for both.
#[test]
fn each_searcher_backs_up_its_own_value_and_non_searchers_use_the_fixed_policy() {
    let mut game = Game::new(&Settings::competition(), 21);
    for _ in 0..6 {
        for i in 0..4 {
            game.enqueue(i, [action::UP, action::DOWN, action::LEFT, action::RIGHT][i]);
        }
        game.tick();
    }
    let mut ev = Spy { fixed_calls: RefCell::new(BTreeSet::new()), eval_sizes: Vec::new(), salt_const: 0.37 };
    let mut s = Search::new(SearchConfig { sims: 120, max_depth: 1, ..SearchConfig::default() }, 9);
    let r = s.run(&game, &[3, 1], &mut ev, false);
    assert_eq!(r.roots[0].animal, 3);
    assert_eq!(r.roots[1].animal, 1);
    let r1 = r.root(1).unwrap();
    for a in 0..N_ACTIONS {
        if r1.visits[a] > 0 {
            assert!((r1.q[a] - 0.37).abs() < 1e-6, "animal 1 backed up a value that is not its own: {r1:?}");
        }
    }
    // Animal 3: Q(a) = value of the cell it reaches with a (depth 1; its position does not
    // depend on the others in these early ticks).
    let r3 = r.root(3).unwrap();
    for a in 0..4 {
        if r3.visits[a] == 0 {
            continue;
        }
        let mut g = game.clone();
        if let Some(c) = command_for(&g, 3, a) {
            g.enqueue(3, c);
        }
        g.tick();
        let want = cell_value(g.animals[3].x, g.animals[3].y, 3);
        assert!((r3.q[a] - want).abs() < 1e-5, "animal 3 action {a}: Q {} want {want}: {r3:?}", r3.q[a]);
    }
    let fixed: Vec<usize> = ev.fixed_calls.borrow().iter().copied().collect();
    assert_eq!(fixed, vec![0, 2], "fixed policy must be used for exactly the non-searchers");
    // Only the two searchers are evaluated (az-fix: this asserted 4, the wasteful behaviour that
    // `greedy_opponent_mode_evaluates_only_the_searcher` below reported).
    assert!(ev.eval_sizes.iter().all(|&n| n == 2), "{:?}", ev.eval_sizes.iter().collect::<BTreeSet<_>>());
}

/// Defect suspected: a simulation that runs into the end of the game asks the network about the
/// finished state instead of using the exact placement, or never reaches the end at all.
#[test]
fn terminal_states_are_never_sent_to_the_evaluator_two_ticks_from_the_end() {
    let mut settings = Settings::competition();
    settings.max_ticks = 40;
    let mut game = Game::new(&settings, 5);
    for _ in 0..38 {
        game.tick();
    }
    let mut ev = Spy { fixed_calls: RefCell::new(BTreeSet::new()), eval_sizes: Vec::new(), salt_const: 0.0 };
    let mut s = Search::new(SearchConfig { sims: 400, ..SearchConfig::default() }, 2);
    let r = s.run(&game, &[0, 1, 2, 3], &mut ev, false);
    println!("terminal sims {} of {}, max depth {}", r.terminal_sims, r.sims, r.max_depth);
    assert!(r.terminal_sims > 0);
    assert!(r.max_depth <= 2);
    // Every terminal simulation backs up an exact placement utility; animal 1's evaluator
    // value is 0, so its root Q values are mixtures of 0 and {1, 1/3, -1/3, -1}: the visit-
    // weighted mean over the root equals (terminal sum) / sims, never outside [-1, 1].
    for root in &r.roots {
        assert_eq!(root.visits.iter().sum::<u32>() as usize, r.sims);
    }
}

/// Defect suspected (efficiency): with opponents on the fixed policy (`opp=greedy`, one
/// searcher) the network should only be evaluated for the searching animal; the crate docs
/// call this mode "cheaper: one evaluation per simulation".
#[test]
fn greedy_opponent_mode_evaluates_only_the_searcher() {
    let mut game = Game::new(&Settings::competition(), 31);
    for _ in 0..4 {
        game.tick();
    }
    let mut ev = Spy { fixed_calls: RefCell::new(BTreeSet::new()), eval_sizes: Vec::new(), salt_const: 0.0 };
    let mut s = Search::new(SearchConfig { sims: 50, ..SearchConfig::default() }, 3);
    s.run(&game, &[2], &mut ev, false);
    let sizes: BTreeSet<usize> = ev.eval_sizes.iter().copied().collect();
    println!("batch sizes per evaluation with one searcher: {sizes:?} over {} calls", ev.eval_sizes.len());
    assert_eq!(sizes, BTreeSet::from([1]), "one searcher, but {sizes:?} animals are encoded and evaluated per call");
}

/// Defect suspected: `depth=0` (a bot option) silently produces a search with no root visits.
#[test]
fn depth_zero_still_gives_root_visits() {
    let mut game = Game::new(&Settings::competition(), 7);
    game.tick();
    let mut ev = PosEval { prior: [0.25, 0.25, 0.25, 0.25, 0.0], calls: 0 };
    let mut s = Search::new(SearchConfig { sims: 30, max_depth: 0, ..SearchConfig::default() }, 3);
    let r = s.run(&game, &[0], &mut ev, false);
    println!("max_depth 0: sims {} evals {} visits {:?}", r.sims, r.evals, r.roots[0].visits);
    assert_eq!(r.roots[0].visits.iter().sum::<u32>() as usize, r.sims, "simulations ran but no root visit was recorded");
}

/// The send-nothing rule in the cases the unit tests do not cover: two queued commands,
/// a queued UseItem, and after a capture.
#[test]
fn command_mapping_edge_cases() {
    let mut game = Game::new(&Settings::competition(), 3);
    game.tick();
    let legal = legal_mask(&game, 0) & 0xf;
    let a = (0..4).find(|a| legal & (1 << a) != 0).unwrap();
    let b = (a + 1) % 4;
    // Queue [a, b]: the engine ends on b; wanting a needs an explicit a, wanting b nothing.
    game.enqueue(0, a as u8 + 1);
    game.enqueue(0, b as u8 + 1);
    assert_eq!(command_for(&game, 0, a), Some(a as u8 + 1));
    assert_eq!(command_for(&game, 0, b), None);
    // Pending UseItem: continuing must be explicit (else UseItem repeats).
    let mut g2 = Game::new(&Settings::competition(), 3);
    g2.tick();
    g2.enqueue(0, a as u8 + 1);
    g2.tick();
    g2.enqueue(0, action::USE_ITEM);
    assert_eq!(command_for(&g2, 0, a), Some(a as u8 + 1));
    assert_eq!(command_for(&g2, 0, USE), Some(action::USE_ITEM));
    // After a capture the engine forgets the last command: always send.
    let mut g3 = Game::new(&Settings::competition(), 3);
    g3.tick();
    g3.enqueue(0, a as u8 + 1);
    g3.tick();
    g3.animals[0].last_cmd = None;
    g3.animals[0].queue.clear();
    assert_eq!(command_for(&g3, 0, a), Some(a as u8 + 1));
}
