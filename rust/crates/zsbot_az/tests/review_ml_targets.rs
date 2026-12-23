//! Adversarial review, learning-correctness lens (az-review-ml): targets and their alignment.
//!
//! Each test must fail if the suspected defect it names is real:
//!
//! * `action_index_matches_engine_movement_and_direction_features`: network action `a` is
//!   engine command `a + 1`, moves the animal by `DXY[a]`, and the per-direction scalar group
//!   `a` describes that same neighbour (no permutation between policy targets, engine moves
//!   and features). Also the "send nothing" mapping and the teacher's `None` label.
//! * `teacher_shard_targets_align_with_recorded_observations`: the aux score-gain / capture
//!   targets of a shard are exactly the gains/captures between the recorded tick `t` and
//!   `t + 20`, read back from the recorded inputs themselves (no off-by-one), the value target
//!   is the final place of the animal whose inputs were recorded (perspective), and places
//!   follow the scores.
//! * `search_backs_up_each_searchers_own_value`: decoupled search never mixes perspectives
//!   (searcher order != animal order).
//! * `temperature_sampling_follows_visit_powers`, `noise_changes_only_requested_searches`,
//!   `noise_is_applied_only_at_the_root`.
//! * `f16_conversion_is_ieee`: the shard's F16 inputs are what numpy reads.
//!
//! Run: `CARGO_TARGET_DIR=rust/target-az-review-ml cargo test --release -p zsbot_az --test
//! review_ml_targets -- --nocapture --test-threads 2`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use zooscape::engine::game::{action, cell, Game};
use zooscape::engine::settings::Settings;
use zsbot_az::features::{
    legal_mask, plane, Encoder, DIRF, DIR_DANGER, DIR_LEGAL, DIR_NEAR_PELLET, DXY, ME_CAGED, ME_DIR, ME_SCORE, N_DIRF,
    N_SCALARS, USE,
};
use zsbot_az::net::{f16_to_f32, f32_to_f16};
use zsbot_az::search::{command_for, Eval, Evaluator, RootStats, Search, SearchConfig, GAMMA, POINTS};
use zsbot_az::selfplay::{self, teacher_action, GenConfig};
use zsbot_az::shard::Samples;
use zsbots::rng::Rng64;

fn scratch(name: &str) -> PathBuf {
    let base = std::env::var("ZSAZ_REVIEW_SCRATCH").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir().join("zsaz-review-ml"));
    let d = base.join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A game after `ticks` ticks of random legal moves (animals out of their cages).
fn random_walk(seed: i32, ticks: usize) -> Game {
    let mut g = Game::new(&Settings::competition(), seed);
    let mut rng = Rng64::new(seed as u64 ^ 0x77);
    g.tick();
    for _ in 0..ticks {
        for i in 0..g.animals.len() {
            let legal = legal_mask(&g, i) & 0xf;
            let moves: Vec<usize> = (0..4).filter(|a| legal & (1 << a) != 0).collect();
            let a = moves[rng.below(moves.len() as u64) as usize];
            g.enqueue(i, a as u8 + 1);
        }
        g.tick();
        if g.game_over {
            break;
        }
    }
    g
}

fn encode(enc: &mut Encoder, g: &Game, me: usize) -> (Vec<f32>, Vec<f32>) {
    let mut p = vec![0.0; enc.plane_len()];
    let mut s = vec![0.0; N_SCALARS];
    enc.prepare(g);
    enc.encode(g, me, &mut p, &mut s);
    (p, s)
}

#[test]
fn action_index_matches_engine_movement_and_direction_features() {
    let r = 4usize;
    let side = 2 * r + 1;
    let area = side * side;
    let mut enc = Encoder::new(r);
    let (mut moves_checked, mut keep_checked, mut teacher_checked, mut pellet_checked) = (0, 0, 0, 0);
    for seed in [3, 4, 5] {
        for ticks in [3usize, 40, 160] {
            let g = random_walk(seed, ticks);
            let (w, h) = (g.width(), g.height());
            for i in 0..g.animals.len() {
                let a0 = &g.animals[i];
                let legal = legal_mask(&g, i);
                let (p, s) = encode(&mut enc, &g, i);
                // ME_DIR one-hot sits at the engine direction value (0 idle, 1 up, ...).
                assert_eq!(s[ME_DIR + a0.dir as usize], 1.0, "ME_DIR one-hot");
                for a in 0..4usize {
                    let b = DIRF + a * N_DIRF;
                    assert_eq!(s[b + DIR_LEGAL], ((legal >> a) & 1) as f32, "DIR_LEGAL of {a}");
                    if legal & (1 << a) == 0 {
                        continue;
                    }
                    // The crop cell in direction a (planes are [y][x]).
                    let (dx, dy) = DXY[a];
                    let pc = ((r as i32 + dy) as usize) * side + (r as i32 + dx) as usize;
                    let expect_dist = 1.0 - 1.0 / (2.0 * r as f32);
                    assert!((p[plane::MY_DIST * area + pc] - expect_dist).abs() < 1e-6, "MY_DIST next to me in direction {a}");
                    assert!((p[plane::DANGER * area + pc] - s[b + DIR_DANGER]).abs() < 1e-6, "DIR_DANGER group {a} is the danger of the neighbour in DXY[{a}]");
                    let nb = (((a0.y + dy).rem_euclid(h)) * w + (a0.x + dx).rem_euclid(w)) as usize;
                    if g.cells[nb] == cell::PELLET {
                        assert_eq!(p[plane::PELLET * area + pc], 1.0);
                        assert!((s[b + DIR_NEAR_PELLET] - (1.0 - 1.0 / 32.0)).abs() < 1e-6, "pellet next door in direction {a}");
                        pellet_checked += 1;
                    }
                    // Engine: command a + 1 moves by DXY[a] (with wrap) and sets dir a + 1.
                    let mut hgame = g.clone();
                    hgame.enqueue(i, a as u8 + 1);
                    hgame.tick();
                    let an = &hgame.animals[i];
                    if an.captured == a0.captured {
                        assert_eq!((an.x, an.y), ((a0.x + dx).rem_euclid(w), (a0.y + dy).rem_euclid(h)), "seed {seed} tick {} animal {i} action {a}", g.tick);
                        assert_eq!(an.dir as usize, a + 1);
                        moves_checked += 1;
                    }
                    // "Send nothing" when command_for says so: the engine repeats the same move.
                    if command_for(&g, i, a).is_none() {
                        let mut k = g.clone();
                        k.tick();
                        let an = &k.animals[i];
                        if an.captured == a0.captured {
                            assert_eq!((an.x, an.y), ((a0.x + dx).rem_euclid(w), (a0.y + dy).rem_euclid(h)), "nothing sent for {a} must still move by DXY[{a}]");
                            keep_checked += 1;
                        }
                    }
                }
                // Teacher label for "sent nothing" = the move the engine then makes.
                if let Some(t) = teacher_action(&g, i, None) {
                    if t < 4 && legal & (1 << t) != 0 {
                        let mut k = g.clone();
                        k.tick();
                        let an = &k.animals[i];
                        if an.captured == a0.captured {
                            let (dx, dy) = DXY[t];
                            assert_eq!((an.x, an.y), ((a0.x + dx).rem_euclid(w), (a0.y + dy).rem_euclid(h)), "teacher None label {t}");
                            teacher_checked += 1;
                        }
                    }
                }
                assert_eq!(teacher_action(&g, i, Some(action::USE_ITEM)), Some(USE));
            }
        }
    }
    println!("moves {moves_checked}, keep {keep_checked}, teacher-None {teacher_checked}, pellet-neighbours {pellet_checked}");
    assert!(moves_checked > 50 && keep_checked > 10 && teacher_checked > 10 && pellet_checked > 5);
}

/// f16 decode error bound of `symlog(score / 20000) / 4` stored as f16, in points.
fn score_decode(s16: u16) -> (f64, f64) {
    let s = f16_to_f32(s16) as f64;
    let score = 20000.0 * (4.0 * s).exp_m1();
    // Half an f16 ulp at s (normal numbers; s >= 2^-14 for any score >= 1).
    let ulp = if s > 0.0 { 2f64.powi(s.log2().floor() as i32 - 10) } else { 2f64.powi(-24) };
    let err = 80000.0 * (4.0 * s).exp() * ulp / 2.0;
    (score, err)
}

#[derive(Clone, Copy)]
struct Rec {
    score: f64,
    err: f64,
    caged: bool,
    aux: [f32; 4],
    placement: u8,
}

/// Independent replay of a teacher game, following the generator's documented procedure
/// (bots seeded per seat, one `record_prob` draw per bot per tick, shuffled command order):
/// the true score and capture count of every animal at every tick (index = tick).
fn replay_teacher_game(spec: &str, seed_base: i64, index: usize, max_ticks: i32) -> (Vec<Vec<i64>>, Vec<Vec<i32>>, Vec<i64>) {
    use std::time::Duration;
    use zsbots::bot::BotContext;
    use zsbots::obs::{animal_guid, Observation};
    let seed = (seed_base + index as i64) as i32;
    let mut settings = Settings::competition();
    settings.max_ticks = max_ticks;
    let mut rng = Rng64::from_parts(&[seed as u32 as u64, index as u64, 0x5e1f]);
    let mut game = Game::new(&settings, seed);
    let n = game.animals.len();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let registry = zsbot_az::registry();
    let mut bots: Vec<_> = (0..n)
        .map(|i| {
            let mut b = selfplay::make_bot(&registry, spec, Rng64::from_parts(&[seed as u32 as u64, i as u64, zsbots::rng::hash_str(spec)]).next_u64()).unwrap();
            b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() });
            b
        })
        .collect();
    let nicks: Vec<String> = vec![spec.to_string(); n];
    let mut sh = vec![Vec::new(); n];
    let mut ch = vec![Vec::new(); n];
    let push = |g: &Game, sh: &mut Vec<Vec<i64>>, ch: &mut Vec<Vec<i32>>| {
        for (i, a) in g.animals.iter().enumerate() {
            sh[i].push(a.score as i64);
            ch[i].push(a.captured);
        }
    };
    push(&game, &mut sh, &mut ch);
    game.tick();
    push(&game, &mut sh, &mut ch);
    let mut order: Vec<usize> = (0..n).collect();
    while !game.game_over {
        assert_eq!(sh[0].len() as i32, game.tick + 1, "history index = tick");
        let obs = Observation::from_game(&game, &ids, &nicks);
        let mut cmds = vec![None; n];
        for i in 0..n {
            cmds[i] = bots[i].act(&obs, Duration::from_millis(150));
            let _ = rng.next_f64(); // the generator's record_prob draw
        }
        rng.shuffle(&mut order);
        for &i in &order {
            if let Some(c) = cmds[i] {
                game.enqueue(i, c);
            }
        }
        game.tick();
        push(&game, &mut sh, &mut ch);
    }
    let finals = game.animals.iter().map(|a| a.score as i64).collect();
    (sh, ch, finals)
}

/// The generator's aux targets for history `sh`/`ch`, sample at tick `t`, animal `i`.
fn aux_of(sh: &[Vec<i64>], ch: &[Vec<i32>], i: usize, t: usize) -> [f32; 4] {
    let last = sh[0].len() - 1;
    let at = |h: usize| (t + h).min(last);
    let g20 = (sh[i][at(20)] - sh[i][t]) as f64;
    let g100 = (sh[i][at(100)] - sh[i][t]) as f64;
    let sym = |x: f64| x.signum() * x.abs().ln_1p();
    // Discounted points to come, summed forwards (the generator works backwards).
    let ret: f64 = (t..sh[i].len() - 1).map(|u| (sh[i][u + 1] - sh[i][u]) as f64 / POINTS * GAMMA.powi((u - t) as i32)).sum();
    [(sym(g20 / 500.0) / 5.0) as f32, (sym(g100 / 500.0) / 5.0) as f32, (ch[i][at(20)] > ch[i][t]) as u8 as f32, ret as f32]
}

/// Runs `games` teacher games and checks the stored targets against (a) an independent replay
/// of each game and (b) the recorded inputs themselves.
fn check_teacher_targets(spec: &str, seed_base: i64, games: usize, max_ticks: i32) -> (usize, usize, usize, usize) {
    let out = scratch(&format!("aux-{}", spec.replace(':', "_")));
    let cfg = GenConfig {
        games,
        threads: 2,
        seed_base,
        teacher: Some(spec.to_string()),
        radius: 2,
        record_prob: 1.0,
        max_ticks: Some(max_ticks),
        ..GenConfig::default()
    };
    let summaries = selfplay::run(&cfg, &out, zsbot_az::registry).expect("teacher generation");
    assert_eq!(summaries.len(), games);
    let (mut gain_ok, mut alt_bad, mut cap_events, mut checked) = (0usize, 0usize, 0usize, 0usize);
    for g in 0..games {
        let (s, meta) = Samples::read(&selfplay::shard_path(&out, g)).expect("shard");
        let summary = &meta["game"];
        let scores: Vec<i64> = summary["scores"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let places: Vec<usize> = summary["places"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let n = scores.len();
        // Places follow the scores (engine ranking; equal scores excepted).
        for i in 0..n {
            for j in 0..n {
                if scores[i] > scores[j] {
                    assert!(places[i] < places[j], "places {places:?} vs scores {scores:?}");
                }
            }
        }
        // (a) Independent replay: same final scores => same game; then every stored target must
        // be exactly the replay's, and every recorded score input must be that animal's score.
        let (sh, ch, finals) = replay_teacher_game(spec, seed_base, g, max_ticks);
        assert_eq!(finals, scores, "replay does not reproduce game {g}");
        let (mut exact, mut off_by_one_differs) = (0usize, 0usize);
        let mut by: BTreeMap<(usize, i32), Rec> = BTreeMap::new();
        for k in 0..s.len() {
            let [gi, tick, animal, source] = s.meta_of(k);
            assert_eq!((gi as usize, source), (g, 1));
            let sc = &s.scalars[k * N_SCALARS..(k + 1) * N_SCALARS];
            let (score, err) = score_decode(sc[ME_SCORE]);
            let caged = f16_to_f32(sc[ME_CAGED]) == 1.0;
            let aux = [s.aux[4 * k], s.aux[4 * k + 1], s.aux[4 * k + 2], s.aux[4 * k + 3]];
            let (i, t) = (animal as usize, tick as usize);
            let want = aux_of(&sh, &ch, i, t);
            assert_eq!(aux[..3], want[..3], "aux targets of animal {i} at tick {t}");
            assert!((aux[3] - want[3]).abs() < 1e-4, "return of animal {i} at tick {t}: {} vs {}", aux[3], want[3]);
            if t + 1 < sh[0].len() && aux != aux_of(&sh, &ch, i, t + 1) {
                off_by_one_differs += 1;
            }
            assert!((score - sh[i][t] as f64).abs() <= err + 0.5, "inputs of sample (animal {i}, tick {t}) show score {score:.1}, animal {i} had {}", sh[i][t]);
            exact += 1;
            let prev = by.insert((animal as usize, tick), Rec { score, err, caged, aux, placement: s.placement[k] });
            assert!(prev.is_none(), "duplicate sample animal {animal} tick {tick}");
        }
        println!("{spec} game {g}: {exact} samples match the replay exactly; {off_by_one_differs} would differ one tick off");
        assert!(off_by_one_differs * 4 > exact, "the replay check would not see an off-by-one");
        let last_obs = max_ticks - 1;
        for i in 0..n {
            // Every observed tick 1..=max_ticks-1 is recorded with record_prob = 1.
            for t in 1..=last_obs {
                assert!(by.contains_key(&(i, t)), "missing animal {i} tick {t}");
            }
            // Value target: the final place of this very animal.
            for t in 1..=last_obs {
                assert_eq!(by[&(i, t)].placement as usize, places[i].min(3), "placement target of animal {i}");
            }
            // (Perspective is checked per sample above: the score input of every sample is the
            // replayed score of the animal its targets belong to.)
            // (b) Without the replay: the gain targets read back from the recorded inputs.
            for t in 1..=(last_obs - 21) {
                let (a, b, c) = (by[&(i, t)], by[&(i, t + 20)], by[&(i, t + 21)]);
                let stored = a.aux[0] as f64;
                let gain_stored = stored.signum() * 500.0 * (5.0 * stored.abs()).exp_m1();
                let gain_dec = b.score - a.score;
                let tol = a.err + b.err + 1.0;
                assert!(
                    (gain_stored - gain_dec).abs() <= tol,
                    "gain20 target of animal {i} at tick {t}: stored {gain_stored:.1}, inputs say {gain_dec:.1} (tol {tol:.1})"
                );
                gain_ok += 1;
                // The same check one tick off must fail often (the check has teeth).
                let b1 = by[&(i, t + 1)];
                if (gain_stored - (c.score - b1.score)).abs() > c.err + b1.err + 1.0 {
                    alt_bad += 1;
                }
                if a.aux[2] == 1.0 {
                    checked += 1; // positive capture targets (verified exactly against the replay)
                }
                let _ = a.caged;
            }
            cap_events += (ch[i].last().copied().unwrap_or(0)) as usize;
            // gain100 over the full window where it fits.
            for t in 1..=(last_obs - 100) {
                let (a, b) = (by[&(i, t)], by[&(i, t + 100)]);
                let stored = a.aux[1] as f64;
                let gain_stored = stored.signum() * 500.0 * (5.0 * stored.abs()).exp_m1();
                assert!((gain_stored - (b.score - a.score)).abs() <= a.err + b.err + 1.0, "gain100 target of animal {i} at tick {t}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&out);
    (gain_ok, alt_bad, cap_events, checked)
}

#[test]
fn teacher_shard_targets_align_with_recorded_observations() {
    // Greedy: scores grow (gain alignment has teeth); random: many captures.
    let (ok, alt_bad, caps, n) = check_teacher_targets("builtin:greedy", 4242, 2, 320);
    println!("greedy: {ok} gain20 targets match the inputs, {alt_bad} would not one tick off; {caps} captures, {n} positive capture targets");
    assert!(alt_bad * 5 > ok, "one-tick-off alignment should fail often ({alt_bad}/{ok})");
    let (ok, alt_bad, caps, n) = check_teacher_targets("builtin:random", 5252, 2, 400);
    println!("random: {ok} gain20 targets match the inputs, {alt_bad} would not one tick off; {caps} captures, {n} positive capture targets");
    assert!(caps >= 3 && n > 0, "too few captures to test the capture target ({caps})");
}

/// Value of animal `i` = 0.1 * (i + 1) - 0.25 everywhere, uniform priors.
struct PerAnimal;
impl Evaluator for PerAnimal {
    fn evaluate(&mut self, _g: &Game, animals: &[usize], out: &mut [Eval]) {
        for (k, &i) in animals.iter().enumerate() {
            out[k] = Eval { prior: [0.2; 5], value: 0.1 * (i as f32 + 1.0) - 0.25, ret: 0.0 };
        }
    }
}

#[test]
fn search_backs_up_each_searchers_own_value() {
    let g = random_walk(8, 30);
    for searchers in [vec![2usize, 0, 3], vec![3, 2, 1, 0], vec![1]] {
        let mut s = Search::new(SearchConfig { sims: 80, max_depth: 6, ..SearchConfig::default() }, 5);
        let r = s.run(&g, &searchers, &mut PerAnimal, false);
        assert_eq!(r.roots.len(), searchers.len());
        for (k, &i) in searchers.iter().enumerate() {
            let root = &r.roots[k];
            assert_eq!(root.animal, i);
            let want = 0.1 * (i as f32 + 1.0) - 0.25;
            assert!((root.value - want).abs() < 1e-6, "root value of animal {i}");
            for a in 0..5 {
                if root.visits[a] > 0 {
                    assert!((root.q[a] - want).abs() < 1e-5, "searchers {searchers:?}: animal {i} action {a} Q {} != own value {want}", root.q[a]);
                }
            }
            assert_eq!(root.visits.iter().sum::<u32>() as usize, r.sims);
        }
    }
}

#[test]
fn temperature_sampling_follows_visit_powers() {
    let root = RootStats { animal: 0, visits: [10, 30, 7, 60, 0], q: [0.0; 5], prior: [0.0; 5], value: 0.0, ret: 0.0, legal: 0b01011 };
    // Action 2 is visited but illegal: never sampled; the policy target keeps raw visits.
    let mut rng = Rng64::new(11);
    for (temp, want) in [(1.0f32, [10.0f64, 30.0, 0.0, 60.0]), (0.5, [100.0, 900.0, 0.0, 3600.0])] {
        let mut cnt = [0usize; 5];
        let n = 200_000;
        for _ in 0..n {
            cnt[root.sample(temp, &mut rng)] += 1;
        }
        let total: f64 = want.iter().sum();
        for a in 0..4 {
            let p = cnt[a] as f64 / n as f64;
            assert!((p - want[a] / total).abs() < 0.005, "T={temp} action {a}: {p} vs {}", want[a] / total);
        }
        assert_eq!(cnt[2] + cnt[4], 0);
    }
    assert_eq!(root.sample(0.0, &mut rng), 3);
    let p = root.policy();
    assert!((p[2] - 7.0 / 107.0).abs() < 1e-6, "policy target = raw visit distribution");
}

/// Peaked prior; value prefers moving right.
struct Peaked;
impl Evaluator for Peaked {
    fn evaluate(&mut self, g: &Game, animals: &[usize], out: &mut [Eval]) {
        for (k, &i) in animals.iter().enumerate() {
            let v = if g.animals[i].dir == 4 { 0.3 } else { 0.0 };
            out[k] = Eval { prior: [0.55, 0.15, 0.15, 0.15, 0.0], value: v, ret: 0.0 };
        }
    }
}

#[test]
fn noise_changes_only_requested_searches() {
    let mut settings = Settings::competition();
    settings.number_of_bots = 1;
    let mut g = Game::new(&settings, 17);
    g.tick();
    // Walk out of the cage to a cell with at least 3 legal moves.
    let mut rng = Rng64::new(2);
    for _ in 0..300 {
        if (legal_mask(&g, 0) & 0xf).count_ones() >= 3 && !g.animals[0].on_spawn() {
            break;
        }
        let legal = legal_mask(&g, 0) & 0xf;
        let moves: Vec<usize> = (0..4).filter(|a| legal & (1 << a) != 0).collect();
        g.enqueue(0, moves[rng.below(moves.len() as u64) as usize] as u8 + 1);
        g.tick();
    }
    assert!((legal_mask(&g, 0) & 0xf).count_ones() >= 3);
    let cfg = SearchConfig { sims: 64, max_depth: 4, dirichlet_alpha: 0.5, dirichlet_frac: 0.25, ..SearchConfig::default() };
    let run = |seed: u64, noise: bool| {
        let mut s = Search::new(cfg.clone(), seed);
        s.run(&g, &[0], &mut Peaked, noise).roots[0].clone()
    };
    let base = run(1, false);
    for seed in 2..6 {
        assert_eq!(run(seed, false).visits, base.visits, "no-noise search must not depend on the search seed");
    }
    let noisy: Vec<[u32; 5]> = (1..9).map(|seed| run(seed, true).visits).collect();
    assert!(noisy.iter().any(|v| *v != base.visits), "noise had no effect: {noisy:?}");
    // The recorded prior is the network's (normalised over legal), not the noised one.
    let r = run(3, true);
    let legal = legal_mask(&g, 0);
    let raw = [0.55f32, 0.15, 0.15, 0.15, 0.0];
    for a in 0..5 {
        assert!((r.prior[a] - raw[a]).abs() < 1e-6 || legal & (1 << a) == 0);
    }
}

/// Value depends on where the animal is, so Q depends on the paths taken below the root.
struct PositionValue;
impl Evaluator for PositionValue {
    fn evaluate(&mut self, g: &Game, animals: &[usize], out: &mut [Eval]) {
        for (k, &i) in animals.iter().enumerate() {
            let a = &g.animals[i];
            out[k] = Eval { prior: [0.4, 0.3, 0.2, 0.1, 0.0], value: ((a.x * 7 + a.y * 3) % 11) as f32 / 11.0 - 0.5, ret: 0.0 };
        }
    }
}

/// Probe through RNG consumption (the maps have no dead ends, so a single-move root does not
/// exist). In a 1-bot game the search RNG is used only by the Dirichlet draws: there is no
/// non-searcher to roll out and shuffling one animal draws nothing. Root noise consumes a
/// number of draws that depends only on the seed and the root's legal-move count; noise below
/// the root would also draw at every expansion, i.e. depend on the whole tree. So two searches
/// from different roots with the same legal-move count must leave the RNG in the same state,
/// seen through an identical next (noised) search.
#[test]
fn noise_is_applied_only_at_the_root() {
    let mut settings = Settings::competition();
    settings.number_of_bots = 1;
    let mut g = Game::new(&settings, 17);
    g.tick();
    let mut rng = Rng64::new(3);
    let mut roots: BTreeMap<u32, Vec<Game>> = BTreeMap::new();
    while !g.game_over && g.tick < 800 {
        let legal = legal_mask(&g, 0);
        if g.tick % 20 == 0 && !g.animals[0].on_spawn() && g.animals[0].held.is_none() {
            roots.entry(legal.count_ones()).or_default().push(g.clone());
        }
        let l4 = legal & 0xf;
        let moves: Vec<usize> = (0..4).filter(|m| l4 & (1 << m) != 0).collect();
        g.enqueue(0, moves[rng.below(moves.len() as u64) as usize] as u8 + 1);
        g.tick();
    }
    let cfg = SearchConfig { sims: 200, max_depth: 8, dirichlet_alpha: 0.3, dirichlet_frac: 0.5, ..SearchConfig::default() };
    let probe = |first: &Game, noise: bool, target: &Game| {
        let mut s = Search::new(cfg.clone(), 9);
        s.run(first, &[0], &mut PositionValue, noise);
        let first_tree = s.tree_size(0);
        let r = s.run(target, &[0], &mut PositionValue, true).roots[0].clone();
        (r.visits, r.q, first_tree)
    };
    let (mut pairs, mut trees) = (0, Vec::new());
    for (count, gs) in &roots {
        if *count < 2 || gs.len() < 3 {
            continue;
        }
        let target = &gs[gs.len() - 1];
        let (v0, q0, t0) = probe(&gs[0], true, target);
        trees.push(t0);
        for other in &gs[1..gs.len() - 1] {
            let (v, q, t) = probe(other, true, target);
            trees.push(t);
            assert_eq!((v, q), (v0, q0), "RNG state after a noised search depends on the tree below the root ({count} legal moves)");
            pairs += 1;
        }
        // Control: a first search without noise draws nothing; the probe must see the difference.
        let (vc, qc, _) = probe(&gs[0], false, target);
        assert!(vc != v0 || qc != q0, "control: the probe does not see the RNG state");
    }
    println!("{pairs} root pairs compared; first-search tree sizes {}..{}", trees.iter().min().unwrap(), trees.iter().max().unwrap());
    assert!(pairs >= 5);
}

/// IEEE half -> f64 by the definition.
fn f16_reference(h: u16) -> f64 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f64;
    match e {
        0 => sign * 2f64.powi(-14) * m / 1024.0,
        31 => {
            if m == 0.0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * 2f64.powi(e - 15) * (1.0 + m / 1024.0),
    }
}

#[test]
fn f16_conversion_is_ieee() {
    for h in 0..=u16::MAX {
        let want = f16_reference(h);
        let got = f16_to_f32(h) as f64;
        if want.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(got, want, "{h:#06x}");
        }
    }
    // Encoding: nearest representable half, ties to even (what numpy's float16 does).
    let mut table: Vec<(f64, u16)> = (0..0x7c00u16).map(|h| (f16_reference(h), h)).collect();
    table.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rng = Rng64::new(99);
    for k in 0..200_000 {
        let mag = 10f64.powf(rng.next_f64() * 14.0 - 9.0); // 1e-9 .. 1e5
        let x = (if k % 2 == 0 { mag } else { -mag }) as f32;
        let ax = (x as f64).abs();
        let got = f32_to_f16(x);
        let want = if ax >= 65520.0 {
            0x7c00
        } else {
            let i = table.partition_point(|e| e.0 < ax);
            let hi = table[i.min(table.len() - 1)];
            let lo = table[i.saturating_sub(1)];
            let (dl, dh) = (ax - lo.0, hi.0 - ax);
            if dl < dh || (dl == dh && lo.1 & 1 == 0) {
                lo.1
            } else {
                hi.1
            }
        } | if x < 0.0 { 0x8000 } else { 0 };
        assert_eq!(got, want, "f32_to_f16({x:e})");
    }
}
