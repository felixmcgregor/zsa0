//! External bots that crash, hang, print garbage or leave processes behind must never hang the
//! arena, and must be recorded as failed (or, for garbage around valid replies, counted).
//! Ctrl-C (SIGINT) must stop `zs-arena` and kill its bots' process groups.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use zsbots::arena::{play_game, ArenaConfig, PlayerSpec, TimingMode};
use zsbots::bots::Registry;
use zsbots::shadow::run_shadow;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("zsbots-test-{}-{}", std::process::id(), name));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn alive(pid: i32) -> bool {
    // A zombie still has a /proc entry; count it as dead.
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => !stat
            .rsplit(')')
            .next()
            .is_some_and(|rest| rest.trim_start().starts_with('Z')),
        Err(_) => false,
    }
}

fn read_pid(path: &Path) -> Option<i32> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

const OK_BOT: &str = r#"read init; echo '{"type":"ready","name":"shbot"}'; while read line; do case "$line" in *'"end"'*) exit 0;; esac; t=$(printf '%s\n' "$line" | sed -n 's/.*"tick":\([0-9]*\).*/\1/p'); echo "{\"type\":\"action\",\"tick\":$t,\"action\":4}"; done"#;
const CRASH_BOT: &str = r#"read init; echo '{"type":"ready","name":"crash"}'; n=0; while read line; do n=$((n+1)); [ $n -gt 3 ] && exit 3; echo '{"type":"action","action":1}'; done"#;
const SILENT_BOT: &str = "echo $$ > \"$ZS_ARENA_WORKDIR/pid\"; sleep 1000";
const HANG_BOT: &str = r#"echo $$ > "$ZS_ARENA_WORKDIR/pid"; read init; echo '{"type":"ready","name":"hang"}'; read l; echo '{"type":"action","action":1}'; sleep 1000"#;
const GARBAGE_BOT: &str = r#"read init; echo 'hello there'; echo '{"type":"ready","name":"garbage"}'; while read line; do echo 'not json'; echo '{"type":"nonsense"}'; echo '[1,2]'; head -c 5000000 /dev/zero | tr '\0' 'x'; echo; echo '{"type":"action","action":9}'; done"#;
const ORPHAN_BOT: &str = r#"read init; echo '{"type":"ready","name":"orphan"}'; sleep 1000 & echo $! > "$ZS_ARENA_WORKDIR/bg.pid"; while read line; do echo '{"type":"action","action":2}'; done"#;

fn cfg(players: &[String], out: &Path) -> ArenaConfig {
    let mut cfg = ArenaConfig {
        players: players.iter().map(|p| PlayerSpec::parse(p).unwrap()).collect(),
        timing: TimingMode::Model,
        tick_ms: 20,
        out: Some(out.to_path_buf()),
        ready_timeout: Duration::from_secs(2),
        reply_timeout: Duration::from_millis(800),
        quiet: true,
        ..ArenaConfig::default()
    };
    cfg.settings.max_ticks = 25;
    cfg
}

#[test]
fn crash_and_hang_fail_without_hanging_the_arena() {
    let out = scratch("crash");
    let players = vec![
        format!("stdio:crash={CRASH_BOT}"),
        format!("stdio:silent={SILENT_BOT}"),
        format!("stdio:hang={HANG_BOT}"),
        format!("stdio:ok={OK_BOT}"),
    ];
    let started = Instant::now();
    let r = play_game(&cfg(&players, &out), &Registry::with_builtins(), 0, 3).unwrap();
    let wall = started.elapsed();
    // Ready timeout (2 s, waited for in parallel) + one reply timeout (0.8 s) + 25 short ticks.
    assert!(wall < Duration::from_secs(8), "took {wall:?}");
    assert_eq!(r.ticks, 25);

    let crash = &r.seats[0];
    assert!(crash.failed, "{crash:?}");
    assert!(crash.failure.as_deref().unwrap().contains("exit status: 3"), "{crash:?}");
    assert_eq!(crash.answered, 3);

    let silent = &r.seats[1];
    assert!(silent.failed);
    assert!(silent.failure.as_deref().unwrap().contains("start-up"), "{silent:?}");
    assert_eq!(silent.states, 0);

    let hang = &r.seats[2];
    assert!(hang.failed);
    assert!(hang.failure.as_deref().unwrap().contains("no 'action'"), "{hang:?}");
    assert_eq!(hang.answered, 1);

    let ok = &r.seats[3];
    assert!(!ok.failed, "{ok:?}");
    assert_eq!(ok.answered, 24);

    // Killed: the shells and their `sleep` children.
    for seat in [1, 2] {
        let pid = read_pid(&out.join(format!("work/g0000_s{seat}/pid"))).expect("pid file");
        assert!(!alive(pid), "seat {seat} process {pid} still alive");
    }
    assert_eq!(zsbots::sys::registered_child_groups(), 0);
}

#[test]
fn garbage_is_ignored_and_grandchildren_are_killed() {
    let out = scratch("garbage");
    let players = vec![
        format!("stdio:garbage={GARBAGE_BOT}"),
        format!("stdio:orphan={ORPHAN_BOT}"),
        "builtin:greedy".to_string(),
        "stdio:gone=true".to_string(),
    ];
    let mut c = cfg(&players, &out);
    c.settings.max_ticks = 8;
    c.reply_timeout = Duration::from_secs(3);
    let started = Instant::now();
    let r = play_game(&c, &Registry::with_builtins(), 0, 4).unwrap();
    assert!(started.elapsed() < Duration::from_secs(20));

    let garbage = &r.seats[0];
    assert!(!garbage.failed, "{garbage:?}");
    assert_eq!(garbage.answered, 7);
    assert_eq!(garbage.commands, 0, "action 9 is invalid and must count as nothing");
    assert!(garbage.garbage_lines >= 7 * 4, "{garbage:?}");

    let orphan = &r.seats[1];
    assert!(!orphan.failed, "{orphan:?}");
    let bg = read_pid(&out.join("work/g0000_s1/bg.pid")).expect("bg pid");
    assert!(!alive(bg), "background child {bg} survived the game");

    let gone = &r.seats[3];
    assert!(gone.failed && gone.states == 0, "{gone:?}");
}

/// A bot that answers every state twice stays matched to its states: the second answer is
/// recognised as stale by its tick and skipped.
#[test]
fn double_replies_are_skipped_as_stale() {
    let out = scratch("double");
    let double = r#"read init; echo '{"type":"ready","name":"double"}'; while read line; do t=$(printf '%s\n' "$line" | sed -n 's/.*"tick":\([0-9]*\).*/\1/p'); a=$((t % 4 + 1)); echo "{\"type\":\"action\",\"tick\":$t,\"action\":$a}"; echo "{\"type\":\"action\",\"tick\":$t,\"action\":5}"; done"#;
    let players = vec![format!("stdio:double={double}"), format!("stdio:ok={OK_BOT}")];
    let mut c = cfg(&players, &out);
    c.timing = TimingMode::Fixed;
    let r = play_game(&c, &Registry::with_builtins(), 0, 6).unwrap();
    let d = &r.seats[0];
    assert!(!d.failed, "{d:?}");
    assert_eq!((d.answered, d.commands), (24, 24));
    // Taken for the next state, a duplicate would show up as a tick mismatch.
    assert!(d.stale_replies >= 23, "{d:?}");
    assert_eq!(d.tick_mismatches, 0, "{d:?}");
    let ok = &r.seats[1];
    assert_eq!((ok.answered, ok.tick_mismatches, ok.stale_replies), (24, 0, 0), "{ok:?}");
}

#[test]
fn missing_command_fails_cleanly() {
    let out = scratch("missing");
    let players = vec![
        "stdio:nope=/nonexistent/bot --flag".to_string(),
        "builtin:random".to_string(),
    ];
    let r = play_game(&cfg(&players, &out), &Registry::with_builtins(), 0, 5).unwrap();
    assert!(r.seats[0].failed);
    assert!(!r.seats[1].failed);
}

/// The Rust stdio server and the external driver round-trip a bot exactly: zs-bot running
/// `greedy` makes the same decisions as the in-process `greedy` on the same observations.
#[test]
fn zs_bot_over_stdio_matches_in_process_bot() {
    let out = scratch("stdio");
    let zs_bot = env!("CARGO_BIN_EXE_zs-bot");
    let mut c = ArenaConfig {
        players: vec![
            PlayerSpec::parse(&format!("stdio:zsgreedy={zs_bot} builtin:greedy")).unwrap(),
            PlayerSpec::parse("builtin:refbot").unwrap(),
            PlayerSpec::parse(&format!("stdio:zsgreedy={zs_bot} builtin:greedy")).unwrap(),
            PlayerSpec::parse("builtin:random").unwrap(),
        ],
        seeds: vec![21, 22],
        out: Some(out.clone()),
        quiet: true,
        ..ArenaConfig::default()
    };
    c.settings.max_ticks = 300;
    let shadow = PlayerSpec::parse("builtin:greedy").unwrap();
    let games = run_shadow(&c, &Registry::with_builtins(), &shadow, &[0, 2]).unwrap();
    assert_eq!(games.len(), 2);
    for g in &games {
        for s in &g.seats {
            assert_eq!(s.compared, 299, "{s:?}");
            assert_eq!(s.agreed, s.compared, "{s:?}");
        }
    }
}

/// SIGINT stops zs-arena promptly and takes the bots' process groups down with it.
#[test]
fn sigint_kills_external_bots() {
    let out = scratch("sigint");
    let arena = env!("CARGO_BIN_EXE_zs-arena");
    // A well-behaved but slow bot (answers after 50 ms) that also leaves a background child.
    let bot = r#"echo $$ > "$ZS_ARENA_WORKDIR/pid"; sleep 1000 & echo $! > "$ZS_ARENA_WORKDIR/bg.pid"; read init; echo '{"type":"ready","name":"slowsh"}'; while read line; do sleep 0.05; echo '{"type":"action","action":3}'; done"#;
    let mut child = Command::new(arena)
        .args([
            "--players",
            &format!("stdio:a={bot}"),
            &format!("stdio:b={bot}"),
            "builtin:greedy",
            "builtin:random",
            "--games",
            "3",
            "--jobs",
            "1",
            "--seed",
            "9",
            "--out",
        ])
        .arg(&out)
        .arg("--quiet")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    // Wait until both bots of game 0 are up.
    let deadline = Instant::now() + Duration::from_secs(20);
    let pid_files: Vec<PathBuf> = (0..2)
        .flat_map(|s| {
            [
                out.join(format!("work/g0000_s{s}/pid")),
                out.join(format!("work/g0000_s{s}/bg.pid")),
            ]
        })
        .collect();
    while pid_files.iter().any(|p| read_pid(p).is_none()) {
        assert!(Instant::now() < deadline, "bots did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(500));
    let pids: Vec<i32> = pid_files.iter().map(|p| read_pid(p).unwrap()).collect();
    assert!(pids.iter().all(|&p| alive(p)));
    Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap();
    let stop_deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < stop_deadline, "zs-arena did not stop after SIGINT");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.code(), Some(130));
    for pid in pids {
        assert!(!alive(pid), "process {pid} survived SIGINT");
    }
    // No game was finished, so no result line was written.
    let results = std::fs::read_to_string(out.join("results.jsonl")).unwrap_or_default();
    assert!(results.trim().is_empty());
}
