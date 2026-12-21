//! Process plumbing for the arena (Linux): a stop flag set by SIGINT / SIGTERM / SIGHUP, and a
//! registry of child process groups so that every external bot can be killed, including the
//! processes it started itself (`sh -c` keeps its command as a child).
//!
//! The first signal only sets [`stop_requested`]; game loops notice it within a tick, end their
//! games and kill their bots. A second signal kills every registered child process group with
//! SIGKILL right in the handler (`kill` is async-signal-safe) and exits with status 130.
//!
//! If the arena itself is killed with SIGKILL nothing can run; its external bots then see EOF on
//! stdin, which the protocol defines as "exit".

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};

mod ffi {
    extern "C" {
        pub fn kill(pid: i32, sig: i32) -> i32;
        pub fn signal(signum: i32, handler: usize) -> usize;
        pub fn _exit(status: i32) -> !;
    }
}

pub const SIGHUP: i32 = 1;
pub const SIGINT: i32 = 2;
pub const SIGKILL: i32 = 9;
pub const SIGTERM: i32 = 15;

static STOP: AtomicBool = AtomicBool::new(false);
static SIGNALS: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);

const SLOTS: usize = 512;
#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_SLOT: AtomicI32 = AtomicI32::new(0);
static CHILD_GROUPS: [AtomicI32; SLOTS] = [EMPTY_SLOT; SLOTS];

/// True once SIGINT / SIGTERM / SIGHUP arrived (or [`request_stop`] was called).
pub fn stop_requested() -> bool {
    STOP.load(Ordering::Relaxed)
}

pub fn request_stop() {
    STOP.store(true, Ordering::Relaxed);
}

extern "C" fn on_signal(_signum: i32) {
    if SIGNALS.fetch_add(1, Ordering::SeqCst) >= 1 {
        kill_all_children();
        unsafe { ffi::_exit(130) };
    }
    STOP.store(true, Ordering::SeqCst);
}

/// Installs the SIGINT / SIGTERM / SIGHUP handlers (idempotent).
pub fn install_signal_handlers() {
    if INSTALLED.swap(true, Ordering::SeqCst) {
        return;
    }
    let handler = on_signal as extern "C" fn(i32) as usize;
    unsafe {
        ffi::signal(SIGINT, handler);
        ffi::signal(SIGTERM, handler);
        ffi::signal(SIGHUP, handler);
    }
}

/// Remembers a child process group; returns the slot to pass to [`unregister_child_group`].
pub fn register_child_group(pgid: i32) -> Option<usize> {
    for (slot, entry) in CHILD_GROUPS.iter().enumerate() {
        if entry
            .compare_exchange(0, pgid, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Some(slot);
        }
    }
    None
}

pub fn unregister_child_group(slot: usize) {
    if let Some(entry) = CHILD_GROUPS.get(slot) {
        entry.store(0, Ordering::SeqCst);
    }
}

/// Sends `signal` to every process in group `pgid`. Only call this while the group leader has
/// not been reaped yet (then the id cannot have been reused).
pub fn kill_group(pgid: i32, signal: i32) -> bool {
    pgid > 1 && unsafe { ffi::kill(-pgid, signal) } == 0
}

/// Async-signal-safe: SIGKILL to every registered group.
pub fn kill_all_children() {
    for entry in CHILD_GROUPS.iter() {
        let pgid = entry.load(Ordering::SeqCst);
        if pgid > 1 {
            unsafe { ffi::kill(-pgid, SIGKILL) };
        }
    }
}

/// Number of currently registered child groups (for tests and diagnostics).
pub fn registered_child_groups() -> usize {
    CHILD_GROUPS
        .iter()
        .filter(|e| e.load(Ordering::Relaxed) != 0)
        .count()
}
