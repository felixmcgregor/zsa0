//! Enables the batched self-play driver (`cfg(zsaz_selfplay)`) when `zsbot_az::selfplay` has
//! the evaluator hook (`pub fn run_with`, see docs/GPU.md "The self-play hook"). Until then the
//! crate builds without it: the queue, the evaluator, the search benchmark and the parity run
//! work either way. `ZSAZ_SELFPLAY=0` / `=1` overrides the detection.

use std::path::Path;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(zsaz_selfplay)");
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../zsbot_az/src/selfplay.rs");
    println!("cargo::rerun-if-changed={}", src.display());
    println!("cargo::rerun-if-env-changed=ZSAZ_SELFPLAY");
    let detected = std::fs::read_to_string(&src).map(|s| s.contains("pub fn run_with")).unwrap_or(false);
    let enabled = match std::env::var("ZSAZ_SELFPLAY").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => detected,
    };
    if enabled {
        println!("cargo::rustc-cfg=zsaz_selfplay");
    }
}
