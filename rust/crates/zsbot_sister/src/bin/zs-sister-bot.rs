//! `zs-sister-bot [spec] [options]`: serves a bot (default `builtin:sister-rs`) over the stdio
//! protocol of `docs/BOT_PROTOCOL.md`, for the arena's `stdio:` players and for
//! `dotnet/SignalRShim` on the real engine. Same options as `zs-bot`.
//!
//! Seed: `--seed N` or a `seed=N` spec parameter if given; otherwise, under the arena (which sets
//! `ZS_ARENA_SEED`/`ZS_ARENA_GAME`/`ZS_ARENA_SEAT`), one derived from those, so every seat and
//! game gets its own reproducible stream; otherwise (real engine) a random one, as the C# bot's
//! unseeded `Random`/hash codes are.

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    // Default spec when no positional argument is given (options with a value are skipped).
    let mut has_spec = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--settings" | "--max-ticks" | "--budget-ms" | "--seed" => i += 1,
            "--list" | "-h" | "--help" => has_spec = true,
            a if !a.starts_with('-') => has_spec = true,
            _ => {}
        }
        i += 1;
    }
    if !has_spec {
        args.insert(1, "builtin:sister-rs".to_string());
    }
    if !args.iter().any(|a| a == "--seed") {
        let env = |k: &str| std::env::var(k).ok();
        let seed = match (env("ZS_ARENA_SEED"), env("ZS_ARENA_GAME"), env("ZS_ARENA_SEAT")) {
            (None, None, None) => {
                let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
                zsbots::rng::mix64(t ^ ((std::process::id() as u64) << 32))
            }
            (s, g, p) => zsbots::rng::Rng64::from_parts(&[
                zsbots::rng::hash_str(&s.unwrap_or_default()),
                zsbots::rng::hash_str(&g.unwrap_or_default()),
                zsbots::rng::hash_str(&p.unwrap_or_default()),
                0x5157_e7b0,
            ])
            .next_u64(),
        };
        args.push("--seed".to_string());
        args.push(seed.to_string());
    }
    let code = zsbots::stdio::cli_main(args, zsbot_sister::registry());
    std::process::exit(code);
}
