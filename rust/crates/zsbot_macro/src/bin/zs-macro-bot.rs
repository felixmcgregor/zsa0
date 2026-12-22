//! `zs-macro-bot <spec>`: serves the `macro` bot (or any builtin) over the stdio protocol of
//! `docs/BOT_PROTOCOL.md`, for the arena's `stdio:` players and `dotnet/SignalRShim` on the
//! real engine, e.g. `zs-macro-bot macro` or `zs-macro-bot macro:iters=150`.

fn main() {
    let code = zsbots::stdio::cli_main(std::env::args().collect(), zsbot_macro::registry());
    std::process::exit(code);
}
