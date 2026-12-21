//! `zs-bot <builtin spec>`: serves an in-process bot over the stdio protocol of
//! `docs/BOT_PROTOCOL.md` (for the arena's `stdio:` players and for `dotnet/SignalRShim` on the
//! real engine). See `zs-bot --help`.

fn main() {
    let code = zsbots::stdio::cli_main(std::env::args().collect(), zsbots::bots::Registry::with_builtins());
    std::process::exit(code);
}
