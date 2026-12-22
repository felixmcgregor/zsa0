//! `zs-tournament-bot <spec>`: serves any bot of the tournament registry over the stdio protocol
//! of `docs/BOT_PROTOCOL.md` (arena `stdio:` players, `dotnet/SignalRShim` on the real engine).

fn main() {
    let code = zsbots::stdio::cli_main(std::env::args().collect(), zsbot_tournament::registry());
    std::process::exit(code);
}
