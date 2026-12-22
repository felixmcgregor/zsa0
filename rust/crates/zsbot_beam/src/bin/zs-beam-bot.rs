//! `zs-beam-bot <spec>`: serves a bot (normally `beam[:k=v,...]`) over the stdio protocol of
//! `docs/BOT_PROTOCOL.md`, for the arena's `stdio:` players and `dotnet/SignalRShim`.

fn main() {
    let code = zsbots::stdio::cli_main(std::env::args().collect(), zsbot_beam::registry());
    std::process::exit(code);
}
