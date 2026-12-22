//! `zs-uct-bot <spec>`: serves `uct` (or any builtin) over the stdio protocol of
//! `docs/BOT_PROTOCOL.md`, e.g. `zs-uct-bot builtin:uct:iters=2000,seed=7`.

fn main() {
    let code = zsbots::stdio::cli_main(std::env::args().collect(), zsbot_uct::registry());
    std::process::exit(code);
}
