//! `zs-tournament-arena`: `zs-arena` (run, summarize, shadow, list) with `uct`, `macro`, `beam`
//! and `sister-rs` in the registry, each at its shipped defaults. See `zs-arena --help`.

fn main() {
    let code = zsbots::arena::cli_main(std::env::args().collect(), zsbot_tournament::registry());
    std::process::exit(code);
}
