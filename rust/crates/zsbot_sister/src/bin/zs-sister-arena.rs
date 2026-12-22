//! `zs-sister-arena`: `zs-arena` (all its subcommands: run, summarize, shadow, list) with
//! `builtin:sister-rs` in the registry.

fn main() {
    let code = zsbots::arena::cli_main(std::env::args().collect(), zsbot_sister::registry());
    std::process::exit(code);
}
