//! `zs-beam-arena`: `zs-arena` with the `beam` bot in the registry (see `zs-beam-arena --help`
//! and `zsbots::arena`).

fn main() {
    let code = zsbots::arena::cli_main(std::env::args().collect(), zsbot_beam::registry());
    std::process::exit(code);
}
