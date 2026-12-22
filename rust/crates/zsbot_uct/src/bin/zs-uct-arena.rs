//! `zs-uct-arena`: `zs-arena` with the `uct` bot registered (see `zs-uct-arena --help`).

fn main() {
    let code = zsbots::arena::cli_main(std::env::args().collect(), zsbot_uct::registry());
    std::process::exit(code);
}
