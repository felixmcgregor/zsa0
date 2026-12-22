//! `zs-macro-arena`: `zs-arena` with the `macro` bot in the registry
//! (`builtin:macro[:key=value,...]`). See `zs-arena --help`.

fn main() {
    let code = zsbots::arena::cli_main(std::env::args().collect(), zsbot_macro::registry());
    std::process::exit(code);
}
