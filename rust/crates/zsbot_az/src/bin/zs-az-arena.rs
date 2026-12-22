//! The `zsbots` arena (`zs-arena`) with `builtin:az` registered.

fn main() {
    // `cli_main` expects the program name in `args[0]`.
    let args: Vec<String> = std::env::args().collect();
    std::process::exit(zsbots::arena::cli_main(args, zsbot_az::registry()));
}
