//! `zs-arena`: Zooscape games between bots on the exact Rust simulator. See `zs-arena --help`
//! and the `zsbots::arena` module docs (timing model, result format).

fn main() {
    let code = zsbots::arena::cli_main(std::env::args().collect(), zsbots::bots::Registry::with_builtins());
    std::process::exit(code);
}
