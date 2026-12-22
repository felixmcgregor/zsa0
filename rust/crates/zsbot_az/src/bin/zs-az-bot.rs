//! Stdio bot (`docs/BOT_PROTOCOL.md`), e.g. `zs-az-bot builtin:az:model=runs/az/x/best.safetensors`.
//! A model that cannot be loaded ends the process (exit code 2) before it answers `ready`
//! (`zsbot_az::stdio_registry`).

fn main() {
    // `cli_main` expects the program name in `args[0]`.
    let args: Vec<String> = std::env::args().collect();
    std::process::exit(zsbots::stdio::cli_main(args, zsbot_az::stdio_registry()));
}
