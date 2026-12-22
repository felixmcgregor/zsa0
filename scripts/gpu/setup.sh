#!/usr/bin/env bash
# Sets up a fresh zsa0 clone on a Linux x86_64 machine with an NVIDIA GPU for the AlphaZero
# campaign (docs/GPU.md): checks the GPU and driver, installs Rust and uv in your home directory
# (after asking), Python 3.11 and the locked dependencies into .venv, builds the zsbot_az
# binaries and the zsaz extension, runs the fast tests, a short benchmark, and prints the
# campaign commands. Idempotent: run it again after a `git pull` or an interruption.
#
#   scripts/gpu/setup.sh [--yes] [--cpu] [--skip-tests] [--skip-bench] [--jobs N]
#
#   --yes         answer yes to the prompts for user-level installs (rustup, uv, the
#                 zsbot_sister stub); system-wide installs (apt) are never run without an
#                 interactive yes
#   --cpu         no GPU on purpose: skip the GPU checks (everything then runs on the CPU)
#   --skip-tests  skip cargo test and pytest
#   --skip-bench  skip the short benchmark
#   --jobs N      parallel cargo jobs (default: all cores)
#
# Nothing here needs .NET or any repository besides this one.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
YES=0 CPU=0 TESTS=1 BENCH=1 JOBS="$(nproc 2>/dev/null || echo 4)"
while [ $# -gt 0 ]; do
  case "$1" in
    --yes | -y) YES=1 ;;
    --cpu) CPU=1 ;;
    --skip-tests) TESTS=0 ;;
    --skip-bench) BENCH=0 ;;
    --jobs)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs needs a number" >&2; exit 2; }
      JOBS="$2"; shift ;;
    -h | --help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

LOG_DIR="$ROOT/runs/az-gpu/setup"
mkdir -p "$LOG_DIR"
PY="$ROOT/.venv/bin/python"
FAILED=()

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
info() { printf '   %s\n' "$*"; }
warn() { printf '\033[33mWARNING: %s\033[0m\n' "$*" >&2; }
die() { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
ask() { # ask "question": yes with --yes, else an interactive y
  [ "$YES" = 1 ] && return 0
  [ -t 0 ] || return 1
  local a
  read -r -p "   $1 [y/N] " a
  [[ "$a" =~ ^[Yy] ]]
}
ask_system() { # system-wide changes: always an interactive y, --yes does not count
  [ -t 0 ] || return 1
  local a
  read -r -p "   $1 [y/N] " a
  [[ "$a" =~ ^[Yy] ]]
}
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }
summarize() { # one or two lines from a step's log
  local log="$1"
  if grep -q '^test result:' "$log"; then
    awk '/^test result:/ { for (i = 1; i < NF; i++) { if ($(i+1) ~ /^passed/) p += $i; if ($(i+1) ~ /^failed/) f += $i; if ($(i+1) ~ /^ignored/) g += $i } }
         END { printf "     %d passed, %d failed, %d ignored\n", p, f, g }' "$log"
  elif grep -q '"max_abs_logit_diff"' "$log"; then
    grep -E '"(states|max_abs_logit_diff|max_abs_prior_diff|max_abs_value_diff|identical_searches|searches|ok)"' "$log" |
      tr -d ' ,"' | tr '\n' ' ' | sed 's/^/     /'
    echo
  else
    grep -v '^[[:space:]]*$' "$log" | tail -n 2 | sed 's/^/     /'
  fi
}
run_logged() { # run_logged NAME CMD...: output to the log; failures are collected, not fatal
  local name="$1"; shift
  info "$name (log: runs/az-gpu/setup/$name.log)"
  if "$@" >"$LOG_DIR/$name.log" 2>&1; then
    summarize "$LOG_DIR/$name.log"
  else
    warn "$name failed: see runs/az-gpu/setup/$name.log"
    tail -n 15 "$LOG_DIR/$name.log" | sed 's/^/     /' >&2
    FAILED+=("$name")
  fi
}

# --------------------------------------------------------------------------------------------
say "System"
[ "$(uname -s)" = Linux ] || die "Linux only (on Windows use WSL2, docs/GPU.md)"
[ "$(uname -m)" = x86_64 ] || warn "$(uname -m): only x86_64 is tested (PyTorch CUDA wheels exist for x86_64 and aarch64)"
WSL=0
if grep -qi microsoft /proc/version 2>/dev/null; then
  WSL=1
  info "WSL2 detected: the NVIDIA driver is the Windows one (do not install a Linux driver inside WSL);"
  info "nvidia-smi comes from /usr/lib/wsl/lib. Keep the clone inside the Linux file system (~), not /mnt/c."
  case "$ROOT" in /mnt/*) warn "the clone is under /mnt: builds and I/O will be very slow; clone into ~ instead" ;; esac
fi
info "cores: $(nproc), memory: $(awk '/MemTotal/ {printf "%.0f GiB", $2/1048576}' /proc/meminfo), free disk: $(df -h --output=avail "$ROOT" | tail -1 | tr -d ' ')"

# --------------------------------------------------------------------------------------------
say "GPU"
GPU_OK=0 CC_MAJOR=0 GPU_ENV=""
query_gpus() { # query_gpus [nvidia-smi options]: name, memory, driver, compute capability per GPU
  local out
  out="$(nvidia-smi "$@" --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null)" ||
    out="$(nvidia-smi "$@" --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)" || out=""
  echo "$out"
}
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  # Number the GPUs as nvidia-smi does (CUDA's own order is fastest first).
  export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
  GPU_ENV="CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES "
fi
if [ "$CPU" = 1 ]; then
  info "--cpu: skipping the GPU checks (training and self-play will run on the CPU)"
elif ! command -v nvidia-smi >/dev/null 2>&1; then
  warn "nvidia-smi not found: no NVIDIA driver visible. Everything still works, on the CPU only
         (slow: see docs/GPU.md). Install the driver (Ubuntu: sudo ubuntu-drivers install), reboot,
         and run this script again; or pass --cpu to silence this."
else
  Q="$(query_gpus)"
  if [ -z "$Q" ]; then
    warn "nvidia-smi is installed but cannot talk to the driver (try: nvidia-smi). Continuing on the CPU."
  else
    GPU_OK=1
    CUDA_DRV="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: *[0-9.]*' | grep -o '[0-9.]*$' || true)"
    i=0
    while IFS=, read -r name mem drv cc; do
      info "GPU $i: $(echo "$name" | xargs), $(echo "$mem" | xargs), driver $(echo "$drv" | xargs), compute capability ${cc:-?}"
      i=$((i + 1))
    done <<<"$Q"
    # The GPU that PyTorch will use: the first of CUDA_VISIBLE_DEVICES, else the fastest one, for
    # which the highest compute capability stands in here.
    SEL=""
    [ -z "$GPU_ENV" ] || SEL="$(query_gpus -i "${CUDA_VISIBLE_DEVICES%%,*}")"
    [ -n "$SEL" ] || SEL="$(echo "$Q" | sort -t, -k4,4Vr | head -n1)"
    DRV="$(echo "$SEL" | cut -d, -f3 | xargs)"
    CC="$(echo "$SEL" | cut -d, -f4 | xargs)"
    CC_MAJOR="${CC%%.*}"
    [[ "$CC_MAJOR" =~ ^[0-9]+$ ]] || CC_MAJOR=0
    info "driver supports CUDA up to ${CUDA_DRV:-?}"
    # The locked torch (2.4.1, PyPI) is built with CUDA 12.1: driver >= 525.60 on Linux.
    if ! version_ge "$DRV" "525.60"; then
      warn "driver $DRV is too old for the CUDA 12.1 PyTorch build (needs >= 525.60). Update the driver
         (Ubuntu: sudo ubuntu-drivers install), reboot and run this script again; until then
         PyTorch will not see the GPU."
    fi
    if [ "$CC_MAJOR" -ge 10 ]; then
      info "compute capability $CC (Blackwell): torch 2.4.1 has no kernels for it; PyTorch >= 2.7 (CUDA 12.8,"
      info "driver >= 570) will be installed into .venv after the locked dependencies."
      version_ge "$DRV" "570" || warn "driver $DRV < 570: CUDA 12.8 PyTorch needs >= 570; update the driver"
    fi
    if [ "$i" -gt 1 ]; then
      info "$i GPUs: the campaign uses one, here$(echo "$SEL" | cut -d, -f1 | sed 's/^ */ /'). To pick another, run this script"
      info "and the campaign with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N (N as listed above)"
    fi
  fi
fi

# --------------------------------------------------------------------------------------------
say "Build tools"
MISSING_PKGS=()
command -v cc >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
command -v curl >/dev/null 2>&1 || MISSING_PKGS+=(curl)
command -v git >/dev/null 2>&1 || MISSING_PKGS+=(git)
if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
  CMD="sudo apt-get update && sudo apt-get install -y ${MISSING_PKGS[*]}"
  info "missing: ${MISSING_PKGS[*]} (a C toolchain links the Rust binaries)"
  info "system-wide install command (Debian/Ubuntu): $CMD"
  if command -v apt-get >/dev/null 2>&1 && ask_system "run it now (sudo)?"; then
    bash -c "$CMD"
  else
    die "install them (the command above, or your distribution's equivalent) and run this script again"
  fi
else
  info "cc, curl, git: ok"
fi

# --------------------------------------------------------------------------------------------
say "Rust"
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
RUST_MIN=1.87 # the workspace uses u32::is_multiple_of (stable since 1.87)
if ! command -v cargo >/dev/null 2>&1; then
  info "no Rust toolchain. User-level install (rustup, into ~/.rustup and ~/.cargo, no sudo):"
  info "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"
  if ask "install Rust with rustup now?"; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    . "$HOME/.cargo/env"
  else
    die "Rust is required: install it (command above) and run this script again"
  fi
fi
RUSTV="$(rustc --version | awk '{print $2}')"
if ! version_ge "$RUSTV" "$RUST_MIN"; then
  if command -v rustup >/dev/null 2>&1; then
    info "rustc $RUSTV < $RUST_MIN: rustup update stable"
    if ask "update the Rust toolchain now?"; then rustup update stable; else die "rustc >= $RUST_MIN needed"; fi
  else
    die "rustc $RUSTV (not from rustup) is older than $RUST_MIN: install rustup (https://rustup.rs) and run this again"
  fi
fi
info "$(rustc --version), $(cargo --version)"

# --------------------------------------------------------------------------------------------
say "uv and Python"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  info "no uv. User-level install (into ~/.local/bin, no sudo):"
  info "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  if ask "install uv now?"; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  else
    die "uv is required: install it (command above) and run this script again"
  fi
fi
info "$(uv --version)"
# PyO3 0.21 (the zsaz extension) supports CPython <= 3.12; the project wants >= 3.11.
PYVER="$(cat .python-version)" # what uv sync asks for: 3.11.6
if [ -x "$PY" ]; then
  PYV="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  case "$PYV" in
    3.11 | 3.12) info ".venv exists (Python $PYV)" ;;
    *)
      warn ".venv has Python $PYV; the zsaz extension needs 3.11 or 3.12"
      if ask "recreate .venv with Python $PYVER?"; then rm -rf "$ROOT/.venv"; else die "fix .venv (Python 3.11/3.12) and run again"; fi
      ;;
  esac
fi
if [ ! -x "$PY" ]; then
  uv python install "$PYVER"
  uv venv --python "$PYVER" "$ROOT/.venv"
fi
# The locked dependencies (torch from PyPI: CUDA 12.1 build on Linux). --no-install-project:
# the code runs from src/ with PYTHONPATH=src, nothing to build for the root project. --python:
# keep an existing 3.11 or 3.12 venv; without it uv replaces one that is not exactly $PYVER.
uv sync --no-install-project --python "$PY"
if [ "$CC_MAJOR" -ge 10 ]; then
  if ! "$PY" -c 'import sys, torch; sys.exit(0 if tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 7) else 1)'; then
    info "Blackwell GPU: installing PyTorch >= 2.7 built with CUDA 12.8 (replaces the locked torch in .venv)"
    uv pip install --python "$PY" --upgrade "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
  fi
  info "NOTE: 'uv sync' / plain 'uv run' would put the locked torch 2.4.1 back; use .venv/bin/python"
  info "      (or 'uv run --no-sync'), or rerun this script after a sync."
fi
"$PY" - <<'EOF'
import torch
print(f"   torch {torch.__version__} (CUDA build {torch.version.cuda}), CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    x = torch.randn(256, 256, device="cuda")
    torch.cuda.synchronize()
    p = torch.cuda.get_device_properties(0)
    print(f"   {p.name}: {p.total_memory / 2**30:.1f} GiB, capability {p.major}.{p.minor}; matmul ok ({float((x @ x).abs().sum()):.0f})")
EOF
CUDA_TORCH="$("$PY" -c 'import torch; print(int(torch.cuda.is_available()))')"
if [ "$GPU_OK" = 1 ] && [ "$CUDA_TORCH" != 1 ]; then
  warn "the driver sees a GPU but PyTorch does not (driver too old for the CUDA build? see
         docs/GPU.md, 'CUDA not visible'). Continuing on the CPU."
fi

# --------------------------------------------------------------------------------------------
say "Workspace crates"
# The campaign presets play the Rust port of sisterbottina (rust/crates/zsbot_sister, cargo
# feature "sister" of zsbot_az). Checkouts older than the port only have a placeholder for it;
# without the port, campaigns are started with --no-sister. Cargo needs the crate's manifest either way.
SISTER="$ROOT/rust/crates/zsbot_sister"
if [ ! -f "$SISTER/Cargo.toml" ]; then
  warn "rust/crates/zsbot_sister is missing: cargo cannot load the workspace without it."
  info "Copy it from the machine that has the port, or use a stub (no builtin:sister-rs):"
  info "  rust/crates/zsbot_sister/Cargo.toml: [package] name = \"zsbot_sister\""
  info "  rust/crates/zsbot_sister/src/lib.rs: empty"
  if ask "create that stub now?"; then
    mkdir -p "$SISTER/src"
    cat >"$SISTER/Cargo.toml" <<'EOF'
[package]
name = "zsbot_sister"
version = "0.1.0"
edition = "2021"
description = "Placeholder (the sisterbottina port is not in this clone)"
EOF
    cat >"$SISTER/src/lib.rs" <<'EOF'
//! Placeholder: the Rust port of sisterbottina is not part of this clone.
EOF
  else
    die "create rust/crates/zsbot_sister (stub above) or remove it from rust/Cargo.toml members, the
       zsbot_sister lines from rust/crates/zsbot_az/Cargo.toml, and crates/zsbot_tournament from the members"
  fi
fi
SISTER_PORT=0
if grep -q "pub fn register" "$SISTER/src/lib.rs"; then
  SISTER_PORT=1
  info "zsbot_sister: the port of sisterbottina is present (teacher and evaluation opponent)"
else
  warn "zsbot_sister is only a placeholder: the gpu and default presets need the real one. Copy
         rust/crates/zsbot_sister from the machine that has it and run this script again, or
         start campaigns with --no-sister (they then learn from and are measured against the
         greedy bot, not sisterbottina)."
fi
for c in zsbot_az zsbot_az_py; do
  [ -f "$ROOT/rust/crates/$c/Cargo.toml" ] || die "rust/crates/$c is missing: this checkout has no AlphaZero pipeline (pull the branch with it)"
  grep -q "\"crates/$c\"" "$ROOT/rust/Cargo.toml" || die "rust/Cargo.toml does not list crates/$c as a workspace member: this checkout
       has the crates but not the workspace manifest that goes with them. Copy or commit
       rust/Cargo.toml and rust/Cargo.lock as well (docs/GPU.md, 'The checkout')"
done

# --------------------------------------------------------------------------------------------
say "Build"
cd "$ROOT/rust"
# The campaign's binaries (zs-az-selfplay, zs-az-arena, zs-az-bot, zs-az-tool) in its default
# target directory (CampaignConfig.target_dir = rust/target-az).
AZ_FEATURES=() EXT_FEATURES=extension-module
if [ "$SISTER_PORT" = 1 ]; then AZ_FEATURES=(--features sister) EXT_FEATURES=extension-module,zsbot_az/sister; fi
info "cargo build --release -p zsbot_az ${AZ_FEATURES[*]} (rust/target-az)"
CARGO_TARGET_DIR="$ROOT/rust/target-az" cargo build --release -p zsbot_az "${AZ_FEATURES[@]}" -j "$JOBS"
cd "$ROOT"
if [ "$TESTS" = 1 ]; then
  say "Rust tests"
  run_logged cargo-test-zsbot_az env CARGO_TARGET_DIR="$ROOT/rust/target-az" cargo test --release -p zsbot_az "${AZ_FEATURES[@]}" -j "$JOBS" --manifest-path rust/Cargo.toml
  # Before the extension build: the test build leaves a libzsaz.so without the Python entry
  # point in the same target directory.
  run_logged cargo-test-zsbot_az_py env CARGO_TARGET_DIR="$ROOT/rust/target-gpu" cargo test --release -p zsbot_az_py -j "$JOBS" --manifest-path rust/Cargo.toml
fi
say "zsaz extension"
# Python loads it from rust/target-gpu/release/libzsaz.so (src/zsa0/az/gpu.py). A campaign that
# uses it builds it again first, so it never runs an old one after a git pull.
info "cargo build --release -p zsbot_az_py --features $EXT_FEATURES (rust/target-gpu)"
(cd rust && PYO3_PYTHON="$PY" CARGO_TARGET_DIR="$ROOT/rust/target-gpu" \
  cargo build --release -p zsbot_az_py --features "$EXT_FEATURES" -j "$JOBS")
export ZSAZ_LIB="$ROOT/rust/target-gpu/release/libzsaz.so"
PYTHONPATH=src "$PY" -c 'from zsa0.az.gpu import load_zsaz; z = load_zsaz(); print(f"   zsaz {z.__version__}: batched self-play {z.HAS_SELFPLAY}")'
if [ "$TESTS" = 1 ]; then
  say "Python tests"
  run_logged pytest-az env PYTHONPATH=src "$PY" -m pytest -q -p no:cacheprovider tests/zsa0_tests/az
fi

# --------------------------------------------------------------------------------------------
say "Batched evaluation vs the bot's CPU network"
MODEL="$LOG_DIR/tiny-random.safetensors"
PYTHONPATH=src "$PY" -c "
import torch
from zsa0.az.config import NET_PRESETS
from zsa0.az.export import export_model, randomize_bn
from zsa0.az.model import AzNet
torch.manual_seed(1); m = AzNet(NET_PRESETS['tiny']); randomize_bn(m, 2)
export_model(m.eval(), '$MODEL')"
DEV=cpu
[ "$CUDA_TORCH" = 1 ] && DEV=cuda
run_logged parity-fp32-$DEV env PYTHONPATH=src "$PY" -m zsa0.az.gpu parity --model "$MODEL" --device $DEV --amp off
if [ "$DEV" = cuda ]; then
  run_logged parity-amp-cuda env PYTHONPATH=src "$PY" -m zsa0.az.gpu parity --model "$MODEL" --device cuda --amp auto
fi

# --------------------------------------------------------------------------------------------
FLAGS=""
if [ "$BENCH" = 1 ]; then
  say "Benchmark (short; the full one: .venv/bin/python scripts/gpu/bench.py)"
  if "$PY" scripts/gpu/bench.py --quick --out "$LOG_DIR/bench.json" 2>"$LOG_DIR/bench.log"; then
    FLAGS="$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["recommendation"].get("campaign_flags", ""))' "$LOG_DIR/bench.json")"
  else
    warn "benchmark failed: runs/az-gpu/setup/bench.log"
    FAILED+=(bench)
  fi
fi

# --------------------------------------------------------------------------------------------
say "Done"
if [ ${#FAILED[@]} -gt 0 ]; then
  warn "failed steps: ${FAILED[*]} (logs in runs/az-gpu/setup/)"
fi
[ "$SISTER_PORT" = 1 ] || FLAGS="$FLAGS --no-sister"
RUN="${GPU_ENV}PYTHONPATH=src .venv/bin/python -m zsa0.az.campaign"
mkdir -p "$ROOT/runs/az"
cat <<EOF

   From $ROOT (tmux or nohup: a campaign runs for hours):

   Smoke campaign (every step, small):
     $RUN run --name gpu-smoke --preset smoke $FLAGS

   Full campaign (20 generations; rerun the same command to resume after an interruption):
     ${GPU_ENV}PYTHONPATH=src nohup .venv/bin/python -m zsa0.az.campaign run --name gpu-v1 --preset gpu $FLAGS \\
       > runs/az/gpu-v1.out 2>&1 &

   Progress:  $RUN status --name gpu-v1
              tail -f runs/az/gpu-v1/campaign.log
   Result:    runs/az/gpu-v1/best.safetensors  (copy it back for the arena: docs/GPU.md)
EOF
[ ${#FAILED[@]} -eq 0 ]
