#!/usr/bin/env bash
# Proves the Rust Zooscape engine (rust/crates/zooscape) against the real C# engine, run in
# lockstep through the oracle (dotnet/Oracle): RNG, map generator and A* primitives, then
# full games with command fuzzers under competition settings and the overlays in
# rust/crates/zooscape/tests/settings, then every file under rust/crates/zooscape/tests/scenarios
# (scripts, overlays, world files and settings binding corpora; see zs-verify's scenarios.rs).
# Every state is compared in full after every tick.
#
# Usage: scripts/verify.sh [--quick] [--scale X] [--jobs J] [--skip-prims] [--skip-scenarios]
#   --quick           a tenth of the standard sizes (same as --scale 0.1)
#   --scale X         multiply every batch size by X (1 = the standard suite, over an hour)
#   --jobs J          parallel games (default: min(8, logical CPUs))
#   --skip-prims      no primitive checks
#   --skip-scenarios  nothing from tests/scenarios
#
# Builds zs-verify (release) and, when it is missing or older than its sources, the oracle
# (needs dotnet). The full output goes to runs/verify/suite-<time>.log; repro files of
# mismatches to runs/verify/failures/. Exit status: 0 = everything identical, 1 = a mismatch
# or an error, 2 = could not run.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.dotnet:$PATH"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0

args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick) args+=(--scale 0.1) ;;
        --scale|--jobs) args+=("$1" "${2:?$1 needs a value}"); shift ;;
        --skip-prims|--skip-scenarios) args+=("$1") ;;
        -h|--help) sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "verify.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done

# ---- the oracle ----
oracle="${ZS_ORACLE:-$repo/dotnet/out/oracle/Oracle.dll}"
stale=""
if [[ -f "$oracle" ]]; then
    stale="$(find "$repo/dotnet/Oracle" -maxdepth 1 -type f \
        \( -name '*.cs' -o -name '*.csproj' -o -name 'build.sh' \) -newer "$oracle" -print -quit)"
fi
if [[ ! -f "$oracle" || -n "$stale" ]]; then
    if [[ -f "$oracle" ]]; then
        reason="the oracle build is older than $stale"
    else
        reason="the oracle build is missing ($oracle)"
    fi
    if command -v dotnet >/dev/null 2>&1 && [[ -z "${ZS_ORACLE:-}" ]]; then
        echo "verify.sh: $reason; building it with dotnet/Oracle/build.sh" >&2
        "$repo/dotnet/Oracle/build.sh"
    elif [[ -f "$oracle" ]]; then
        echo "verify.sh: warning: $reason, and it cannot be rebuilt here (no dotnet); using it" >&2
    else
        echo "verify.sh: $reason and dotnet is not available to build it." >&2
        echo "  Install the .NET 8 SDK (or put it in ~/.dotnet) and run dotnet/Oracle/build.sh." >&2
        echo "  Without the oracle only the recorded traces can be checked: cd rust && cargo test -p zooscape" >&2
        exit 2
    fi
fi

# ---- zs-verify ----
echo "verify.sh: building zs-verify (release)" >&2
(cd "$repo/rust" && cargo build --release -p zooscape --bin zs-verify --quiet)
target="${CARGO_TARGET_DIR:-$repo/rust/target}"
[[ "$target" = /* ]] || target="$repo/rust/$target"
verifier="$target/release/zs-verify"

# ---- the suite ----
mkdir -p "$repo/runs/verify"
log="$repo/runs/verify/suite-$(date +%Y%m%d-%H%M%S).log"
summary="$(mktemp "${TMPDIR:-/tmp}/zs-verify-summary.XXXXXX")"
trap 'rm -f "$summary"' EXIT

echo "verify.sh: running the suite (progress below, full log in $log)" >&2
# Progress (stderr) goes to the terminal and the log, the summary (stdout) to $summary.
set +e
{ "$verifier" suite --oracle "$oracle" ${args[@]+"${args[@]}"} 2>&1 1>&3 3>&- \
    | tee -a "$log" >&2 3>&-; } 3> "$summary"
status=${PIPESTATUS[0]}
set -e
cat "$summary" >> "$log"
# The summary: one line per batch, event coverage, the first problems, the verdict.
cat "$summary"
if [[ $status -ne 0 ]]; then
    echo "verify.sh: FAILED (exit $status); repro files in $repo/runs/verify/failures/, log in $log" >&2
    exit $(( status == 2 ? 2 : 1 ))
fi
echo "verify.sh: all identical; log in $log" >&2
