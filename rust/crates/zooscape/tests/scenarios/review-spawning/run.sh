#!/usr/bin/env bash
# Lockstep runs of the review-spawning scenarios against the oracle (see gen.py).
#   run.sh [scripts|files|batch|all]  env: ZSV (zs-verify binary), JOBS (default 3), SCALE (default 1),
#                                     ONLY (run a single batch overlay, e.g. ONLY=ov_box_overflow)
# Expected: everything PASSes (since the engine-fix changes: the BOM is read like
# File.ReadAllText; nonsquare_*: both engines refuse to start; rej_*: both engines throw the same
# exception in the same tick). `zs-verify suite` runs all of this too (suite.json = the batches).
# Replays of the scripts and of the first seeds of every batch go to runs/review-spawning/replays
# (evidence that the rare branches were hit: analyze.py).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../../.." && pwd)
ZSV=${ZSV:-$ROOT/rust/target/release/zs-verify}
JOBS=${JOBS:-3}
SCALE=${SCALE:-1}
OUT=$ROOT/runs/review-spawning
REPLAYS=$OUT/replays
mkdir -p "$REPLAYS"
export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0
what=${1:-all}
status=0

run() {  # label, then zs-verify game arguments
    local label=$1; shift
    echo "=== $label: zs-verify game $*"
    "$ZSV" game --jobs "$JOBS" --label "review-spawning/$label" "$@" 2>&1 \
        | grep -v '^  \[' | tee "$OUT/${label}.log" | grep -E '^(PASS|FAIL)|MISMATCH|error' || true
    grep -q '^FAIL' "$OUT/${label}.log" && status=1
    return 0
}

if [[ $what == scripts || $what == all ]]; then
    echo "=== scripts"
    args=()
    for f in "$HERE"/sc_*.json; do args+=(--script "$f"); done
    "$ZSV" game --jobs "$JOBS" --record "$REPLAYS" "${args[@]}" 2>&1 | grep -v '^  \[' \
        | tee "$OUT/scripts.log" | grep -E '^(PASS|FAIL)|MISMATCH|error' || true
    grep -q '^FAIL' "$OUT/scripts.log" && status=1
fi

if [[ $what == files || $what == all ]]; then
    # control: a "file:" map without a byte order mark (expected PASS)
    run file_map_plain --map "file:$HERE/map_file_plain.txt" --seeds 70000..70002 --max-ticks 300
    # the same map with a UTF-8 BOM, like EC2025/Zooscape/StarterWorlds/*.txt: both read it
    # like File.ReadAllText (BOM stripped)
    run file_map_bom --map "file:$HERE/map_file_bom.txt" --seeds 70000..70002 --max-ticks 300
    # refused by both engines (oracle: IndexOutOfRange in the constructor, exit 2)
    run nonsquare_tall --map "file:$HERE/map_nonsquare_tall.txt" --seeds 1 --max-ticks 20
    run nonsquare_wide --map "file:$HERE/map_nonsquare_wide.txt" --seeds 1 --max-ticks 20
    # both start, and throw the same exception at the first power-up spawn
    run rej_weights_overflow --settings "$HERE/ov_rej_weights_overflow.json" --seeds 5
    run rej_weights_none --settings "$HERE/ov_rej_weights_none.json" --seeds 5
fi

if [[ $what == batch || $what == all ]]; then
    n() { python3 -c "import math; print(max(1, math.ceil($1 * $SCALE)))"; }
    # overlay driver first_seed games [extra args]; ONLY=<overlay> runs just that overlay
    batch() {
        [[ -n ${ONLY:-} && $1 != "$ONLY" ]] && return 0
        local ov=$1 driver=$2 first=$3 games; games=$(n "$4"); shift 4
        local name=${ov}_${driver}
        run "${name}_rec" --settings "$HERE/$ov.json" --driver "$driver" \
            --seeds "$first..$((first + 2))" --record "$REPLAYS" "$@"
        if (( games > 3 )); then
            run "$name" --settings "$HERE/$ov.json" --driver "$driver" \
                --seeds "$((first + 3))..$((first + games - 1))" "$@"
        fi
    }
    batch ov_players_overflow mixed 50000 40
    batch ov_negative_dist mixed 51000 30
    batch ov_box_overflow mixed 52000 30
    batch ov_timers_nonpositive mixed 53000 30
    batch ov_respawn_zero hunter 54000 20
    batch ov_respawn_zero mixed 54100 20 --random-guids
    batch ov_respawn_one mixed 55000 20
    batch ov_respawn_one camper 55100 10
    batch ov_respawn_negative greedy 56000 20
    batch ov_respawn_negative mixed 56100 10
    batch ov_zk_max1 mixed 57000 15
    batch ov_zk_max2 mixed 57100 15
    batch ov_scavenger_order poweruphunter 58000 30
    batch ov_scavenger_order useitem 58100 20 --random-guids
    batch ov_durations_edge poweruphunter 59000 30
    batch ov_weights_mixed mixed 60000 20
    batch ov_weights_ones mixed 60100 20
    batch ov_initial_powerups poweruphunter 61000 20
    batch ov_initial_powerups mixed 61100 20
    batch ov_w_equals_s mixed 62000 30
    batch ov_scavenger_overflow poweruphunter 63000 30
fi
echo "exit status $status"
exit $status
