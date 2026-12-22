#!/usr/bin/env bash
# Builds the deterministic sisterbottina oracle used to verify the Rust port decision by
# decision (see DetTie.cs). Copies the bot's Services/Models/Enums from EC2025_submit (read only),
# patches the copy, and publishes BotBridge over it:
#   runs/bots/sister/oracle/out/BotBridgeDet.dll   (run: ZS_DET_SEED=N dotnet .../BotBridgeDet.dll)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
bot="${BOT_DIR:-$root/../EC2025_submit/ec-bot-2025}"
work="$root/runs/bots/sister/oracle"
src="$work/src"
export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0

rm -rf "$src"
mkdir -p "$src/Services" "$src/Models" "$src/Enums"
cp "$bot"/Services/*.cs "$src/Services/"
cp "$bot"/Models/*.cs "$src/Models/"
cp "$bot"/Enums/*.cs "$src/Enums/"
cp "$here/DetTie.cs" "$src/Services/DetTie.cs"

python3 - "$src" <<'PY'
import sys, pathlib
src = pathlib.Path(sys.argv[1]) / "Services"
hash_old = "a.GetHashCode().CompareTo(b.GetHashCode())"
hash_new = "DetTie.Key(a.path).CompareTo(DetTie.Key(b.path))"
counts = {"hash": 0, "random": 0}
for f in sorted(src.glob("*.cs")):
    if f.name == "DetTie.cs":
        continue
    s = f.read_text()
    counts["hash"] += s.count(hash_old)
    counts["random"] += s.count("new Random()")
    s = s.replace(hash_old, hash_new).replace("new Random()", "DetTie.Rng")
    f.write_text(s)
# DijkstraMain, AStarMain, BotSearch (EscapeZookeeper); DijkstraMain shuffle + 3 in GetAction.
assert counts == {"hash": 3, "random": 4}, counts
print("patched:", counts)
PY

dotnet publish "$here/BotBridgeDet.csproj" --configuration Release \
    --artifacts-path "$work/artifacts" --output "$work/out" \
    "-p:PatchedDir=$src" "-p:BridgeProgram=$root/dotnet/BotBridge/Program.cs"
echo "published: ZS_DET_SEED=<n> dotnet $work/out/BotBridgeDet.dll"
