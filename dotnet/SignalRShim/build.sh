#!/usr/bin/env bash
# Publishes SignalRShim (any docs/BOT_PROTOCOL.md bot on the real engine).
#
#   build.sh    Release -> dotnet/out/shim    (dotnet dotnet/out/shim/SignalRShim.dll --help)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dotnet_dir="$(cd "$here/.." && pwd)"

export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0

out="$dotnet_dir/out/shim"
rm -rf -- "$out"
dotnet publish "$here/SignalRShim.csproj" \
    --configuration Release \
    --artifacts-path "$dotnet_dir/artifacts/shim" \
    --output "$out"

echo "published: dotnet $out/SignalRShim.dll"
