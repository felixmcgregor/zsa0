#!/usr/bin/env bash
# Publishes RefBridge (the engine's ReferenceBot behind docs/BOT_PROTOCOL.md).
#
#   build.sh     Release -> dotnet/out/refbridge     (dotnet dotnet/out/refbridge/RefBridge.dll)
#
# BOT_DIR=<path to EC2025/ReferenceBot> overrides where the bot's sources are read from.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dotnet_dir="$(cd "$here/.." && pwd)"

# HUSKY=0: nothing here runs husky, but builds near the EC2025 sources must never install hooks.
export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0

out="$dotnet_dir/out/refbridge"
# bin/obj go to dotnet/artifacts, never next to the bot's sources. The output directory is
# overwritten in place, so a failed build leaves the previous bridge usable.
dotnet publish "$here/RefBridge.csproj" \
    --configuration Release \
    --artifacts-path "$dotnet_dir/artifacts/refbridge" \
    --output "$out" \
    -p:UseAppHost=false \
    ${BOT_DIR:+"-p:BotDir=$BOT_DIR"}

echo "published: dotnet $out/RefBridge.dll"
