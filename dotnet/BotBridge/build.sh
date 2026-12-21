#!/usr/bin/env bash
# Publishes BotBridge (sisterbottina behind docs/BOT_PROTOCOL.md).
#
#   build.sh            Release -> dotnet/out/botbridge        (dotnet dotnet/out/botbridge/BotBridge.dll)
#   build.sh Debug      Debug   -> dotnet/out/botbridge-debug
#
# The Debug variant exists because the bot's own Dockerfile publishes with --configuration Debug,
# so that is what ran in the tournament. The decisions are the same either way (the bot's searches
# are bounded by step counts, not time) and the measured think time is practically the same too.
#
# BOT_DIR=<path to ec-bot-2025> overrides where the bot's sources are read from.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dotnet_dir="$(cd "$here/.." && pwd)"

# HUSKY=0: nothing here runs husky, but builds near the EC2025 sources must never install hooks.
export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0

config="${1:-Release}"
case "$config" in
    Release) out="$dotnet_dir/out/botbridge" ;;
    Debug) out="$dotnet_dir/out/botbridge-debug" ;;
    *) echo "usage: $0 [Release|Debug]" >&2; exit 2 ;;
esac

# bin/obj go to dotnet/artifacts, never next to the bot's sources. The output directory is
# overwritten in place, so a failed build leaves the previous bridge usable.
dotnet publish "$here/BotBridge.csproj" \
    --configuration "$config" \
    --artifacts-path "$dotnet_dir/artifacts/botbridge" \
    --output "$out" \
    ${BOT_DIR:+"-p:BotDir=$BOT_DIR"}

echo "published: dotnet $out/BotBridge.dll"
