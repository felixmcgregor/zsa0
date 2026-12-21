#!/usr/bin/env bash
# Publishes the engine's ReferenceBot, unmodified, from the EC2025 sources.
#
#   build.sh    Release -> dotnet/out/refbot    (dotnet dotnet/out/refbot/ReferenceBot.dll)
#
# EC2025_DIR=<path to the EC2025 checkout> overrides where the sources are read from.
#
# How the published bot is pointed at an engine (see its Program.cs):
#   RunnerPort     env var, overrides "RunnerPort": "5000" of the appsettings.json next to the dll
#                  (the bot adds environment variables on top of that file)
#   RUNNER_IPV4    env var, host (default http://localhost from appsettings.json)
#   BOT_NICKNAME   env var, nickname (default "ReferenceBot")
#   Token          env var, registration token = the animal's id (default: a fresh GUID)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dotnet_dir="$(cd "$here/.." && pwd)"
ec2025="${EC2025_DIR:-$dotnet_dir/../../EC2025}"
project="$ec2025/ReferenceBot/ReferenceBot.csproj"

if [[ ! -f "$project" ]]; then
    echo "ReferenceBot sources not found at $project (set EC2025_DIR)" >&2
    exit 1
fi

# HUSKY=0: builds near the EC2025 sources must never install git hooks there.
export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0

# bin/obj go to dotnet/artifacts, never next to the EC2025 sources (the bin/ and obj/ folders of
# earlier in-place builds that are still in the source tree are ignored by the SDK).
out="$dotnet_dir/out/refbot"
rm -rf -- "$out"
dotnet publish "$project" \
    --configuration Release \
    --artifacts-path "$dotnet_dir/artifacts/refbot" \
    --output "$out" \
    -p:UseAppHost=false

echo "published: dotnet $out/ReferenceBot.dll"
