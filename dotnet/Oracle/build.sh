#!/usr/bin/env bash
# Publishes the oracle (Release) to dotnet/out/oracle:
#     dotnet <repo>/dotnet/out/oracle/Oracle.dll <mode> ...
#
# The oracle references the engine projects in the EC2025 checkout, which is read-only reference
# code. --artifacts-path keeps every bin/ and obj/ (also those of the referenced projects) under
# dotnet/artifacts/oracle, and HUSKY=0 stops the EC2025 projects from installing git hooks.
#
# Usage: dotnet/Oracle/build.sh [--clean]      EC2025_DIR=/path/to/EC2025 overrides the checkout.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dotnet_root="$(cd "$here/.." && pwd)"
artifacts="$dotnet_root/artifacts/oracle"
out="$dotnet_root/out/oracle"
ec2025="${EC2025_DIR:-$(cd "$here/../../.." && pwd)/EC2025}"

export PATH="$HOME/.dotnet:$PATH"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0

if [[ ! -f "$ec2025/Application/Zooscape.Application.csproj" ]]; then
    echo "build.sh: no EC2025 checkout at $ec2025 (set EC2025_DIR)" >&2
    exit 1
fi

if [[ "${1:-}" == "--clean" ]]; then
    rm -rf "$artifacts" "$out"
fi

# Publish into a fresh directory and swap it in, so a stale file from an earlier build can never
# survive and a failed build leaves the previous oracle in place.
staging="$out.staging.$$"
rm -rf "$staging"
trap 'rm -rf "$staging"' EXIT

dotnet publish "$here/Oracle.csproj" \
    --configuration Release \
    --artifacts-path "$artifacts" \
    --output "$staging" \
    -p:HUSKY=0 \
    -p:EC2025Dir="$ec2025/" \
    --nologo -v:quiet

rm -rf "$out"
mv "$staging" "$out"
echo "oracle published to $out"
