#!/usr/bin/env bash
# Build the toolchain image an ops test-run operation uses (TASK-2699).
# Usage: scripts/build-test-toolchain.sh <repo-checkout> <image-tag>
# Takes Node from the checkout's .node-version when present, then checks the
# built image has every tool, so a broken image fails here and not mid-run.
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "usage: $0 <repo-checkout> <image-tag>" >&2; exit 2; fi
checkout=$1 tag=$2
here=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$checkout" ] || { echo "no such checkout: $checkout" >&2; exit 2; }
command -v docker >/dev/null || { echo "docker is not available" >&2; exit 1; }
args=()
if [ -f "$checkout/.node-version" ]; then
  node_version=$(tr -d ' \nv' < "$checkout/.node-version")
  [[ "$node_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "unreadable .node-version: $node_version" >&2; exit 1; }
  args+=(--build-arg "NODE_VERSION=$node_version")
fi
if [ -d "$checkout/frontend" ]; then args+=(--build-arg BROWSER=chromium); fi
if [ -f "$checkout/deploy/install.ps1" ]; then args+=(--build-arg POWERSHELL_VERSION=7.7.1); fi
docker build "${args[@]}" -f "$here/docker/Dockerfile.test-toolchain" -t "$tag" "$here/docker"
docker run --rm --network none --entrypoint /bin/sh "$tag" -c \
  'python3 --version && uv --version && node --version && corepack --version && make --version | head -1 && git --version && redis-server --version'
if [ -d "$checkout/frontend" ]; then docker run --rm --network none --entrypoint google-chrome "$tag" --version; fi
if [ -f "$checkout/deploy/install.ps1" ]; then docker run --rm --network none --entrypoint pwsh "$tag" -NoProfile -Command '$PSVersionTable.PSVersion.ToString()'; fi
echo "toolchain image ready: $tag"
