#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

node_bin="${NODE_BIN:-}"
if [[ -z "$node_bin" ]]; then
    node_bin="$(command -v node || command -v nodejs || true)"
fi
if [[ -z "$node_bin" && -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/node" ]]; then
    node_bin="$CONDA_PREFIX/bin/node"
fi
if [[ -z "$node_bin" ]]; then
    echo 'Node.js 18 or later not found. Install Node.js or set NODE_BIN=/path/to/node.' >&2
    exit 1
fi

node_version="$("$node_bin" --version 2>/dev/null || true)"
if [[ ! "$node_version" =~ ^v?([0-9]+)\. ]]; then
    echo "Cannot determine Node.js version from '$node_bin'." >&2
    exit 1
fi
if (( BASH_REMATCH[1] < 18 )); then
    echo "Node.js 18 or later is required; found $node_version at $node_bin." >&2
    exit 1
fi

exec "$node_bin" "$root/tools/serve_bevfusion_viewer.js" "$@"
