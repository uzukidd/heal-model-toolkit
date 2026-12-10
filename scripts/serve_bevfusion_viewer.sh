#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v node >/dev/null 2>&1; then
    echo 'Node.js 18 or later is required on PATH.' >&2
    exit 1
fi
exec node "$root/tools/serve_bevfusion_viewer.js" "$@"
