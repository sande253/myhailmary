#!/usr/bin/env bash
# =============================================================================
# launch_viewer.sh
# Run from project root: bash scripts/launch_viewer.sh
# Starts a local HTTP server for the browser viewer.
# Target platform: Linux / WSL2 (or any machine with Node.js or Python 3)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VIEWER_DIR="$PROJECT_ROOT/viewer"
CONFIG="$PROJECT_ROOT/configs/config.yaml"

# Read port from config (default 8080)
PORT=$(python3 -c "import yaml,sys; c=yaml.safe_load(open('$CONFIG')); print(c.get('viewer_port',8080))" 2>/dev/null || echo 8080)

# Verify the splat .ply exists (warn but don't abort — path may be user-supplied)
SPLAT_PLY=$(python3 -c "
import yaml, os
c = yaml.safe_load(open('$CONFIG'))
p = os.path.join('$PROJECT_ROOT', c.get('splat_ply_path',''))
print(p)
" 2>/dev/null || echo "")

if [[ -n "$SPLAT_PLY" && ! -f "$SPLAT_PLY" ]]; then
    echo "WARNING: Configured splat PLY not found: $SPLAT_PLY"
    echo "         Run train_gaussian.sh first, or update splat_ply_path in config.yaml."
fi

echo "=== Launching Viewer ==="
echo "Viewer dir : $VIEWER_DIR"
echo "Port       : $PORT"
echo "Open your browser: http://localhost:$PORT"
echo "(Press Ctrl-C to stop)"
echo

cd "$VIEWER_DIR"

# Install npm dependencies if needed
if [[ ! -d "node_modules" ]]; then
    echo "[viewer] Installing npm dependencies..."
    npm install
fi

# Start dev server with vite (port from config)
npx vite --port "$PORT" --open

