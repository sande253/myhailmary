#!/usr/bin/env bash
# =============================================================================
# run_colmap.sh
# Run from project root: bash scripts/run_colmap.sh
# Target platform: Linux / WSL2
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="$PROJECT_ROOT/configs/config.yaml"
VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python"

if [[ -x "$VENV_PYTHON" ]]; then
    PYTHON="$VENV_PYTHON"
else
    PYTHON="${PYTHON:-python3}"
fi

echo "=== COLMAP Reconstruction ==="
echo "Project root : $PROJECT_ROOT"
echo "Config       : $CONFIG"
echo "Python       : $PYTHON"
echo

cd "$PROJECT_ROOT"
"$PYTHON" scripts/run_colmap.py --config "$CONFIG"

