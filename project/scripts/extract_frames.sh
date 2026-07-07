#!/usr/bin/env bash
# =============================================================================
# extract_frames.sh
# Run from project root: bash scripts/extract_frames.sh
# Target platform: Linux / WSL2
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="$PROJECT_ROOT/configs/config.yaml"
VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python"

# Prefer venv Python; fall back to system python3
if [[ -x "$VENV_PYTHON" ]]; then
    PYTHON="$VENV_PYTHON"
else
    PYTHON="${PYTHON:-python3}"
fi

echo "=== Frame Extraction ==="
echo "Project root : $PROJECT_ROOT"
echo "Config       : $CONFIG"
echo "Python       : $PYTHON"
echo

cd "$PROJECT_ROOT"
"$PYTHON" scripts/extract_frames.py --config "$CONFIG"

