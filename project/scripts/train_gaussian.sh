#!/usr/bin/env bash
# =============================================================================
# train_gaussian.sh
# Run from project root: bash scripts/train_gaussian.sh
# Target platform: Linux / WSL2
# Requires: CUDA 11.8, PyTorch 2.0.1+cu118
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

echo "=== Gaussian Splatting Training ==="
echo "Project root : $PROJECT_ROOT"
echo "Config       : $CONFIG"
echo "Python       : $PYTHON"
echo

cd "$PROJECT_ROOT"
"$PYTHON" scripts/train_gaussian.py --config "$CONFIG"

