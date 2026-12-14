#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="${SCRIPT_DIR}/src:${PYTHONPATH:-}"
export PYTHONHASHSEED=42

echo "[DualDelta-Cert] Running test suite..."
python3 -m pytest -v tests/

echo "[DualDelta-Cert] Running full experimental benchmark (Exp 1, 2, 3)..."
python3 -m experiments.run_all --config configs/benchmark.yaml --output-dir results

echo "[DualDelta-Cert] Reproduction complete. Outputs written to results/."
