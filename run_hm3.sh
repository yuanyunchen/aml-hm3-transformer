#!/bin/bash
set -euo pipefail

# HM3 entrypoint: forwards all CLI args to solve_hm3_transformer.py
#
# Examples (named runs under artifacts/<name>/):
#   ./run_hm3.sh --position-encoding sinusoidal --run-name baseline
#   ./run_hm3.sh --position-encoding rope --run-name rope_cmp
#   ./run_hm3.sh --position-encoding none --artifact-subdir ablations/no_pe
# Hyperparameter studies (no code edits): --learning-rate, --context-length,
#   --d-model, --n-layers, --dropout, --batch-size, --seed, etc. See --help.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v python >/dev/null 2>&1; then
  PYTHON_BIN="${PYTHON_BIN:-python}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

exec "$PYTHON_BIN" "$PROJECT_ROOT/solve_hm3_transformer.py" "$@"
