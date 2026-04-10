#!/bin/bash
# Module 2 experiment matrix: staged screening, PE comparison, confirmatory runs, attention evolution.
# Outputs under artifacts/module2/<run_id>/
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON_BIN:-python3}"

run() {
  local subdir=$1
  shift
  echo "=== HM3 module2: ${subdir} ==="
  "$PYTHON" solve_hm3_transformer.py --artifact-subdir "module2/${subdir}" "$@"
}

# --- Stage 1: screening (10 epochs x 50 steps, faster iteration) ---
SCREEN_EPOCHS=10
SCREEN_STEPS=50

run screen_lr_1e4 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 1e-4 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 2

run screen_lr_3e4 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 2

run screen_lr_1e3 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 1e-3 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 2

# Context length (hold lr at mid value 3e-4 for sweep)
run screen_ctx_32 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 32 --d-model 128 --n-layers 2

run screen_ctx_50 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 2

run screen_ctx_80 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 80 --d-model 128 --n-layers 2

# Model size (d_model / n_layers); n_heads fixed at 4; d_model divisible by 4
run screen_size_d96_l2 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 96 --n-layers 2

run screen_size_d128_l2 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 2

run screen_size_d128_l3 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 3

run screen_size_d160_l2 --epochs "$SCREEN_EPOCHS" --steps-per-epoch "$SCREEN_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 160 --n-layers 2

# --- Stage 2: matched positional encoding comparison (slightly longer than pure screen) ---
PE_EPOCHS=12
PE_STEPS=60
run pe_sin --epochs "$PE_EPOCHS" --steps-per-epoch "$PE_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 2

run pe_rope --epochs "$PE_EPOCHS" --steps-per-epoch "$PE_STEPS" \
  --learning-rate 3e-4 --position-encoding rope --context-length 50 --d-model 128 --n-layers 2

run pe_none --epochs "$PE_EPOCHS" --steps-per-epoch "$PE_STEPS" \
  --learning-rate 3e-4 --position-encoding none --context-length 50 --d-model 128 --n-layers 2

# --- Stage 3: confirmatory full schedule (24 x 80): best typical stack + RoPE variant ---
FULL_EPOCHS=24
FULL_STEPS=80

run confirm_sin_best --epochs "$FULL_EPOCHS" --steps-per-epoch "$FULL_STEPS" \
  --learning-rate 3e-4 --position-encoding sinusoidal --context-length 50 --d-model 128 --n-layers 3

run confirm_rope_best --epochs "$FULL_EPOCHS" --steps-per-epoch "$FULL_STEPS" \
  --learning-rate 3e-4 --position-encoding rope --context-length 50 --d-model 128 --n-layers 3

# --- Stage 4: attention evolution on fixed val prefix (snapshots during training) ---
run attn_evo_rope --epochs "$FULL_EPOCHS" --steps-per-epoch "$FULL_STEPS" \
  --learning-rate 3e-4 --position-encoding rope --context-length 50 --d-model 128 --n-layers 3 \
  --attention-snapshot-epochs "4,8,12,16,20,24"

"$PYTHON" aggregate_module2_metrics.py
echo "Module 2 matrix complete."
