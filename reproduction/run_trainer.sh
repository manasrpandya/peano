#!/usr/bin/env bash
# Usage: reproduction/run_trainer.sh <run_name> [hydra overrides...]
# Runs learning/trainer.py with an isolated output dir reproduction/runs/<run_name>,
# offline W&B, and stdout/stderr captured to <run_dir>/stdout.log.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="$1"; shift
RUN_DIR="$ROOT/reproduction/runs/$NAME"
mkdir -p "$RUN_DIR"
export WANDB_MODE=offline
# Precaution: fix Python string-hash randomization across processes. (The observed
# run-to-run differences were actually caused by unseeded torch RNG in spawned
# searchers, fixed in trainer.py via torch_seed; see REPRODUCTION.md.)
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
# Reduce CUDA caching-allocator fragmentation (several processes share a 4 GB GPU).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WANDB_DIR="$RUN_DIR"
export WANDB_SILENT=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
cd "$ROOT/learning"
echo "$(date -Is) START $NAME $*" >> "$RUN_DIR/commands.log"
git -C "$ROOT" rev-parse HEAD >> "$RUN_DIR/commands.log"
"$ROOT/.venv/bin/python" trainer.py hydra.run.dir="$RUN_DIR" "$@" >> "$RUN_DIR/stdout.log" 2>&1
echo "$(date -Is) END $NAME exit=$?" >> "$RUN_DIR/commands.log"
