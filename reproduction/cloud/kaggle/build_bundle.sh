#!/usr/bin/env bash
# Builds the private Kaggle dataset bundle: code snapshot (working tree incl. our patches)
# + run directories to resume. Usage: build_bundle.sh <out_dir> <run_dir>...
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="$1"; shift
mkdir -p "$OUT"
tar -C "$ROOT" -czf "$OUT/code.tar.gz" \
  --exclude='__pycache__' --exclude='*.so' --exclude='environment/target' --exclude='learning/outputs' \
  environment theories domains learning foundation.py parser.py reproduction/eval_checkpoint.py \
  reproduction/requirements-lock.txt reproduction/research 2>/dev/null || \
tar -C "$ROOT" -czf "$OUT/code.tar.gz" \
  --exclude='__pycache__' --exclude='*.so' --exclude='environment/target' --exclude='learning/outputs' \
  environment theories domains learning foundation.py parser.py reproduction/eval_checkpoint.py \
  reproduction/requirements-lock.txt
for RUN in "$@"; do
  name=$(basename "$RUN")
  tar -C "$(dirname "$RUN")" -czf "$OUT/run_$name.tar.gz" --exclude=wandb --exclude=rollouts "$name"
done
( cd "$OUT" && sha256sum *.tar.gz > SHA256SUMS )
ls -la "$OUT"
