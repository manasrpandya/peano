#!/usr/bin/env bash
# Full-budget R1/R2 runner for a free cloud GPU box (Kaggle / Colab). UNTESTED on those platforms.
# Usage:  bash setup_and_run.sh <R1|R2> <workdir> [extra hydra overrides]
# Resumable: re-running with the same workdir resumes from the last checkpoint (patch 01 resume fix).
# Copy <workdir>/runs/<cond> to persistent storage before the session ends (Kaggle: /kaggle/working).
set -euo pipefail
COND="$1"; WORK="$2"; shift 2
PATCHES="$(cd "$(dirname "$0")/.." && pwd)/patches"
mkdir -p "$WORK" && cd "$WORK"
if [ ! -d peano ]; then
  git clone https://github.com/gpoesia/peano.git && cd peano && git checkout 103c7d15aaced1a12f3d4125cb0751ff1e847390
  git apply "$PATCHES"/01-*.patch "$PATCHES"/02-*.patch "$PATCHES"/03-*.patch
  cd ..
fi
command -v cargo >/dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; }
export PATH="$HOME/.cargo/bin:$PATH"
PY="$(command -v python3)"
"$PY" -m pip install -q hydra-core omegaconf wandb tqdm altair vl-convert-python sympy
( cd peano/environment && PYO3_PYTHON="$PY" cargo build --release -q )
ln -sf ../environment/target/release/libpeano.so peano/learning/peano.so
if [ "$COND" = R1 ]; then IT=false; else IT=true; fi
NG=$(nvidia-smi -L | wc -l)
GPUS="[$(seq -s, 0 $((NG-1)))]"; [ "$NG" = 1 ] && GPUS="[0,0]"
export WANDB_MODE=offline PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1
RUN="$WORK/runs/$COND"; mkdir -p "$RUN"
cd peano/learning
# Released configuration (50 iterations, 5 searchers x 50, eval seeds 0-99) + seed for matching.
"$PY" trainer.py hydra.run.dir="$RUN" ++trainer.seed=0 "++trainer.gpus=$GPUS" \
   trainer.induce_tactics=$IT "$@" 2>&1 | tee -a "$RUN/stdout.log"
