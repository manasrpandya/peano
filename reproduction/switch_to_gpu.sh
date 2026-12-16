#!/usr/bin/env bash
# Waits until both pilots have written checkpoint $1.pt, stops them, and resumes both
# from that checkpoint with all searchers on the GPU (gpus=[0,0]).
set -u
K="$1"; ROOT="$(cd "$(dirname "$0")/.." && pwd)"; R="$ROOT/reproduction/runs"
until [ -f "$R/pilot_R1/$K.pt" ] && [ -f "$R/pilot_R2/$K.pt" ]; do sleep 5; done
sleep 3
"$ROOT/reproduction/stop_runs.sh"; sleep 5; "$ROOT/reproduction/stop_runs.sh"; sleep 2
for X in R1 R2; do
  cp -r "$R/pilot_$X/.hydra" "$R/pilot_$X/.hydra-launch-before-it$((K+1))"
  echo "$(date -Is) DEVICE SWITCH: stopped after $K.pt, resuming with gpus=[0,0] (CPU searcher was the straggler)" >> "$R/pilot_$X/commands.log"
done
cd "$ROOT"
for X in R1 R2; do
  if [ $X = R1 ]; then IT=false; else IT=true; fi
  setsid nohup reproduction/run_trainer.sh pilot_$X '++trainer.seed=0' '++trainer.gpus=[0,0]' \
    trainer.iterations=50 trainer.batch_size=125 trainer.n_searchers=2 'eval_interval=[0,20]' \
    trainer.induce_tactics=$IT > /dev/null 2>&1 < /dev/null &
done
echo "relaunched at $(date -Is)"
