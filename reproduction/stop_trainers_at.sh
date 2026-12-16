#!/usr/bin/env bash
# Usage: stop_trainers_at.sh "2026-12-17 18:00"  -- stops only the pilot trainer process trees at that time.
set -u
T=$(date -d "$1" +%s); now=$(date +%s); [ $T -gt $now ] && sleep $((T-now))
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for pid in $(ps -eo pid,args | awk '/trainer.py hydra.run.dir=.*pilot_R/ && !/awk/ {print $1}'); do
  for c in $(ps -o pid= --ppid "$pid"); do kill "$c" 2>/dev/null; done
  kill "$pid" 2>/dev/null
done
for C in R1 R2; do echo "$(date -Is) STOPPED at agreed laptop deadline ($1)" >> "$ROOT/reproduction/runs/pilot_$C/commands.log"; done
