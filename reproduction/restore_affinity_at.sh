#!/usr/bin/env bash
# Usage: restore_affinity_at.sh "2026-12-16 23:00" -- re-allow all CPUs for the Peano processes.
T=$(date -d "$1" +%s); now=$(date +%s); [ $T -gt $now ] && sleep $((T-now))
all="0-$(( $(nproc) - 1 ))"
for p in $(ps -eo pid,args | awk '$2 ~ /peano\/\.venv\/bin\/python/ {print $1}'); do taskset -a -cp "$all" "$p" >/dev/null; done
echo "$(date -Is) affinity restored to $all" >> "$(dirname "$0")/results/thermal_log.csv"
