#!/usr/bin/env bash
# Samples system resources every 30 s into reproduction/results/resources.csv
OUT="$(dirname "$0")/results/resources.csv"
mkdir -p "$(dirname "$OUT")"
[ -f "$OUT" ] || echo "time,mem_avail_mb,swap_used_mb,load1,gpu_mem_mb,gpu_util,n_python,python_rss_mb,battery_status,battery_pct" > "$OUT"
while true; do
  read -r avail <<<"$(free -m | awk 'NR==2{print $7}')"
  swap=$(free -m | awk 'NR==3{print $3}')
  load=$(cut -d' ' -f1 /proc/loadavg)
  g=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  np=$(pgrep -f "peano/.venv/bin/python|multiprocessing.spawn" | wc -l)
  rss=$(ps -o rss= -p "$(pgrep -d, -f 'peano/.venv/bin/python|multiprocessing.spawn')" 2>/dev/null | awk '{s+=$1} END{print int(s/1024)}')
  bs=$(cat /sys/class/power_supply/BAT*/status 2>/dev/null | head -1); bp=$(cat /sys/class/power_supply/BAT*/capacity 2>/dev/null | head -1)
  echo "$(date -Is),$avail,$swap,$load,$g,$np,$rss,$bs,$bp" >> "$OUT"
  sleep 30
done
