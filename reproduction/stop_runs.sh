#!/usr/bin/env bash
# Stops all trainer/searcher processes of this repo's venv (matches the interpreter path only,
# so it never matches the invoking shell).
for pid in $(ps -eo pid,args | awk '$2 ~ /peano\/\.venv\/bin\/python/ {print $1}'); do kill "$pid"; done
