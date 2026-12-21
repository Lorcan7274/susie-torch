#!/bin/bash
# Draws the figures and tables from a finished bench/run_cluster.sh run and packs RUN into RUN.tar.gz.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${RUN:?set RUN to the run directory}"
PYTHON=${PYTHON:-python}
mkdir -p "$RUN/figures"
results=("$RUN"/cpu/bench-*.jsonl "$RUN"/h200/bench-*.jsonl bench/results/rtx4070-laptop.jsonl)
existing=()
for f in "${results[@]}"; do [ -e "$f" ] && existing+=("$f"); done
"$PYTHON" bench/bench.py table "${existing[@]}" > "$RUN/tables.md"
"$PYTHON" bench/plots.py "${existing[@]}" --h200-validation "$RUN/h200" --out "$RUN/figures"
"$PYTHON" bench/plots.py "${existing[@]}" --h200-validation "$RUN/h200" --out "$RUN/figures" --format png
tar -czf "$RUN.tar.gz" --exclude work -C "$(dirname "$RUN")" "$(basename "$RUN")"
ls -la "$RUN.tar.gz"
