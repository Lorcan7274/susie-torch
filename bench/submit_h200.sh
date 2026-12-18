#!/bin/bash
# Finds this cluster's H200 partition and GPU gres with sinfo, then submits bench/h200.sbatch there.
set -euo pipefail
line=$(sinfo -h -o "%20P %45G" | grep -i h200 | head -1)
if [ -z "$line" ]; then
  echo "sinfo lists no partition with H200 GPUs" >&2
  exit 1
fi
partition=$(echo "$line" | awk '{print $1}' | tr -d '*')
gres=$(echo "$line" | tr ',' '\n' | grep -io 'gpu:[^:( ]*h200[^:( ]*' | head -1)
echo "partition $partition, gres ${gres}:1"
cd "$(dirname "$0")/.."
sbatch --partition "$partition" --gres "${gres}:1" "$@" bench/h200.sbatch
