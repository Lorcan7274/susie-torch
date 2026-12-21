#!/bin/bash
# Submits bench/h200.sbatch to this cluster's H200 partition, found with bench/h200_partition.sh; keeping off the
# nodes in H200_EXCLUDE if that is set.
set -euo pipefail
cd "$(dirname "$0")/.."
read -r partition gres < <(bench/h200_partition.sh)
echo "partition $partition, gres ${gres}:1"
sbatch --partition "$partition" --gres "${gres}:1" ${H200_EXCLUDE:+--exclude "$H200_EXCLUDE"} "$@" bench/h200.sbatch
