#!/bin/bash
# Shows whether an H200 is free: the partitions that have them, each node's state and GPUs in use, the queue, and
# when Slurm would start the GPU job if it were submitted now (sbatch --test-only submits nothing), keeping off the
# nodes in H200_EXCLUDE if that is set.
set -uo pipefail
cd "$(dirname "$0")/.."
echo "== Partitions with H200s (partition, GPUs per node, availability, nodes, state)"
sinfo -h -o "%20P %45G %8a %6D %T" | grep -i h200 || echo "none that you can see"
read -r partition gres < <(bench/h200_partition.sh) || exit 1
echo
echo "== Nodes of $partition (node, state, GPUs, GPUs in use)"
sinfo -h -p "$partition" -N -O "NodeList:16,StateCompact:10,Gres:40,GresUsed:50" 2>/dev/null | sort -u ||
  sinfo -h -p "$partition" -N -o "%16N %10T %G" | sort -u
echo
echo "== Jobs in $partition"
squeue -h -p "$partition" -o "%T" | sort | uniq -c
echo
echo "== Your jobs"
squeue -h -u "${USER:-$(whoami)}" -o "%10i %20j %10P %8T %10M %R"
echo
echo "== When the GPU job would start if submitted now"
sbatch --test-only --partition "$partition" --gres "${gres}:1" ${H200_EXCLUDE:+--exclude "$H200_EXCLUDE"} \
  bench/h200.sbatch 2>&1 | tail -1
