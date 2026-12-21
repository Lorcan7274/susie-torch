#!/bin/bash
# Prints the partition and the GPU gres name of this cluster's H200s, from sinfo; H200_PARTITION and H200_GRES override.
set -euo pipefail
if [ -n "${H200_PARTITION:-}" ] && [ -n "${H200_GRES:-}" ]; then
  echo "$H200_PARTITION $H200_GRES"
  exit 0
fi
line=$(sinfo -h -o "%20P %45G" | grep -i h200 | head -1 || true)
if [ -z "$line" ]; then
  echo "sinfo lists no partition with H200 GPUs that you can see; set H200_PARTITION and H200_GRES" >&2
  exit 1
fi
partition=$(echo "$line" | awk '{print $1}' | tr -d '*')
gres=$(echo "$line" | tr ',' '\n' | grep -io 'gpu:[^:( ]*h200[^:( ]*' | head -1)
echo "${H200_PARTITION:-$partition} ${H200_GRES:-$gres}"
