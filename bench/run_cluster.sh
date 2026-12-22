#!/bin/bash
# The whole benchmark on a Slurm cluster, in one command. It submits four jobs and returns:
#   prepare, on a CPU node: downloads the UK Biobank LD blocks and draws every region's Z-scores;
#   cpu.sbatch and h200.sbatch, once prepare has succeeded, side by side;
#   collect, once both have ended: draws the figures and packs everything into RUN.tar.gz to download.
# Needs: PYTHON (with susie-torch[validate,test,bench] and a CUDA build of torch), RSCRIPT (loads susieR 0.12.35),
# GWAS2ATLAS (a gwas2atlas checkout), CPU_PARTITION. Optional: SUSIE_FAST (a susie_fast binary), RUN (where
# everything goes; default bench-run/<date>), CACHE (where the LD blocks are kept, reused across runs),
# H200_PARTITION with H200_GRES to skip the sinfo lookup, and H200_EXCLUDE to keep the GPU job off those nodes.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYTHON:?set PYTHON to the python of the environment with susie-torch}"
: "${RSCRIPT:?set RSCRIPT to an Rscript that loads susieR 0.12.35}"
: "${GWAS2ATLAS:?set GWAS2ATLAS to a gwas2atlas checkout}"
: "${CPU_PARTITION:?set CPU_PARTITION to a CPU partition}"
read -r h200_partition h200_gres < <(bench/h200_partition.sh)
node=()
[ -z "${H200_EXCLUDE:-}" ] || node=(--exclude "$H200_EXCLUDE")
export RUN=${RUN:-$PWD/bench-run/$(date +%Y%m%d-%H%M%S)}
export CACHE=${CACHE:-$PWD/bench-run/ukbb}
export WORK=$RUN/work BATCHES=${BATCHES:-1,8,64,256,1024}
export PYTHON RSCRIPT GWAS2ATLAS SUSIE_FAST=${SUSIE_FAST:-}
mkdir -p "$RUN" "$CACHE"
"$PYTHON" -c "import torch, matplotlib, pandas; assert torch.version.cuda, 'this torch has no CUDA build'; \
print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
"$RSCRIPT" -e 'stopifnot(packageVersion("susieR") == "0.12.35")'
[ -z "$SUSIE_FAST" ] || "$SUSIE_FAST" --version

prep=$(sbatch --parsable --partition "$CPU_PARTITION" --cpus-per-task 8 --mem 32G --time 02:00:00 \
  --job-name susie-torch-prepare --output "$RUN/prepare-%j.out" \
  --wrap "$PYTHON bench/bench.py prepare --cache $CACHE --work $WORK/prepare --gwas2atlas $GWAS2ATLAS --batches $BATCHES")
cpu=$(OUT=$RUN/cpu sbatch --parsable --dependency "afterok:$prep" --partition "$CPU_PARTITION" \
  --output "$RUN/cpu-%j.out" bench/cpu.sbatch)
gpu=$(OUT=$RUN/h200 sbatch --parsable --dependency "afterok:$prep" --partition "$h200_partition" \
  --gres "${h200_gres}:1" ${node[@]+"${node[@]}"} --output "$RUN/h200-%j.out" bench/h200.sbatch)
collect=$(sbatch --parsable --dependency "afterany:$cpu:$gpu" --partition "$CPU_PARTITION" --cpus-per-task 2 \
  --mem 8G --time 00:30:00 --job-name susie-torch-collect --output "$RUN/collect-%j.out" \
  --wrap "bash bench/collect.sh")
echo "prepare $prep, then cpu $cpu and h200 $gpu ($h200_partition${H200_EXCLUDE:+ except $H200_EXCLUDE}, ${h200_gres}:1)," \
  "then collect $collect"
echo "results: $RUN.tar.gz once collect has run; follow with: squeue -u ${USER:-$(whoami)}"
