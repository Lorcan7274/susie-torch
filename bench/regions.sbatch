#!/bin/bash
#SBATCH --job-name=susie-torch-regions
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=susie-torch-regions-%j.out
# One region at a time over REGIONS (8) genome-wide significant regions of each block, with all of the job's cores:
# susie-torch's command line, susie_rss.R and, where SUSIE_FAST names a binary, susie_fast, each once per region in a
# fresh process; then each engine's PIPs against R's; then susie-torch's batch of one on the CPU over the same regions.
# Stops unless the CPU is CPU_MODEL (Platinum 8268, as in the earlier runs). bench/run_followup.sh submits it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PYTHON=${PYTHON:-python}
RSCRIPT=${RSCRIPT:-Rscript}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-8}}
SIZES=${SIZES:-2000,4000,8000,12000,16000}
WORK=${WORK:-$PWD/regions-work}
CACHE=${CACHE:-$WORK/ukbb}
OUT=${OUT:-$PWD/regions-results/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
model=$(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2-)
case "$model" in
  *"${CPU_MODEL:-Platinum 8268}"*) echo "CPU:$model" ;;
  *) echo "this node's CPU is$model, not ${CPU_MODEL:-Platinum 8268}; resubmit, or set CPU_MODEL" >&2; exit 1 ;;
esac
bench=("$PYTHON" bench/bench.py --cache "$CACHE" --work "$WORK/bench-regions" --no-download --repeats 1
       --regions "${REGIONS:-8}" --threads "$THREADS" --out "$OUT/bench-regions.jsonl")
for size in ${SIZES//,/ }; do
  "${bench[@]}" cli --sizes "$size" --engine torch --label "susie-torch, CPU"
  "${bench[@]}" cli --sizes "$size" --engine r --rscript "$RSCRIPT" --label R
  if [ -n "${SUSIE_FAST:-}" ]; then
    "${bench[@]}" cli --sizes "$size" --engine susie_fast --susie-fast "$SUSIE_FAST" --label susie_fast
  fi
done
"$PYTHON" bench/bench.py agree --work "$WORK/bench-regions" --sizes "$SIZES" | tee "$OUT/agree-regions.md"
"${bench[@]}" batch --device cpu --sizes "$SIZES" --batches 1 --max-masked 0 --cooldown 0
