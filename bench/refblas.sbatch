#!/bin/bash
#SBATCH --job-name=susie-torch-refblas
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --array=0-7
#SBATCH --output=susie-torch-refblas-%A_%a.out
# susie_rss.R with R's reference BLAS on one core: array task k fits the k-th genome-wide significant region of each
# block at every size, in a folder of its own; about 2.5 hours at 16,000 variants. REFBLAS_RSCRIPT must load
# susieR 0.12.35. Stops unless the CPU is CPU_MODEL (Platinum 8268). bench/run_followup.sh submits it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${REFBLAS_RSCRIPT:?set REFBLAS_RSCRIPT to an Rscript with reference BLAS that loads susieR 0.12.35}"
PYTHON=${PYTHON:-python}
WORK=${WORK:-$PWD/regions-work}
CACHE=${CACHE:-$WORK/ukbb}
OUT=${OUT:-$PWD/regions-results/${SLURM_ARRAY_JOB_ID:-local}}
task=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$OUT"
model=$(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2-)
case "$model" in
  *"${CPU_MODEL:-Platinum 8268}"*) echo "CPU:$model" ;;
  *) echo "this node's CPU is$model, not ${CPU_MODEL:-Platinum 8268}; resubmit, or set CPU_MODEL" >&2; exit 1 ;;
esac
"$PYTHON" bench/bench.py cli --engine r --rscript "$REFBLAS_RSCRIPT" --label "R, reference BLAS" --threads 1 \
  --cache "$CACHE" --work "$WORK/refblas-$task" --no-download --repeats 1 --regions 1 --first-region "$task" \
  --sizes "${SIZES:-2000,4000,8000,12000,16000}" --out "$OUT/bench-refblas-$task.jsonl"
