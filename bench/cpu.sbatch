#!/bin/bash
#SBATCH --job-name=susie-torch-cpu
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=susie-torch-cpu-%j.out
# The CPU half of the benchmark, on one node with no GPU: submit it to a CPU partition with
# `sbatch --partition=<name> bench/cpu.sbatch`. It times, with all of the job's cores:
#   one region at a time, susie_rss.R against susie-torch's command line, alternating, each run a fresh process,
#   6 times up to 8,000 variants and 3 times at 12,000 and 16,000;
#   many regions at once: R in one single-thread process per core, and susie-torch fitting them as one batch.
# RSCRIPT must load susieR 0.12.35; the results record its BLAS. REFBLAS_RSCRIPT, if set, adds an R that uses
# reference BLAS, on one thread, 3 times up to 8,000 variants (it takes 85 minutes at 16,000). SUSIE_FAST, if set to a
# susie_fast binary, adds it to both: it has no LD check, so it is compared on the fit alone, and R and susie-torch
# then also run many regions without the LD check. Run `bench/bench.py prepare --cache "$CACHE"` first.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PYTHON=${PYTHON:-python}
RSCRIPT=${RSCRIPT:-Rscript}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-8}}
WORK=${WORK:-$PWD/h200-work}
CACHE=${CACHE:-$WORK/ukbb}
OUT=${OUT:-$PWD/cpu-results/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
lscpu | head -20
"$PYTHON" bench/bench.py prepare --cache "$CACHE" --work "$WORK/bench-cpu" --no-download \
  --sizes "${SIZES:-2000,4000,8000,12000,16000}"
bench=("$PYTHON" bench/bench.py --cache "$CACHE" --work "$WORK/bench-cpu" --no-download --repeats 1)
for rep in 1 2 3 4 5 6; do
  sizes=${SIZES:-2000,4000,8000,12000,16000}
  [ "$rep" -gt 3 ] && sizes=${SMALL_SIZES:-2000,4000,8000}
  "${bench[@]}" cli --first-repeat $rep --engine torch --label "susie-torch, CPU" --threads "$THREADS" \
    --sizes "$sizes" --out "$OUT/bench-cpu.jsonl"
  "${bench[@]}" cli --first-repeat $rep --engine r --rscript "$RSCRIPT" --label R --threads "$THREADS" \
    --sizes "$sizes" --out "$OUT/bench-cpu.jsonl"
  if [ -n "${SUSIE_FAST:-}" ]; then
    "${bench[@]}" cli --first-repeat $rep --engine susie_fast --susie-fast "$SUSIE_FAST" --label susie_fast \
      --threads "$THREADS" --sizes "$sizes" --out "$OUT/bench-cpu.jsonl"
  fi
  if [ -n "${REFBLAS_RSCRIPT:-}" ] && [ "$rep" -le 3 ]; then
    "${bench[@]}" cli --first-repeat $rep --engine r --rscript "$REFBLAS_RSCRIPT" --label "R, reference BLAS" \
      --threads 1 --sizes "${REFBLAS_SIZES:-2000,4000,8000}" --out "$OUT/bench-cpu.jsonl"
  fi
done
"$PYTHON" bench/bench.py agree --work "$WORK/bench-cpu" --sizes "${SIZES:-2000,4000,8000,12000,16000}" \
  | tee "$OUT/agree.md"
for rep in 1 2 3; do
  sizes=${PARALLEL_SIZES:-4000,12000}
  [ "$rep" -gt 1 ] && sizes=${PARALLEL_SMALL_SIZES:-4000}
  "${bench[@]}" parallel --first-repeat $rep --engine r --rscript "$RSCRIPT" --label R --processes "$THREADS" \
    --threads 1 --sizes "$sizes" --out "$OUT/bench-parallel.jsonl"
  if [ -n "${SUSIE_FAST:-}" ]; then
    "${bench[@]}" parallel --first-repeat $rep --engine r --rscript "$RSCRIPT" --label R --processes "$THREADS" \
      --threads 1 --check-ld FALSE --sizes "$sizes" --out "$OUT/bench-parallel.jsonl"
    "${bench[@]}" parallel --first-repeat $rep --engine susie_fast --susie-fast "$SUSIE_FAST" --label susie_fast \
      --processes "$THREADS" --threads 1 --sizes "$sizes" --out "$OUT/bench-parallel.jsonl"
  fi
done
"${bench[@]}" batch --repeats 3 --device cpu --threads "$THREADS" --batches 1,8,64 --max-masked 0 --cooldown 0 \
  --sizes "${PARALLEL_SIZES:-4000,12000}" --out "$OUT/bench-batch-cpu.jsonl"
"$PYTHON" bench/bench.py table "$OUT"/bench-*.jsonl | tee "$OUT/bench-cpu.md"
