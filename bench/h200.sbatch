#!/bin/bash
#SBATCH --job-name=susie-torch-h200
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=susie-torch-h200-%j.out
# The GPU half of the benchmark, sized for a short slot: the tests; the timings, for batches of 1 to 1,024 regions
# (BATCHES), with eigendecomposition and matrix product timed alone too; the 16,000-variant float64 comparison an
# 8 GB GPU cannot hold; and the simulated regions against susieR. Each repeat of the timings is a fresh process;
# sizes up to 8,000 run 6 times and 12,000 and 16,000 run 3 times, and no repeat starts after MINUTES (25) minutes.
# FULL=1 adds every other comparison in the README. VALIDATE_ONLY=1 runs only the comparisons, all of them;
# LOCI adds the real loci validation/loci.sbatch kept there; REGIONS (8) times batches of one over that many
# genome-wide significant regions of each block. bench/run_cluster.sh submits it after
# its prepare job; on its own, run `bench/bench.py prepare --cache "$CACHE" --batches 1,8,64,256,1024` first, then
# bench/submit_h200.sh.
# Needs PYTHON with susie-torch[validate,test] and a CUDA build of torch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PYTHON=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
WORK=${WORK:-$PWD/h200-work}
CACHE=${CACHE:-$WORK/ukbb}
OUT=${OUT:-$PWD/h200-results/${SLURM_JOB_ID:-local}}
mkdir -p "$WORK" "$OUT"
# a requeue partition can stop this job and start it again from the top; begin each attempt with no results
rm -f "$OUT"/*.jsonl "$OUT"/*.txt "$OUT"/*.md "$OUT"/*.log
nvidia-smi
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; print(torch.__version__, torch.cuda.get_device_name())"
BATCHES=${BATCHES:-1,8,64,256,1024}
VALIDATE_ONLY=${VALIDATE_ONLY:-0}
[ "$VALIDATE_ONLY" = 1 ] && FULL=1

"$PYTHON" -m pytest -q -rs tests | tee "$OUT/tests.txt"

if [ "$VALIDATE_ONLY" != 1 ]; then
  "$PYTHON" bench/bench.py prepare --cache "$CACHE" --work "$WORK/bench" --no-download --batches "$BATCHES"

  start=$SECONDS
  for rep in 1 2 3 4 5 6; do
    if [ "$rep" -gt 1 ] && [ $((SECONDS - start)) -gt $((60 * ${MINUTES:-25})) ]; then
      echo "timings stopped after $((rep - 1)) repeats" | tee -a "$OUT/bench-gpu.log"
      break
    fi
    sizes=2000,4000,8000,12000,16000
    [ "$rep" -gt 3 ] && sizes=2000,4000,8000
    "$PYTHON" bench/bench.py batch --cache "$CACHE" --work "$WORK/bench" --no-download --sizes $sizes --repeats 1 \
      --first-repeat "$rep" --batches "$BATCHES" --out "$OUT/bench-gpu.jsonl" >> "$OUT/bench-gpu.log"
  done
  "$PYTHON" bench/bench.py kernels --cache "$CACHE" --work "$WORK/bench" --no-download --repeats 3 \
    --out "$OUT/bench-kernels.jsonl" >> "$OUT/bench-gpu.log"
  "$PYTHON" bench/bench.py table "$OUT/bench-gpu.jsonl" | tee "$OUT/bench-gpu.md"
fi

if [ -n "${REGIONS:-}" ]; then
  "$PYTHON" bench/bench.py batch --cache "$CACHE" --work "$WORK/bench" --no-download --batches 1 --regions "$REGIONS" \
    --max-masked 0 --repeats 3 --out "$OUT/bench-gpu-regions.jsonl" >> "$OUT/bench-gpu.log"
fi

modes="exact approx"
[ "$VALIDATE_ONLY" = 1 ] && modes=approx  # the comparison of every block below covers the exact check
for mode in $modes; do
  "$PYTHON" -m validation.batch compare --only ukbb-16k --work "$WORK/batch" --cache "$CACHE" --device cuda \
    --ld-check-mode $mode --out "$OUT/batch-16k-cuda-float64-$mode.jsonl" | tail -3 | tee "$OUT/batch-16k-$mode.txt"
done
"$PYTHON" -m validation.sim compare --work "$WORK/sim" --ref validation/reference/sim-refblas --device cuda \
  --out "$OUT/sim-refblas-cuda-float64.jsonl" | tail -3 | tee "$OUT/sim-refblas-cuda-float64.txt"

if [ "${FULL:-0}" = 1 ]; then
  for dtype in float64 float32; do
    "$PYTHON" -m validation.sim compare --work "$WORK/sim" --ref validation/reference/sim-defaults --device cuda \
      --scaled-prior-variance 0.2 --xcorr cov2cor --dtype $dtype --out "$OUT/sim-defaults-cuda-$dtype.jsonl" \
      | tail -3 | tee "$OUT/sim-defaults-cuda-$dtype.txt"
  done
  for run in sim-openblas:float64 sim-refblas:float32; do
    ref=${run%:*} dtype=${run#*:}
    "$PYTHON" -m validation.sim compare --work "$WORK/sim" --ref validation/reference/$ref --device cuda \
      --dtype $dtype --out "$OUT/$ref-cuda-$dtype.jsonl" | tail -3 | tee "$OUT/$ref-cuda-$dtype.txt"
  done
  "$PYTHON" -m validation.sim compare --work "$WORK/sim" --ref validation/reference/sim-susier0142 --susier 0.14.2 \
    --device cuda --out "$OUT/sim-susier0142-cuda-float64.jsonl" | tail -3 | tee "$OUT/sim-susier0142-cuda-float64.txt"
  for dtype in float64 float32; do
    "$PYTHON" -m validation.batch compare --work "$WORK/batch" --cache "$CACHE" --device cuda --dtype $dtype \
      --out "$OUT/batch-cuda-$dtype.jsonl" | tail -3 | tee "$OUT/batch-cuda-$dtype.txt"
  done
fi

if [ -n "${LOCI:-}" ]; then
  for dtype in float64 float32; do
    "$PYTHON" -m validation.loci compare --keep "$LOCI" --device cuda --dtype $dtype \
      --out "$OUT/loci-${NAME:-ad}-cuda-$dtype.jsonl" | tail -3 | tee "$OUT/loci-${NAME:-ad}-cuda-$dtype.txt"
  done
fi
