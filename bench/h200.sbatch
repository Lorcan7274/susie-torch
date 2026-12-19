#!/bin/bash
#SBATCH --job-name=susie-torch-h200
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --output=susie-torch-h200-%j.out
# GPU validation and benchmarks; submit with bench/submit_h200.sh, which picks the H200 partition and gres, or run
# it with bash on a node that already has the GPU.
# Needs PYTHON with susie-torch[validate] and CUDA torch installed, and GWAS2ATLAS pointing at a gwas2atlas checkout.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PYTHON=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
: "${GWAS2ATLAS:?set GWAS2ATLAS to a gwas2atlas checkout}"
WORK=${WORK:-$PWD/h200-work}
OUT=${OUT:-$PWD/h200-results/${SLURM_JOB_ID:-local}}
mkdir -p "$WORK" "$OUT"
nvidia-smi
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; print(torch.__version__, torch.cuda.get_device_name())"

"$PYTHON" -m pytest -q -rs tests | tee "$OUT/tests.txt"

for run in sim-refblas:float64 sim-openblas:float64 sim-refblas:float32; do
  ref=${run%:*} dtype=${run#*:}
  "$PYTHON" -m validation.sim compare --work "$WORK/sim" --ref validation/reference/$ref --device cuda --dtype $dtype \
    --out "$OUT/sim-$ref-cuda-$dtype.jsonl" | tail -3 | tee "$OUT/sim-$ref-cuda-$dtype.txt"
done
"$PYTHON" -m validation.sim compare --work "$WORK/sim" --ref validation/reference/sim-susier0142 --susier 0.14.2 \
  --device cuda --out "$OUT/sim-susier0142-cuda-float64.jsonl" | tail -3 | tee "$OUT/sim-susier0142-cuda-float64.txt"
for dtype in float64 float32; do
  "$PYTHON" -m validation.batch compare --work "$WORK/batch" --cache "$WORK/ukbb" --gwas2atlas "$GWAS2ATLAS" \
    --device cuda --dtype $dtype --out "$OUT/batch-cuda-$dtype.jsonl" | tail -3 | tee "$OUT/batch-cuda-$dtype.txt"
done
"$PYTHON" -m validation.batch compare --work "$WORK/batch" --cache "$WORK/ukbb" --gwas2atlas "$GWAS2ATLAS" \
  --device cuda --ld-check-mode approx --out "$OUT/batch-cuda-approx.jsonl" | tail -3 | tee "$OUT/batch-cuda-approx.txt"

"$PYTHON" bench/bench.py gpu --work "$WORK/bench" --cache "$WORK/ukbb" --gwas2atlas "$GWAS2ATLAS" \
  --out "$OUT/bench-gpu.jsonl"
"$PYTHON" bench/bench.py table "$OUT/bench-gpu.jsonl" | tee "$OUT/bench-gpu.md"
