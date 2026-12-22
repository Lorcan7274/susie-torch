#!/bin/bash
#SBATCH --job-name=susie-torch-loci
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=susie-torch-loci-%j.out
# Real GWAS loci against susieR. Runs gwas2atlas on CONFIG with validation/keep_rscript.py in place of Rscript, which
# keeps every region's inputs and susie_rss.R's outputs in $RUN/kept, then compares susie-torch with them on the CPU
# in float64 and float32. bench/h200.sbatch compares them on the GPU when LOCI=$RUN/kept.
# Needs CONFIG (a gwas2atlas YAML file), RUN (an empty folder), PYTHON (with susie-torch[validate] and gwas2atlas)
# and RSCRIPT (susieR 0.12.35), as bench/setup_cluster.sh prints. NAME (ptsd) names the result files.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${CONFIG:?set CONFIG to the gwas2atlas YAML file of the loci}" "${RUN:?set RUN to an empty folder}"
PYTHON=${PYTHON:-python}
NAME=${NAME:-ptsd}
"$PYTHON" -m validation.loci prepare --config "$CONFIG" --run "$RUN"
KEEP_DIR=$RUN/kept REAL_RSCRIPT=${RSCRIPT:-Rscript} "$PYTHON" -m gwas2atlas.run "$RUN/config.yaml"
for dtype in float64 float32; do
  "$PYTHON" -m validation.loci compare --keep "$RUN/kept" --dtype $dtype --out "$RUN/loci-$NAME-cpu-$dtype.jsonl" \
    | tail -3 | tee "$RUN/loci-$NAME-cpu-$dtype.txt"
done
