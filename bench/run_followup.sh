#!/bin/bash
# The follow-up runs in one command, after bench/run_cluster.sh has filled CACHE. It updates gwas2atlas and submits:
#   bench/regions.sbatch: susie-torch, R and susie_fast over 8 genome-wide significant regions of each block;
#   bench/refblas.sbatch: R with reference BLAS over the same regions, one per array task;
#   validation/loci.sbatch: the Alzheimer's disease loci against susieR on the CPU;
#   bench/h200.sbatch, once the loci are done: every comparison the H200 has not run, the same loci, and batches of one
#     over the same regions;
#   collect, once all have ended: packs the results, without the inputs, into RUN.tar.gz.
# Needs PYTHON, RSCRIPT, REFBLAS_RSCRIPT, GWAS2ATLAS, CPU_PARTITION and CACHE. Optional: SUSIE_FAST, RUN,
# H200_PARTITION with H200_GRES, H200_EXCLUDE.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYTHON:?set PYTHON to the python of the environment with susie-torch}"
: "${RSCRIPT:?set RSCRIPT to an Rscript with OpenBLAS that loads susieR 0.12.35}"
: "${REFBLAS_RSCRIPT:?set REFBLAS_RSCRIPT to an Rscript with reference BLAS that loads susieR 0.12.35}"
: "${GWAS2ATLAS:?set GWAS2ATLAS to a gwas2atlas checkout}"
: "${CPU_PARTITION:?set CPU_PARTITION to a CPU partition}"
: "${CACHE:?set CACHE to the folder of UK Biobank blocks bench/run_cluster.sh used}"
git -C "$GWAS2ATLAS" pull --ff-only --quiet
"$PYTHON" -m pip install --quiet -e "$GWAS2ATLAS[genome]" -e ".[validate,test,bench]"
for r in "$RSCRIPT" "$REFBLAS_RSCRIPT"; do "$r" -e 'stopifnot(packageVersion("susieR") == "0.12.35")'; done
read -r h200_partition h200_gres < <(bench/h200_partition.sh)
node=()
[ -z "${H200_EXCLUDE:-}" ] || node=(--exclude "$H200_EXCLUDE")
export RUN=${RUN:-$PWD/bench-run/followup-$(date +%Y%m%d-%H%M%S)}
export WORK=$RUN/work CACHE PYTHON RSCRIPT REFBLAS_RSCRIPT GWAS2ATLAS SUSIE_FAST=${SUSIE_FAST:-}
mkdir -p "$RUN"
cpu=(sbatch --parsable --partition "$CPU_PARTITION")
regions=$(OUT=$RUN/cpu "${cpu[@]}" --output "$RUN/regions-%j.out" bench/regions.sbatch)
refblas=$(OUT=$RUN/cpu "${cpu[@]}" --output "$RUN/refblas-%A_%a.out" bench/refblas.sbatch)
loci=$(RUN=$RUN/loci "${cpu[@]}" --output "$RUN/loci-%j.out" validation/loci.sbatch)
gpu=$(OUT=$RUN/h200 VALIDATE_ONLY=1 REGIONS=8 LOCI=$RUN/loci/kept sbatch --parsable --dependency "afterok:$loci" \
  --partition "$h200_partition" --gres "${h200_gres}:1" ${node[@]+"${node[@]}"} --output "$RUN/h200-%j.out" \
  bench/h200.sbatch)
collect=$("${cpu[@]}" --dependency "afterany:$regions:$refblas:$loci:$gpu" --cpus-per-task 1 --mem 4G \
  --time 00:20:00 --job-name susie-torch-collect --output "$RUN/collect-%j.out" \
  --wrap "tar -czf $RUN.tar.gz --exclude work --exclude data --exclude kept --exclude gwas2atlas \
-C $(dirname "$RUN") $(basename "$RUN")")
echo "regions $regions, refblas $refblas, loci $loci, then h200 $gpu ($h200_partition), then collect $collect"
echo "results: $RUN.tar.gz once collect has run; follow with: squeue -u ${USER:-$(whoami)}"
