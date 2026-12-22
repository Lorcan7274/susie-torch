#!/bin/bash
#SBATCH --job-name=susie-torch-loci
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=susie-torch-loci-%j.out
# Real GWAS loci against susieR. Downloads the Alzheimer's disease GWAS of Bellenguez et al. (2022) from the GWAS
# Catalog, and its chains, into DATA; picks COUNT (20) loci spread across its range of signal and fetches their UK
# Biobank LD windows; runs gwas2atlas with validation/keep_rscript.py in place of Rscript, which keeps each region's
# inputs and susie_rss.R's outputs in $RUN/kept; then compares susie-torch with them on the CPU in float64 and float32.
# bench/h200.sbatch compares the same regions on the GPU when LOCI=$RUN/kept. CONFIG names another gwas2atlas config
# whose relative paths are in DATA, with PICK=0 if it lists its own loci. Needs PYTHON (susie-torch[validate] and
# gwas2atlas[genome]) and RSCRIPT (susieR 0.12.35); bench/run_followup.sh submits it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${RUN:?set RUN to an empty folder}"
PYTHON=${PYTHON:-python}
CONFIG=${CONFIG:-validation/loci/ad.yaml}
DATA=${DATA:-$RUN/data}
mkdir -p "$DATA/ukb_ld"
if [ "$CONFIG" = validation/loci/ad.yaml ]; then
  ftp=https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90027001-GCST90028000/GCST90027158/harmonised
  file=35379992-GCST90027158-MONDO_0004975.h.tsv.gz
  validation/fetch.sh "$ftp/$file" "$DATA/$file" e2c8be73b5aa7698c5e8878ae607fe85
  for chain in hg38/liftOver/hg38ToHg19 hg19/liftOver/hg19ToHg38; do
    validation/fetch.sh "https://hgdownload.soe.ucsc.edu/goldenPath/$chain.over.chain.gz" \
      "$DATA/${chain##*/}.over.chain.gz"
  done
fi
"$PYTHON" -m validation.loci prepare --config "$CONFIG" --data "$DATA" --run "$RUN"
if [ "${PICK:-1}" = 1 ]; then
  "$PYTHON" -m validation.loci pick --run "$RUN" --count "${COUNT:-20}"
  while read -r window; do
    for ext in npz gz; do
      validation/fetch.sh "https://broad-alkesgroup-ukbb-ld.s3.amazonaws.com/UKBB_LD/$window.$ext" \
        "$DATA/ukb_ld/$window.$ext"
    done
  done < "$RUN/windows.txt"
fi
KEEP_DIR=$RUN/kept REAL_RSCRIPT=${RSCRIPT:-Rscript} "$PYTHON" -m gwas2atlas.run "$RUN/config.yaml" \
  || echo "gwas2atlas stopped with status $?; comparing the regions it kept" >&2
[ "${KEEP_LD:-0}" = 1 ] || rm -rf "$DATA/ukb_ld"
for dtype in float64 float32; do
  out=$RUN/loci-${NAME:-ad}-cpu-$dtype
  "$PYTHON" -m validation.loci compare --keep "$RUN/kept" --dtype $dtype --out "$out.jsonl" | tail -3 | tee "$out.txt"
done
