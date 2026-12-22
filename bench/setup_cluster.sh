#!/bin/bash
# One-time setup on a cluster login node, after loading Python 3.10 or later and R (on FASRC: `module load python R`).
# Makes a virtual environment with a CUDA build of torch, susie-torch and gwas2atlas; installs susieR 0.12.35 in your
# R library; downloads the susie_fast binary; then prints the variables bench/run_cluster.sh needs. Set TORCH_INDEX
# (e.g. https://download.pytorch.org/whl/cu126) if the GPU nodes' driver is older than the CUDA of the default torch.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV=${ENV:-$HOME/envs/susie-torch}
GWAS2ATLAS=${GWAS2ATLAS:-$HOME/gwas2atlas}
python3 -m venv "$ENV"
"$ENV/bin/pip" install --quiet --upgrade pip
"$ENV/bin/pip" install --quiet torch ${TORCH_INDEX:+--index-url "$TORCH_INDEX"}
"$ENV/bin/pip" install --quiet -e ".[validate,test,bench]"
[ -d "$GWAS2ATLAS" ] || git clone https://github.com/lorcan7274/gwas2atlas "$GWAS2ATLAS"
git -C "$GWAS2ATLAS" pull --ff-only --quiet
"$ENV/bin/pip" install --quiet -e "$GWAS2ATLAS[genome]"
Rscript -e 'lib <- Sys.getenv("R_LIBS_USER"); dir.create(lib, recursive = TRUE, showWarnings = FALSE)
  .libPaths(c(lib, .libPaths())); repos <- "https://cloud.r-project.org"
  if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", lib = lib, repos = repos)
  if (!requireNamespace("susieR", quietly = TRUE) || packageVersion("susieR") != "0.12.35")
    remotes::install_version("susieR", "0.12.35", lib = lib, repos = repos, upgrade = "never")
  cat("susieR", as.character(packageVersion("susieR")), "BLAS", extSoftVersion()[["BLAS"]], "\n")'
mkdir -p "$HOME/bin"
curl -fsSL -o "$HOME/bin/susie_fast" https://github.com/fast-genetics/susie_fast/releases/latest/download/susie_fast-x86_64-linux
chmod +x "$HOME/bin/susie_fast"
"$HOME/bin/susie_fast" selftest | tail -1
"$ENV/bin/python" -c "import torch; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
cat <<VARS
Set these before bench/run_cluster.sh:
export PYTHON=$ENV/bin/python RSCRIPT=$(command -v Rscript) SUSIE_FAST=$HOME/bin/susie_fast GWAS2ATLAS=$GWAS2ATLAS
VARS
