# susietorch

susietorch runs [susie-torch](https://github.com/lorcan7274/susie-torch) from R. It fine-maps GWAS regions with SuSiE on a GPU or the CPU, gives susieR 0.12.35's results, and returns objects that susieR can summarise and plot.

## Install

```r
remotes::install_github("lorcan7274/susie-torch", subdir = "r")
```

On first use, reticulate installs the Python package from the same commit, with PyTorch. On Linux, PyPI's PyTorch includes CUDA, a download of several gigabytes. To use a Python environment that already has susie-torch, set `RETICULATE_PYTHON` to its `python` before loading the package.

## Use

```r
library(susietorch)
fit <- susie_torch(z, R, n = 200000)  # Z-scores and the LD correlation matrix
fit$pip                               # posterior inclusion probabilities, named as z is
fit$sets$cs                           # credible sets, as susieR reports them
fit$ld_mismatch                       # the LD mismatch estimate s
susieR::susie_plot(fit, y = "PIP")
```

A matrix of Z-scores, one column per region on the same `R`, gives a list with one fit per column, and `mask` leaves out the variants a region lacks.

The defaults are gwas2atlas's: `scaled_prior_variance = 1e-4`, and purity checked over every pair of variants in a set. `susieR::susie_rss` starts from 0.2 and checks a random 100 variants of a larger set.

A float64 LD check of 16,000 variants needs more than 8 GB of GPU memory; on a smaller GPU, use `dtype = "float32"` or `check_ld = FALSE`. `?susie_torch` lists every argument.
