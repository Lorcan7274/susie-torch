# susietorch

susietorch runs [susie-torch](https://github.com/lorcan7274/susie-torch) from R. It fine-maps GWAS regions with SuSiE on a GPU or the CPU, gives susieR 0.12.35's results, and returns objects that susieR can summarise and plot.

## Install

```r
remotes::install_github("lorcan7274/susie-torch", subdir = "r")
```

On first use, reticulate installs the Python package from the same commit, with PyTorch. On Linux, PyPI's PyTorch includes CUDA, a download of several gigabytes. That automatic install happens only when reticulate manages Python itself. If you already point reticulate at an environment (`RETICULATE_PYTHON`, `use_virtualenv()`, or a virtualenv named `r-reticulate`), install susie-torch into it with `reticulate::py_install("susie-torch")`.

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

The defaults are `susieR::susie_rss`'s, except that purity is checked over every pair of variants in a set rather than a random 100, so results do not change between runs. Each fit also estimates the LD mismatch, as `susieR::estimate_s_rss` does; `check_ld = FALSE` skips it.

A float64 fit of 16,000 variants with the LD check used 11.5 GiB of GPU memory. On a smaller GPU, use `check_ld = FALSE`, `device = "cpu"`, or `dtype = "float32"`; float32 gave the same credible sets as susieR, but its PIPs differed by up to 3e-3 on real loci. `?susie_torch` lists every argument.
