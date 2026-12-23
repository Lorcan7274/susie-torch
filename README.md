# susie-torch

susie-torch fine-maps GWAS regions from summary statistics with SuSiE and gives the answer susieR 0.12.35 gives in gwas2atlas's `susie_rss.R`.
It runs in PyTorch on a CUDA GPU or the CPU and fits many sets of Z-scores against one LD matrix in a single call; on an NVIDIA H200 a 16,000-variant region took 3.6 s, against 291 s for susieR with OpenBLAS on 8 CPU cores.
In 1,496 float64 fits checked against susieR on CPUs and GPUs, 40 of them on real loci of an Alzheimer's disease GWAS, PIPs differed by at most 3e-8, and credible sets, convergence flags, error messages and the LD mismatch estimate all matched.

<p align="center"><img src="bench/figures/one_region.svg" alt="Seconds per region against LD block size for each engine" width="720"></p>

## Install

```bash
pip install "susie-torch @ git+https://github.com/lorcan7274/susie-torch"
```

It needs Python 3.10 or later, numpy and torch 2.1 or later; for a GPU, install a CUDA build of torch first.

## Usage

```python
from susie_torch import fit

result = fit(z, R, n=200_000)  # Z-scores and LD correlations, numpy or torch
result.pip                     # posterior inclusion probability of each variant
result.cs                      # credible set of each variant, from 1; NaN outside every set
result.converged, result.s     # whether IBSS converged, and the LD mismatch estimate
```

`fit_batch` fits many regions that share one LD matrix, such as many GWAS at one locus. `mask` is `False` where a region lacks a variant, and that region is then fitted as susieR would fit its own submatrix.

```python
from susie_torch import fit_batch

out = fit_batch(Z, R, n=sample_sizes, mask=present)  # Z is p x G, one column per region
out.pip[:, g], out.cs[:, g], out.s[g], out.error[g]
```

`n`, `L`, `coverage`, `estimate_residual_variance` and `check_ld` take one value or one per column. Where susieR would stop, `out.error[g]` holds its message and the column's results are NaN. `ld_check_mode="approx"` computes every masked column's `s` from one eigendecomposition of the full matrix; it changes only `s`, by up to 2e-4 on UK Biobank LD.

The command line takes the 9 arguments of `susie_rss.R` and writes the same two files:

```bash
susie-torch Z_FILE LD_F32 N MAX_CAUSAL COVERAGE OUT_PREFIX PRIOR_FILE ESTIMATE_RESIDUAL_VARIANCE CHECK_LD --device cuda
```

From R, the [susietorch](r/README.md) package returns fits that susieR can summarise and plot:

```r
remotes::install_github("lorcan7274/susie-torch", subdir = "r")
fit <- susietorch::susie_torch(z, R, n = 200000)
susieR::susie_plot(fit, y = "PIP")
```

## Benchmark

Runs used FASRC's Cannon cluster: 8 cores of an Intel Xeon Platinum 8268 for the CPU, and one NVIDIA H200. susieR 0.12.35 ran through `susie_rss.R` with OpenBLAS on 8 cores and with R's reference BLAS on one. susie_fast 2.2.4, a Rust rewrite of `susie_rss()`, has no LD check and uses one core per region. Each point of the one-region figure is the median over 8 regions of a UK Biobank LD block, each with a genome-wide significant variant, n = 200,000 and L = 10; every engine's PIPs matched R's to 2.3e-9.

<p align="center"><img src="bench/figures/many_regions.svg" alt="Regions per hour against the number of regions sharing one LD block" width="720"></p>

On a shared 12,000-variant block the H200 fitted 90,920 regions an hour in batches of 1,024, and R 49 an hour running 8 regions at once. Part of that gap is the LD check: susie-torch runs it once per block, R once per region. Without it, the rates were 95,327 and 422, and susie_fast fitted 1,054. Tables, raw runs and how to rerun them are in [bench/README.md](bench/README.md).

## Accuracy

<p align="center"><img src="bench/figures/accuracy.svg" alt="Largest PIP difference from susieR in each fit" width="720"></p>

susie-torch was compared with susieR on 143 simulated regions, on 70 regions with masked variants on simulated and UK Biobank LD, and on 20 loci of the Alzheimer's disease GWAS of [Bellenguez et al. (2022)](https://doi.org/10.1038/s41588-022-01024-z), with their own Z-scores and UK Biobank LD, fitted as gwas2atlas fits them. The comparisons ran on the CPU, an RTX 4070 Laptop GPU and an H200. Fits in the column marked 0 matched susieR's PIPs exactly.

Every float64 fit with the default exact LD check met all four criteria: every PIP within 1e-6 of susieR's (the largest difference was 2.7e-8), the same credible sets, the same convergence flag, and an LD mismatch estimate `s` within 1e-6. float64 is the default.

float32 gave the same credible sets and convergence flags in every fit, but its numbers do not match susieR's. At the APOE locus its PIPs differed by 2.8e-3 on the CPU and 1.1e-4 on the H200, and its `s` missed the criterion at 16 of the 20 loci on the CPU and all 20 on the H200, by up to 2.9e-5. On simulated regions, one region missed the PIP criterion on each device, by up to 1.9e-6. Details are in [validation/README.md](validation/README.md).

## Differences from `susieR::susie_rss`

The defaults follow `susie_rss.R`, which calls `susie_suff_stat` after adjusting each Z-score as `z * sqrt((n-1)/(z^2+n-2))`. Three settings differ from `susieR::susie_rss`:

| Setting | susie-torch and `susie_rss.R` | `susieR::susie_rss` |
|---|---|---|
| `scaled_prior_variance` | 1e-4 | 0.2 |
| Purity of a credible set | minimum over all pairs | minimum over a random 100 in larger sets |
| A missing Z-score | NaN in the LD check, 0 in the fit | 0 in both |

`susier="0.14.2"` reproduces the current CRAN release, which weighs prior weights differently; no default differs between the two releases.

## Licence

MIT
