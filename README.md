# susie-torch

SuSiE fine-mapping of GWAS summary statistics in PyTorch, on a GPU or the CPU.

**On an NVIDIA H200, susie-torch fine-maps a 16,000-variant region 80 times faster than susieR: 3.6 s against 291 s.** It gives the same PIPs and credible sets as susieR 0.12.35, and on one shared LD block it fits 90,920 regions an hour, against susieR's 49.

| One 16,000-variant region | Seconds |
|---|---:|
| susieR 0.12.35, 8 CPU cores | 291 |
| susie-torch, 8 CPU cores | 130 |
| susie-torch, NVIDIA H200 | **3.6** |

<p align="center"><img src="bench/figures/one_region.svg" alt="Seconds per region against LD block size for each engine" width="720"></p>

## Install

```bash
pip install "susie-torch @ git+https://github.com/lorcan7274/susie-torch"
```

It needs Python 3.10 and PyTorch 2.1 or later. For a GPU, install a CUDA build of PyTorch first.

## Usage

```python
from susie_torch import fit

result = fit(z, R, n=200_000)  # Z-scores and the LD correlation matrix
result.pip                     # posterior inclusion probabilities
result.cs                      # each variant's credible set, NaN outside every set
result.s                       # LD mismatch estimate
```

To fit many regions on one LD matrix, give `fit_batch` one column of Z-scores per region. `mask` marks the variants each region has; the others are left out of its fit.

```python
from susie_torch import fit_batch

out = fit_batch(Z, R, n=200_000, mask=present)
out.pip[:, 0]  # the first region's PIPs
```

The command line takes the same arguments as gwas2atlas's `susie_rss.R` and writes the same files:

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

Timed on FASRC's Cannon cluster, with 8 cores of an Intel Xeon Platinum 8268 and one NVIDIA H200, on UK Biobank LD blocks with n = 200,000 and L = 10. Each point in the first figure is the median over 8 regions per block. susie_fast is a Rust version of `susie_rss` without the LD check.

<p align="center"><img src="bench/figures/many_regions.svg" alt="Regions per hour against the number of regions sharing one LD block" width="720"></p>

On one 12,000-variant block, the H200 fits 90,920 regions an hour in batches of 1,024; susieR fits 49 an hour, 8 at a time. Tables and how to rerun them are in [bench/README.md](bench/README.md).

## Accuracy

<p align="center"><img src="bench/figures/accuracy.svg" alt="Largest PIP difference from susieR in each fit" width="720"></p>

susie-torch was checked against susieR on 143 simulated regions, 70 regions with masked variants, and 20 loci of the Alzheimer's disease GWAS of [Bellenguez et al. (2022)](https://doi.org/10.1038/s41588-022-01024-z), on the CPU and two GPUs. In float64, the default, every fit matched: PIPs within 3e-8, and the same credible sets, convergence and LD mismatch estimate. float32 also gives the same credible sets, but its PIPs differed by up to 3e-3 on the real loci. Details are in [validation/README.md](validation/README.md).

## Differences from `susieR::susie_rss`

The defaults are those of gwas2atlas's `susie_rss.R`, which differ from `susieR::susie_rss` in three ways:

| Setting | susie-torch | `susieR::susie_rss` |
|---|---|---|
| `scaled_prior_variance` | 1e-4 | 0.2 |
| Purity of a credible set | minimum over all pairs | minimum over a random 100 in larger sets |
| A missing Z-score | NaN in the LD check, 0 in the fit | 0 in both |

`susier="0.14.2"` matches the current CRAN release instead.

## Licence

MIT
