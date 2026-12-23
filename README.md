# susie-torch

SuSiE fine-mapping of GWAS summary statistics in PyTorch, on a GPU or the CPU.

<h3 align="center">80× faster than susieR on an NVIDIA H200</h3>
<p align="center">A 16,000-variant region in 3.6 s, against 291 s for susieR on 8 CPU cores,<br>with the same PIPs and credible sets as susieR 0.12.35.</p>

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/figures/one_region-dark.svg">
  <img src="bench/figures/one_region.svg" alt="Seconds per region against LD block size for each engine" width="720">
</picture></p>

## Install

```bash
pip install "susie-torch @ git+https://github.com/lorcan7274/susie-torch"
```

It needs Python 3.10 and PyTorch 2.1 or later. For a GPU, install a CUDA build of PyTorch first.

## Usage

### Python

```python
from susie_torch import fit

result = fit(z, R, n=200_000)  # Z-scores, LD correlation matrix, GWAS sample size
result.pip                     # posterior inclusion probability of each variant
result.cs                      # credible set of each variant: 1, 2, ..., or NaN
result.s                       # LD mismatch estimate
```

It runs on the GPU when there is one; `device="cpu"` forces the CPU. To fit many GWAS that share an LD matrix, pass one column of Z-scores per GWAS to `fit_batch`:

```python
from susie_torch import fit_batch

out = fit_batch(Z, R, n=200_000)
out.pip[:, 0]  # PIPs of the first GWAS
```

### Command line

```bash
# Z-scores, LD (float32), n, L, coverage, output prefix, prior weights, estimate residual variance, LD check
susie-torch z.txt ld.f32 200000 10 0.95 out none FALSE TRUE
```

`z.txt` holds one Z-score per line and `ld.f32` the LD matrix as raw float32, as `R.astype("float32").tofile("ld.f32")` writes it. The command writes each variant's PIP and credible set to `out.susie.tsv` and the LD mismatch estimate to `out.susie.lambda.txt`, the files gwas2atlas's `susie_rss.R` writes. `--device cpu` forces the CPU.

### R

```r
remotes::install_github("lorcan7274/susie-torch", subdir = "r")

fit <- susietorch::susie_torch(z, R, n = 200000)
fit$pip
fit$sets$cs
susieR::susie_plot(fit, y = "PIP")
```

On first use it installs the Python package and PyTorch. The result works with susieR's `summary` and `susie_plot`; [r/README.md](r/README.md) has the details.

## Benchmark

Timed on FASRC's Cannon cluster, with 8 cores of an Intel Xeon Platinum 8268 and one NVIDIA H200, on UK Biobank LD blocks with n = 200,000 and L = 10. Each point in the first figure is the median over 8 regions per block. susie_fast is a Rust version of `susie_rss` without the LD check.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/figures/many_regions-dark.svg">
  <img src="bench/figures/many_regions.svg" alt="Regions per hour against the number of regions sharing one LD block" width="720">
</picture></p>

On one 12,000-variant block, the H200 fits 90,920 regions an hour in batches of 1,024; susieR fits 49 an hour, 8 at a time. Tables and how to rerun them are in [bench/README.md](bench/README.md).

## Accuracy

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/figures/accuracy-dark.svg">
  <img src="bench/figures/accuracy.svg" alt="Largest PIP difference from susieR in each fit" width="720">
</picture></p>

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
