# susie-torch

SuSiE fine-mapping of GWAS summary statistics in PyTorch (CPU & GPU), 80× faster than susieR on an NVIDIA H200 with the same PIPs and credible sets.


<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lorcan7274/susie-torch/main/bench/figures/one_region-dark.svg">
  <img src="https://raw.githubusercontent.com/lorcan7274/susie-torch/main/bench/figures/one_region.svg" alt="Seconds per region against LD block size for each engine" width="720">
</picture></p>

## Install

```bash
pip install susie-torch
```

It needs Python 3.10 or later and PyTorch 2.3 or later. GPU support means an NVIDIA GPU, through CUDA. On Linux, pip installs a PyTorch that includes CUDA; on Windows, or for a smaller CPU-only install, [install PyTorch first](https://pytorch.org/get-started/locally/). A float64 fit of 16,000 variants used 11.5 GiB of GPU memory; `device="cpu"` keeps a fit off the GPU. The tests run on Linux and Windows; macOS is untested.

## Usage

### Python

```python
from susie_torch import fit

result = fit(z, R, n=200_000)  # Z-scores, LD correlation matrix, GWAS sample size
result.pip                     # posterior inclusion probability of each variant
result.cs                      # credible set of each variant: 1, 2, ..., or NaN
result.s                       # LD mismatch estimate
```

It runs on an NVIDIA GPU when there is one; `device="cpu"` forces the CPU. To fit many GWAS that share an LD matrix, pass one column of Z-scores per GWAS to `fit_batch`:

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

`z.txt` holds one Z-score per line and `ld.f32` the LD matrix as raw float32, as `R.astype("float32").tofile("ld.f32")` writes it. The command writes each variant's PIP and credible set to `out.susie.tsv` and the LD mismatch estimate to `out.susie.lambda.txt`. `--device cpu` forces the CPU.

### R

```r
remotes::install_github("lorcan7274/susie-torch", subdir = "r")

fit <- susietorch::susie_torch(z, R, n = 200000)
fit$pip
fit$sets$cs
susieR::susie_plot(fit, y = "PIP")
```

On first use it installs the Python package and PyTorch. The result works with susieR's `summary` and `susie_plot`; [r/README.md](https://github.com/lorcan7274/susie-torch/blob/main/r/README.md) has the details.

## Benchmark

Timed on FASRC's Cannon cluster, on UK Biobank LD blocks with Z-scores simulated from each block, n = 200,000 and L = 10. susieR is version 0.12.35 with OpenBLAS on 8 cores of an Intel Xeon Platinum 8268; susie-torch ran on the same 8 cores and on one NVIDIA H200. Every engine did the same work: the LD check, then the fit with a starting prior variance of 1e-4 and purity over all pairs. Each point in the first figure is the median over 8 regions per block, and the H200's times start with the LD matrix in memory. The grey line is susieR with R's reference BLAS on one core.

The H200 is 11 times faster than susieR at 2,000 variants and 82 times at 16,000 (3.6 s against 291 s). On the same 8 CPU cores, susie-torch is 2 to 3 times faster than susieR. Most of the time saved is in the LD check. [susie_fast](https://github.com/fast-genetics/susie_fast), a Rust reimplementation of `susie_rss` run on one core, has no LD check, as `susie_rss` has none; on the fit alone it beats the H200 up to 4,000 variants.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lorcan7274/susie-torch/main/bench/figures/many_regions-dark.svg">
  <img src="https://raw.githubusercontent.com/lorcan7274/susie-torch/main/bench/figures/many_regions.svg" alt="Regions per hour against the number of regions sharing one LD block" width="720">
</picture></p>

For many GWAS on one 12,000-variant LD matrix, fit only, the H200 fits 95,327 an hour in batches of 1,024, using 12.9 GiB of GPU memory; on 8 CPU cores susieR fits 422 an hour and susie_fast 1,054. With the LD check, which a batch runs once, the H200 fits 90,920. Tables and how to rerun them are in [bench/README.md](https://github.com/lorcan7274/susie-torch/blob/main/bench/README.md).

## Accuracy

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lorcan7274/susie-torch/main/bench/figures/accuracy-dark.svg">
  <img src="https://raw.githubusercontent.com/lorcan7274/susie-torch/main/bench/figures/accuracy.svg" alt="Largest PIP difference from susieR in each fit" width="720">
</picture></p>

susie-torch was checked against susieR 0.12.35 on 143 simulated regions, on 70 GWAS fitted in batches (44 of them with masked variants) and on 20 loci of the Alzheimer's disease GWAS of [Bellenguez et al. (2022)](https://doi.org/10.1038/s41588-022-01024-z) with UK Biobank LD, on the CPU and two GPUs. In float64, the default, every fit matched susieR: PIPs within 3e-8, with the same credible sets and convergence.

Those runs used a starting prior variance of 1e-4. At the defaults, the 143 simulated regions were checked against `susie_rss` and `estimate_s_rss` on the CPU, and matched too. float32 gives the same credible sets, but its PIPs differed by up to 3e-3 on the real loci. Details are in [validation/README.md](https://github.com/lorcan7274/susie-torch/blob/main/validation/README.md).

## Defaults

The defaults are those of `susieR::susie_rss`, with these differences:

- A credible set's purity is checked over every pair of its variants. `susie_rss` checks a random 100 variants of a larger set, so its answer can change between runs.
- Every fit also estimates the LD mismatch `s`, as susieR's `estimate_s_rss` does. From 8,000 variants up this takes most of the run time; `check_ld=False` skips it.
- `n` is required, and `R` must be a correlation matrix. Where its diagonal is not 1, `susie_rss` standardizes it; susie-torch warns and does not.
- `susie_rss`'s other options, such as `null_weight` and `refine`, are not offered.

`susier="0.14.2"` reproduces the current CRAN release of susieR rather than 0.12.35; the two differ only when prior weights are unequal. susieR 2.0, which is on GitHub, has not been compared.

## Licence

MIT
