# susie-torch

susie-torch fine-maps GWAS regions from summary statistics with SuSiE and gives the answer susieR 0.12.35 gives in gwas2atlas's `susie_rss.R`.
It runs in PyTorch, on a CUDA GPU when there is one and on the CPU otherwise, and fits many sets of Z-scores against one LD matrix in a single call.
In 213 fits checked against susieR, PIPs differed by at most 2e-8, and credible sets, convergence flags, error messages and the LD mismatch estimate all matched.

## Install

```bash
pip install "susie-torch @ git+https://github.com/lorcan7274/susie-torch"
```

susie-torch needs Python 3.10 or later, numpy and torch 2.1 or later. For a GPU, install a CUDA build of torch first. The validation scripts also need pandas and scipy, which `pip install "susie-torch[validate] @ git+https://github.com/lorcan7274/susie-torch"` adds.

## Use

### One region

```python
from susie_torch import fit

result = fit(z, R, n=200_000)
result.pip        # posterior inclusion probability of each variant
result.cs         # credible set of each variant, numbered from 1; NaN outside every set
result.converged  # whether IBSS converged within 100 iterations
result.s          # LD mismatch estimate from estimate_s_rss's null-mle method
```

`z` holds the Z-scores and `R` the LD correlation matrix, as numpy or torch arrays; susie-torch never modifies `R`. `fit` raises `FitError` where susieR stops with an error and warns where susieR warns that IBSS did not converge.

### Many regions on one LD matrix

```python
from susie_torch import fit_batch

out = fit_batch(Z, R, n=sample_sizes, mask=present)
out.pip[:, g], out.cs[:, g], out.converged[g], out.s[g], out.error[g]
```

`Z` is p × G, one column of Z-scores per region. `n`, `L`, `coverage`, `estimate_residual_variance` and `check_ld` take one value or one per column. `prior_weights` takes one vector, a p × G matrix, or a list of G vectors and `None`s.

`mask` is p × G (or length p) and is `False` where a region lacks a variant. susie-torch then fits that column as if the variant were absent from `R`: the result equals susieR's on the column's own submatrix, without building that submatrix for the fit. The PIP of an absent variant is NaN.

`fit_batch` raises nothing for a column on which susieR would stop: `out.error[g]` holds susieR's message and the column's results are NaN.

Every effect update multiplies `R` once by the current effects of all G columns. The LD check needs an eigendecomposition per distinct mask, of that mask's submatrix; columns that share a mask share one.

### Command line

```bash
susie-torch Z_FILE LD_F32 N MAX_CAUSAL COVERAGE OUT_PREFIX PRIOR_FILE ESTIMATE_RESIDUAL_VARIANCE CHECK_LD
```

The command takes the 9 arguments of gwas2atlas's `susie_rss.R` and writes the same `OUT_PREFIX.susie.tsv` and `OUT_PREFIX.susie.lambda.txt`. `PRIOR_FILE` may be `none`. It also takes `--device` (`cpu`, `cuda` or `cuda:N`), `--dtype` (`float64`, the default, or `float32`), `--threads`, `--susier` (`0.12.35`, the default, or `0.14.2`) and `--stats FILE`, which writes each step's time and peak memory as JSON. It exits with status 1 and prints susieR's message where susieR stops with an error.

### Settings

The defaults reproduce `susie_rss.R`, which calls `susie_suff_stat(XtX = (n-1)R, Xty = sqrt(n-1)z, yty = n-1, standardize = FALSE, check_prior = TRUE)` after adjusting each Z-score as `z * sqrt((n-1)/(z^2+n-2))`. Three of its settings differ from what `susieR::susie_rss` does by default:

| Setting | susie-torch and `susie_rss.R` | `susieR::susie_rss` |
|---|---|---|
| `scaled_prior_variance` | 1e-4 | 0.2 |
| Purity of a credible set | minimum over all pairs of its variants | minimum over a random 100 when the set is larger |
| A missing Z-score | NaN in the LD check, 0 in the fit | 0 in both |

To leave a variant out of a region, mask it. A missing Z-score makes `s` meaningless, as it does in `susie_rss.R`.

## susieR 0.12.35 and 0.14.2

susieR 0.14.2 is the current CRAN release. No default differs between it and 0.12.35 in `susie_rss`, `susie_suff_stat`, `susie_get_cs`, `susie_get_pip`, `estimate_s_rss` or `susie`.

One change alters results: 0.12.35 multiplies each variant's Bayes factor by its prior weight, while 0.14.2 adds `log(weight + sqrt(.Machine$double.eps))` to its log Bayes factor. With equal weights the two agree to rounding. With unequal weights they do not, and a variant with zero weight can enter a credible set in 0.14.2. `susier="0.14.2"` (or `--susier 0.14.2`) reproduces 0.14.2.

On the 138 simulated regions below that both releases fit, 0.14.2's PIPs differed from 0.12.35's as follows:

| Prior weights | Regions | Largest PIP difference | Regions whose credible sets changed |
|---|---:|---:|---:|
| Equal | 71 | 1.7e-8 | 0 |
| Gamma-distributed, all above zero | 36 | 7.6e-6 | 0 |
| A third of them zero | 31 | 1.0 | 12, 10 of them with a zero-weight variant in a set |

## Validation

Every comparison ran gwas2atlas's `susie_rss.R` (copied unchanged to `validation/susie_rss.R`) on the same input files. The criteria were a PIP difference of at most 1e-6 for every variant; identical credible-set labels; the same converged flag; `s` within 1e-6 of susieR's printed value; and, where susieR stopped, the same error message.

| Comparison, float64 on the CPU | Fits | Largest PIP difference | Identical sets and labels | Same converged flag | Largest `s` difference | Same error |
|---|---:|---:|---:|---:|---:|---:|
| Simulated regions, susieR 0.12.35 with reference BLAS | 143 | 1.5e-8 | 138 of 138 | 138 of 138 | 5.1e-8 | 5 of 5 |
| Simulated regions, susieR 0.12.35 with OpenBLAS | 143 | 1.2e-8 | 138 of 138 | 138 of 138 | 5.4e-8 | 5 of 5 |
| Simulated regions, susieR 0.14.2 with `susier="0.14.2"` | 143 | 1.2e-8 | 138 of 138 | 138 of 138 | 5.4e-8 | 5 of 5 |
| Masked columns fitted together on simulated LD, against susieR 0.12.35 on each column's submatrix | 50 | 1.8e-8 | 50 of 50 | 50 of 50 | 1e-16 | none stopped |
| Masked columns fitted together on UK Biobank LD of 2,000 to 16,000 variants, same comparison | 20 | 1.6e-9 | 20 of 20 | 20 of 20 | 5e-12 | none stopped |

The simulated regions (`validation/simulate.py`) hold 8 to 2,000 variants, 0 to 8 causal variants and L from 1 to 20, with and without prior weights, residual-variance estimation and the LD check. Some have groups of perfectly correlated variants or flipped alleles. Seven more cover the error paths: two LD matrices no genotypes could give, all-zero prior weights, n = 1, two sets of missing Z-scores and a missing LD value; susieR stops on five of them. Each batch mixes masks hiding 0 to 30% of variants with per-column sample sizes, L, priors and settings. The UK Biobank blocks come from the Broad's UKBB LD windows through gwas2atlas's `align_to_ukb`; their Z-scores were drawn from the LD.

`s` differences include the rounding of susieR's 7-digit output. PIP differences of 1e-8 come from the Brent search for each effect's prior variance, which susieR runs through `optim` and susie-torch copies: it stops within sqrt(machine epsilon) of the optimum, so rounding differences between BLAS libraries move where it stops. For the same reason, fitting a column in a batch rather than alone changes its PIPs by up to 1.4e-8. `fit(z, R, n)` is `fit_batch` with one column.

In float32 the largest differences were 1.5e-6 for PIPs and 8.9e-7 for `s` over the 143 simulated regions, and 1.2e-7 and 8.9e-7 over the 70 masked columns. Every credible set, converged flag and error matched. One simulated region exceeded the 1e-6 PIP criterion.

`validation/results/` holds one row per fit for every comparison above. No GPU was available where they ran; `bench/h200.sbatch` repeats all of them on a GPU. To rerun them on the CPU:

```bash
python -m validation.sim compare --work /tmp/sim --ref validation/reference/sim-refblas
python -m validation.batch compare --work /tmp/batch --gwas2atlas ../gwas2atlas
```

## Benchmarks

Each run fitted one region on a UK Biobank block, with n = 200,000, L = 10 and the LD check on. Every run started a fresh process on the same machine, a 4-core Intel Xeon at 2.30 GHz with 15 GB of memory and nothing else running. The region's Z-scores are those of the first validation column, which has 2 causal variants. Load reads the Z-scores and the float32 LD file; the LD check is the eigendecomposition and the search for `s`; the fit covers IBSS, credible sets and PIPs. Peak memory is the process's largest resident set in any step. The raw runs are in `bench/results/`.

| Engine | Variants | Load (s) | LD check (s) | Fit (s) | Total (s) | Peak memory (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| susie-torch, 4 CPU threads | 2,000 | 0.03 | 0.40 | 0.27 | 0.70 | 0.36 |
| R, OpenBLAS, 4 threads | 2,000 | 0.08 | 1.31 | 1.01 | 2.40 | 0.37 |
| R, reference BLAS, 1 thread | 2,000 | 0.11 | 6.04 | 1.24 | 7.38 | 0.36 |
| susie-torch, 4 CPU threads | 4,000 | 0.07 | 3.58 | 0.51 | 4.16 | 0.73 |
| R, OpenBLAS, 4 threads | 4,000 | 0.55 | 5.29 | 2.81 | 8.64 | 0.77 |
| R, reference BLAS, 1 thread | 4,000 | 0.57 | 69.30 | 3.31 | 73.19 | 0.75 |
| susie-torch, 4 CPU threads | 8,000 | 0.23 | 27.39 | 8.91 | 36.53 | 2.21 |
| R, OpenBLAS, 4 threads | 8,000 | 1.45 | 33.77 | 40.69 | 75.91 | 2.76 |
| R, reference BLAS, 1 thread | 8,000 | 1.54 | 604.40 | 43.84 | 649.79 | 2.76 |
| susie-torch, 4 CPU threads | 12,000 | 0.57 | 77.70 | 0.95 | 79.22 | 4.62 |
| R, OpenBLAS, 4 threads | 12,000 | 2.99 | 124.22 | 16.48 | 143.68 | 3.88 |
| R, reference BLAS, 1 thread | 12,000 | 3.27 | 2113.04 | 19.55 | 2135.85 | 3.83 |
| susie-torch, 4 CPU threads | 16,000 | 0.83 | 162.79 | 32.60 | 196.23 | 8.00 |
| R, OpenBLAS, 4 threads | 16,000 | 5.22 | 273.49 | 149.77 | 428.48 | 9.23 |
| R, reference BLAS, 1 thread | 16,000 | 5.30 | 4936.21 | 154.95 | 5096.46 | 9.36 |

The fit takes as many IBSS iterations as the region needs, so its time does not grow evenly with size; every program fitted the same regions. susie-torch reaches its peak during the LD check, when it holds R in float64, its eigenvectors and LAPACK's workspace; at 16,000 variants its fit used 2.5 GiB.

In a batch, the LD check needs one eigendecomposition per distinct mask. On 4 CPU threads, with 5% of variants masked, that took 24.6 s per column at 8,000 variants and 141.6 s at 16,000. `bench/ld_schur.py` measures an approximation that shares one eigendecomposition across masks; susie-torch does not use it.

No GPU was available here, so the table has no GPU rows. `bench/submit_h200.sh` finds the H200 partition and GPU type with `sinfo` and submits `bench/h200.sbatch`. That job runs the tests and every validation on the GPU, then fits batches of 1, 8, 64 and 256 regions at each block size (with a mask per column for batches of up to 8) and records seconds, peak GPU memory and fits per second. `python bench/bench.py table` prints the results as a table.

```bash
GWAS2ATLAS=$HOME/gwas2atlas PYTHON=$HOME/envs/susie/bin/python bench/submit_h200.sh
```

## Licence

MIT
