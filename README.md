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

`ld_check_mode="approx"` speeds up the LD check for columns that mask few variants, at the cost of a small error in `s`. It decomposes the full `R` once and computes each masked column's `s` from that decomposition. `susie_rss.R` sets the negative eigenvalues of the column's own submatrix to zero; the approximation sets those of the full `R` to zero and then takes the submatrix. The two agree when `R` is positive definite. UK Biobank LD is not, and there `s` moved by up to 1.8e-4. The fit never uses `s`, so PIPs and credible sets do not change. gwas2atlas compares `s` with `max_ld_mismatch`, 0.2 by default, so the error matters only within about 2e-4 of that limit. On 4 CPU threads it was faster than the exact check up to 10% masked and slower at 30%; the Benchmarks section has the times.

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
| The same 70 masked columns with `ld_check_mode="approx"` | 70 | 1.8e-8 | 70 of 70 | 70 of 70 | 7.9e-5 | none stopped |

The simulated regions (`validation/simulate.py`) hold 8 to 2,000 variants, 0 to 8 causal variants and L from 1 to 20, with and without prior weights, residual-variance estimation and the LD check. Some have groups of perfectly correlated variants or flipped alleles. Seven more cover the error paths: two LD matrices no genotypes could give, all-zero prior weights, n = 1, two sets of missing Z-scores and a missing LD value; susieR stops on five of them. Each batch mixes masks hiding 0 to 30% of variants with per-column sample sizes, L, priors and settings. The UK Biobank blocks come from the Broad's UKBB LD windows through gwas2atlas's `align_to_ukb`; their Z-scores were drawn from the LD.

`s` differences include the rounding of susieR's 7-digit output. PIP differences of 1e-8 come from the Brent search for each effect's prior variance, which susieR runs through `optim` and susie-torch copies: it stops within sqrt(machine epsilon) of the optimum, so rounding differences between BLAS libraries move where it stops. For the same reason, fitting a column in a batch rather than alone changes its PIPs by up to 1.4e-8. `fit(z, R, n)` is `fit_batch` with one column.

With `ld_check_mode="approx"`, `s` matched susieR to rounding on the simulated LD. It missed the 1e-6 criterion on all five UK Biobank columns that both mask variants and run the LD check, by 5.8e-5 to 7.9e-5; everything else matched.

In float32 the largest differences were 1.5e-6 for PIPs and 8.9e-7 for `s` over the 143 simulated regions, and 1.2e-7 and 8.9e-7 over the 70 masked columns. Every credible set, converged flag and error matched. One simulated region exceeded the 1e-6 PIP criterion.

The same comparisons ran on a GPU, an NVIDIA GeForce RTX 4070 Laptop with 8 GB of memory, against the same susieR outputs. In float64, every fit met every criterion except with `ld_check_mode="approx"`, which missed on `s` alone in four UK Biobank columns, by 5.8e-5 to 7.5e-5, as it does on the CPU:

| Comparison on the GPU | Fits | Largest PIP difference | Identical sets and labels | Same converged flag | Largest `s` difference | Same error |
|---|---:|---:|---:|---:|---:|---:|
| Simulated regions, susieR 0.12.35 with reference BLAS | 143 | 1.3e-8 | 138 of 138 | 138 of 138 | 5.7e-8 | 5 of 5 |
| Simulated regions, susieR 0.12.35 with OpenBLAS | 143 | 1.5e-8 | 138 of 138 | 138 of 138 | 5.5e-8 | 5 of 5 |
| Simulated regions, susieR 0.14.2 with `susier="0.14.2"` | 143 | 1.4e-8 | 138 of 138 | 138 of 138 | 5.5e-8 | 5 of 5 |
| Masked columns on simulated LD | 50 | 2.7e-8 | 50 of 50 | 50 of 50 | 1e-16 | none stopped |
| Masked columns on UK Biobank LD of 2,000 to 12,000 variants | 16 | 1.4e-9 | 16 of 16 | 16 of 16 | 5e-12 | none stopped |
| Masked columns on UK Biobank LD of 16,000 variants, LD check off | 4 | 9.5e-10 | 4 of 4 | 4 of 4 | not run | none stopped |
| The 66 masked columns up to 12,000 variants with `ld_check_mode="approx"` | 66 | 2.7e-8 | 66 of 66 | 66 of 66 | 7.5e-5 | none stopped |

The float64 LD check of 16,000 variants needs more than 8 GB, so on the GPU it has not been compared with susieR. At 12,000 variants the exact check of the masked batch fitted only with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Float32 on the GPU gave the same credible sets, converged flags and errors as susieR in all 143 simulated regions and all 70 masked columns, including those at 16,000 variants. Its `s` was less accurate than on the CPU: up to 8.0e-6 from susieR's. Five simulated regions and eight UK Biobank columns missed a 1e-6 criterion, all but one of them on `s`; the other missed on PIPs, by 1.7e-6 at most.

Three simulated regions (`sim068`, `sim078` and `sim123`) have one LD value that lies almost exactly between two float32 numbers. The GPU machine's CPU rounded it the other way, so `validation.sim` skipped them because their checksums differed from the reference's. Rounding that value as the reference did reproduced the checksums, and the table includes the three regions run on that LD. `validation/reference/sim-ld-ties.npz` now holds the float32 value of every simulated LD entry within 1e-13 of a rounding tie, 73,192 entries in all, and both comparison scripts apply it. The rebuilt LD then matches the reference's as long as the machine's float64 LD stays within 1e-13 of it; different summation orders moved it by at most 1.6e-15.

`validation/results/` holds one row per fit for every comparison above. `bench/h200.sbatch` repeats them all on a larger GPU; it has not run yet. To rerun them on the CPU:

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

In a batch, the exact LD check needs one eigendecomposition per distinct mask. `ld_check_mode="approx"` needs one for the whole batch, which unmasked columns need anyway, and then only the search for `s` in each masked column. `bench/ld_schur.py` timed both on one column per block, on 4 CPU threads, with 1% to 30% of variants masked. Each row gives the longest time and largest error of three runs, with 0%, 0.5% and 2% of Z-score signs flipped to create mismatch.

| Variants | Masked | Exact, per column (s) | Approximate, per column (s) | Shared eigendecomposition, once (s) | Largest `s` difference |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 1% | 0.5 | 0.01 | 0.3 | 1.2e-06 |
| 2,000 | 5% | 0.4 | 0.03 | 0.3 | 5.5e-06 |
| 2,000 | 10% | 0.3 | 0.10 | 0.3 | 3.5e-05 |
| 2,000 | 30% | 0.2 | 0.39 | 0.3 | 1.8e-04 |
| 4,000 | 1% | 2.7 | 0.03 | 2.9 | 2.3e-06 |
| 4,000 | 5% | 2.6 | 0.14 | 2.9 | 5.0e-05 |
| 4,000 | 10% | 2.1 | 0.32 | 2.9 | 2.0e-05 |
| 4,000 | 30% | 1.1 | 2.55 | 2.9 | 6.6e-05 |
| 8,000 | 1% | 24.0 | 0.06 | 23.4 | 2.8e-06 |
| 8,000 | 5% | 19.4 | 0.70 | 23.4 | 1.3e-05 |
| 8,000 | 10% | 16.2 | 2.37 | 23.4 | 2.3e-05 |
| 8,000 | 30% | 7.4 | 15.23 | 23.4 | 8.0e-05 |
| 12,000 | 1% | 72.4 | 0.13 | 69.1 | 3.4e-06 |
| 12,000 | 5% | 62.6 | 2.02 | 69.1 | 4.6e-05 |
| 12,000 | 10% | 58.0 | 8.69 | 69.1 | 2.5e-05 |
| 12,000 | 30% | 32.7 | 54.93 | 69.1 | 7.0e-05 |
| 16,000 | 1% | 152.9 | 0.22 | 175.4 | 2.2e-06 |
| 16,000 | 5% | 140.2 | 4.30 | 175.4 | 1.8e-05 |
| 16,000 | 10% | 116.2 | 12.75 | 175.4 | 2.6e-05 |
| 16,000 | 30% | 56.9 | 98.72 | 175.4 | 7.0e-05 |

The approximate search's cost grows with the square of a column's masked variants. Up to 10% masked, it was faster than the exact check; at 30%, slower. Its error did not shrink as blocks grew. With no signs flipped, every Z-score came from the positive eigenvalues of the full matrix, which the approximation uses: it put `s` within 1.2e-8 of 0, while the exact check gave up to 7.4e-5.

### GPU

On the RTX 4070 Laptop GPU, batches share one LD check, so fitting 256 regions together is far faster per region than fitting them one at a time. Each batch ran in float64 with n = 200,000 and L = 10, without masks; its first region is the one in the CPU table. Each configuration ran once.

| Variants | LD check, once per batch (s) | Fit, 1 region (s) | Fit, 8 (s) | Fit, 64 (s) | Fit, 256 (s) | Regions per second, batch of 256 | Peak GPU memory (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | 0.2 | 0.1 | 0.5 | 1.3 | 3.2 | 74.2 | 0.55 |
| 4,000 | 1.6 | 0.3 | 0.8 | 3.0 | 8.6 | 25.1 | 1.10 |
| 8,000 | 9.4 | 0.6 | 1.7 | 7.4 | 27.0 | 7.0 | 2.90 |
| 12,000 | 29.2 | 0.3 | 2.5 | 16.7 | 69.2 | 2.6 | 6.50 |

When each region has its own mask, the exact LD check repeats the eigendecomposition for every mask. With 8 masks, each hiding 5% of variants, the approximate check was 3 to 5 times as fast:

| Variants | Exact LD check, 8 masks (s) | Approximate LD check, 8 masks (s) | Peak GPU memory, exact (GiB) | Peak GPU memory, approximate (GiB) |
|---:|---:|---:|---:|---:|
| 2,000 | 1.4 | 0.4 | 0.20 | 0.18 |
| 4,000 | 10.6 | 2.2 | 0.78 | 0.72 |
| 8,000 | 64.4 | 13.3 | 3.10 | 2.87 |
| 12,000 | 208.5 | 39.6 | 6.96 | 6.45 |

The exact check at 12,000 variants ran out of memory at first and was timed with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. At 16,000 variants the float64 LD check does not fit in 8 GB; the fit alone peaked at 2.1 GiB.

### Running the benchmarks

The benchmark follows the rules of [Hoefler and Belli (SC '15)](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf) for reporting performance. Every repeat runs in a fresh process; susie-torch and R alternate on the same node; each result file starts with the CPU, GPU, driver, BLAS and versions it ran on; and the figures show every run beside its median. Sizes up to 8,000 variants run 6 times, so their minimum and maximum bound the median with 95% confidence; 12,000 and 16,000 run 3 times. R gets all the job's cores, in two ways: one region with every core, and one single-thread process per core across many regions.

Everything runs on a Slurm cluster from one command, in four jobs, so that the GPU is held only while it computes. A prepare job on a CPU node downloads the five UK Biobank blocks (5.7 GB) and draws each block's Z-scores once, so every machine fits the same regions. Once it succeeds, the CPU job and the H200 job start side by side; when both have ended, a collect job draws the figures and packs the run into one archive.

The CPU job runs susie_rss.R, susie-torch's command line and, where `SUSIE_FAST` names a [susie_fast](https://github.com/fast-genetics/susie_fast) binary, susie_fast, on the same node with all of the job's cores. susie_fast is a Rust rewrite of `susie_rss()` built to give susieR's numbers. It has no LD check, so it is compared on the fit alone, with the options that make its fit the one `susie_rss.R` runs. On one region it used one core whatever `--threads` said, since it spreads its work across regions, so the job also runs R and susie_fast one region per core. `bench.py agree` checks that each engine's PIPs match R's on the benchmark regions. Each run records its wall time, its CPU time and its own peak memory.

The H200 job runs the tests; the timings, for batches of 1 to 1,024 regions with eigendecomposition and matrix product timed alone too; the 16,000-variant comparison with susieR that an 8 GB GPU cannot hold; and the simulated regions. Its GPU times include reading the block from disk and copying it to the device. It starts no new repeat of the timings after 25 minutes and has a one-hour limit.

Once, on a login node, after loading Python and R (on FASRC, `module load python R`):

```bash
bench/setup_cluster.sh
```

It prints the four variables the run needs. To see whether an H200 is free, and when Slurm would start the GPU job:

```bash
bench/check_h200.sh
```

Then start the run:

```bash
CPU_PARTITION=<a CPU partition> RUN=$SCRATCH/susie-bench/run1 CACHE=$SCRATCH/susie-bench/ukbb bench/run_cluster.sh
```

When `squeue -u $USER` shows nothing left, the figures, tables and raw results are in `$RUN.tar.gz`. To redraw the figures elsewhere, `pip install "susie-torch[bench]"` adds seaborn:

```bash
python bench/plots.py run1/cpu/bench-*.jsonl run1/h200/bench-*.jsonl --h200-validation run1/h200
python bench/bench.py table run1/cpu/bench-*.jsonl run1/h200/bench-*.jsonl
```

`bench/plots.py` draws five figures:

- **`headline.svg`:** seconds for one region and regions per hour, as bars against the fastest R.
- **`speed.svg`:** seconds against block size, for the whole run and the fit alone, and regions per hour against how many regions share a block, with and without the LD check.
- **`breakdown.svg`:** one region's time by step, and peak memory.
- **`kernels.svg`:** eigendecomposition alone, and the matrix-product rate against the device's float64 peak.
- **`accuracy.svg`:** every fit's largest PIP difference from susieR.

## Licence

MIT
