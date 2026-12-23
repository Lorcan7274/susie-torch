# Validation against susieR

## susieR 0.12.35 and 0.14.2

susieR 0.14.2 is the current CRAN release. No default differs between it and 0.12.35 in `susie_rss`, `susie_suff_stat`, `susie_get_cs`, `susie_get_pip`, `estimate_s_rss` or `susie`.

One change alters results: 0.12.35 multiplies each variant's Bayes factor by its prior weight, while 0.14.2 adds `log(weight + sqrt(.Machine$double.eps))` to its log Bayes factor. With equal weights the two agree to rounding. With unequal weights they do not, and a variant with zero weight can enter a credible set in 0.14.2. `susier="0.14.2"` (or `--susier 0.14.2`) reproduces 0.14.2.

On the 138 simulated regions below that both releases fit, 0.14.2's PIPs differed from 0.12.35's as follows:

| Prior weights | Regions | Largest PIP difference | Regions whose credible sets changed |
|---|---:|---:|---:|
| Equal | 71 | 1.7e-8 | 0 |
| Gamma-distributed, all above zero | 36 | 7.6e-6 | 0 |
| A third of them zero | 31 | 1.0 | 12 (11 in their members), 10 of them with a zero-weight variant in a set |

## Validation

### At susieR's defaults

`validation/susie_rss_defaults.R` calls susieR's own `susie_rss(z, R, n)` and `estimate_s_rss(z, R, n)` at their defaults, apart from purity over every pair of a set's variants (`n_purity`), since susieR's random 100 make a larger set's fate depend on the seed. On the 143 simulated regions described below, susie-torch at its defaults met every criterion in float64 on the CPU: PIPs within 1.2e-8, the same credible sets with the same numbers in all 138 regions that fit, the same convergence flags, `s` within 4.9e-8, and the same error in the 5 where susieR stops. In float32, 142 met every criterion; one missed on PIPs, by 1.5e-6.

```bash
python -m validation.sim compare --work /tmp/sim --ref validation/reference/sim-defaults --scaled-prior-variance 0.2 --xcorr cov2cor
```

### With PolyFun's settings

Every other comparison ran `validation/susie_rss.R`, the R script of gwas2atlas, the fine-mapping pipeline susie-torch was first written for. It calls `susie_suff_stat` with PolyFun's starting prior variance of 1e-4 and then `susie_get_cs` on the LD matrix. Both programs read the same input files. susie-torch reproduces it with `scaled_prior_variance=1e-4` and `xcorr="unscaled"`. The criteria were a PIP difference of at most 1e-6 for every variant; identical credible-set labels; the same converged flag; `s` within 1e-6 of susieR's printed value; and, where susieR stopped, the same error message.

| Comparison, float64 on the CPU | Fits | Largest PIP difference | Identical sets and labels | Same converged flag | Largest `s` difference | Same error |
|---|---:|---:|---:|---:|---:|---:|
| Simulated regions, susieR 0.12.35 with reference BLAS | 143 | 1.5e-8 | 138 of 138 | 138 of 138 | 5.1e-8 | 5 of 5 |
| Simulated regions, susieR 0.12.35 with OpenBLAS | 143 | 1.2e-8 | 138 of 138 | 138 of 138 | 5.4e-8 | 5 of 5 |
| Simulated regions, susieR 0.14.2 with `susier="0.14.2"` | 143 | 1.2e-8 | 138 of 138 | 138 of 138 | 5.4e-8 | 5 of 5 |
| Masked columns fitted together on simulated LD, against susieR 0.12.35 on each column's submatrix | 50 | 1.8e-8 | 50 of 50 | 50 of 50 | 1e-16 | none stopped |
| Masked columns fitted together on UK Biobank LD of 2,000 to 16,000 variants, same comparison | 20 | 1.5e-9 | 20 of 20 | 20 of 20 | 5e-12 | none stopped |
| The same 70 masked columns with `ld_check_mode="approx"` | 70 | 1.8e-8 | 70 of 70 | 70 of 70 | 7.9e-5 | none stopped |

The script and susieR's own functions differ on two of the 143 simulated regions, and susie-torch follows susieR. With n = 1, `estimate_s_rss` stops with an error where the script computes an `s`; with missing Z-scores, `estimate_s_rss` counts them as 0 where the script's `s` comes out as 1. So in the CPU result files those two regions miss on `s` alone, and the table's `s` column leaves them out. The GPU results below were recorded before susie-torch changed to follow susieR there.

The simulated regions (`validation/simulate.py`) hold 8 to 2,000 variants, 0 to 8 causal variants and L from 1 to 20, with and without prior weights, residual-variance estimation and the LD check. Some have groups of perfectly correlated variants or flipped alleles. Seven more cover the error paths: two LD matrices no genotypes could give, all-zero prior weights, n = 1, two sets of missing Z-scores and a missing LD value; susieR stops on five of them. Each batch mixes masks hiding 0 to 30% of variants with per-column sample sizes, L, priors and settings. The UK Biobank blocks come from the Broad's UKBB LD windows through gwas2atlas's `align_to_ukb`; their Z-scores were drawn from the LD.

`s` differences include the rounding of susieR's 7-digit output. PIP differences of 1e-8 come from the Brent search for each effect's prior variance, which susieR runs through `optim` and susie-torch copies: it stops within sqrt(machine epsilon) of the optimum, so rounding differences between BLAS libraries move where it stops. For the same reason, fitting a column in a batch rather than alone changes its PIPs by up to 1.4e-8. `fit(z, R, n)` is `fit_batch` with one column.

With `ld_check_mode="approx"`, `s` matched susieR to rounding on the simulated LD. It missed the 1e-6 criterion on all five UK Biobank columns that both mask variants and run the LD check, by 5.8e-5 to 7.9e-5; everything else matched.

In float32 the largest differences were 1.5e-6 for PIPs and 8.4e-7 for `s` over the 143 simulated regions, and 1.2e-7 and 8.9e-7 over the 70 masked columns. Every credible set, converged flag and error matched. One simulated region exceeded the 1e-6 PIP criterion.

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

The float64 LD check of 16,000 variants needs more than 8 GB, so it ran on an NVIDIA H200, which then ran every comparison above. In float64 every fit met every criterion: the 143 simulated regions against each susieR (PIPs within 1.6e-8, `s` within 5.5e-8) and all 70 masked columns (PIPs within 2.7e-8, `s` within 5e-12). In float32, 136 of the 143 simulated regions and 61 of the 70 columns met every criterion; the rest missed on `s`, by up to 7.6e-6, except one simulated region that missed on PIPs by 1.8e-6. The 42 tests of that version passed there, the GPU test included. On the laptop, the exact check of the 12,000-variant masked batch fitted only with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Float32 on the GPU gave the same credible sets, converged flags and errors as susieR in all 143 simulated regions and all 70 masked columns, including those at 16,000 variants. Its `s` was less accurate than on the CPU: up to 8.0e-6 from susieR's. Five simulated regions and eight UK Biobank columns missed a 1e-6 criterion, all but one of them on `s`; the other missed on PIPs, by 1.7e-6 at most.

Three simulated regions (`sim068`, `sim078` and `sim123`) have one LD value that lies almost exactly between two float32 numbers. The GPU machine's CPU rounded it the other way, so `validation.sim` skipped them because their checksums differed from the reference's. Rounding that value as the reference did reproduced the checksums, and the table includes the three regions run on that LD. `validation/reference/sim-ld-ties.npz` now holds the float32 value of every simulated LD entry within 1e-13 of a rounding tie, 73,192 entries in all, and both comparison scripts apply it. The rebuilt LD then matches the reference's as long as the machine's float64 LD stays within 1e-13 of it; different summation orders moved it by at most 1.6e-15. The H200 node's CPU also drew 24 regions' prior weights a few bits differently, so `validation/reference/sim-priors.npz` keeps the weights each reference ran with.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="../bench/figures/accuracy-dark.svg">
  <img src="../bench/figures/accuracy.svg" alt="Each fit's largest PIP difference from susieR, by comparison, precision and device" width="720">
</picture></p>

Each dot is one fit's largest PIP difference from susieR, on the CPU, the RTX 4070 Laptop and the H200. Fits whose PIPs matched exactly sit in the column marked 0; every other difference is plotted at its value. The dashed line marks the 1e-6 criterion.

`validation/results/` holds one row per fit for every comparison above, and `validation/results/h200/` the H200's. To rerun them on the CPU:

```bash
python -m validation.sim compare --work /tmp/sim --ref validation/reference/sim-refblas
python -m validation.batch compare --work /tmp/batch --gwas2atlas ../gwas2atlas
```

To rerun every comparison on the H200, without the tests or timings:

```bash
VALIDATE_ONLY=1 CACHE=$HOME/susie-bench/ukbb bench/submit_h200.sh
```

## Real GWAS loci

The comparisons above use simulated Z-scores. `validation/loci.sbatch` compares susie-torch with susieR on real loci, as gwas2atlas fits them, using the Alzheimer's disease GWAS of [Bellenguez et al. (2022)](https://doi.org/10.1038/s41588-022-01024-z) from the GWAS Catalog (GCST90027158), which anyone can download.

1. The job downloads the summary statistics and two UCSC chain files, with resume and an md5 check.
2. `python -m validation.loci pick` takes the strongest variant of each run of genome-wide significant variants, and keeps 20 spread from the strongest signal (APOE) to the weakest. Each region is 1 Mb around its variant, rather than gwas2atlas's default 3 Mb window, and none touches the long-range LD regions gwas2atlas leaves out.
3. gwas2atlas fine-maps them with UK Biobank LD, with `validation/keep_rscript.py` in place of Rscript; the wrapper keeps every region's Z-scores, LD and susieR's outputs.
4. susie-torch fits the same files on the CPU in float64 and float32.

```bash
RUN=$HOME/susie-bench/loci sbatch --partition <a CPU partition> validation/loci.sbatch
```

`LOCI=$RUN/kept` with `VALIDATE_ONLY=1` adds the same regions on the H200; `bench/run_followup.sh` submits both. The results are in `validation/results/` as `loci-ad-*.jsonl`, the loci in `validation/loci/ad-loci.tsv`, and the repository keeps no summary statistics.

The 20 loci hold 2,391 to 7,308 variants each and 32 credible sets in all, 9 of them at APOE. In float64, on the CPU and the H200, every locus met every criterion: PIPs within 4.5e-9, `s` within 4.1e-9, and the same credible sets and convergence flags. In float32 the credible sets and convergence flags matched at every locus, but PIPs at APOE differed by 2.8e-3 on the CPU and 1.1e-4 on the H200, and `s` missed the criterion at 16 loci on the CPU and all 20 on the H200, by up to 2.9e-5.
