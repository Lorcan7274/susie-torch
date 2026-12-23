# Benchmarks

susie-torch was timed against susieR 0.12.35, run through `bench/susie_rss_timed.R` (the LD check, `susie_suff_stat`, then `susie_get_cs`, each timed), and against susie_fast 2.2.4, on FASRC's Cannon cluster. CPU runs used 8 cores of an Intel Xeon Platinum 8268 at 2.9 GHz. R ran with OpenBLAS on all 8 and with R's built-in reference BLAS, which FASRC's R module uses, on one. GPU runs used one NVIDIA H200 (driver 610.57, CUDA 13.2) and an RTX 4070 Laptop GPU. Each block is a UK Biobank block of 2,000 to 16,000 variants, with n = 200,000 and L = 10. The one-region times are medians over 8 regions of each block: the first 8 of its cached Z-score columns that hold a genome-wide significant variant (|z| of at least 5.45, which is p = 5e-8). Each engine ran each region once in a fresh process, and the H200 ran each three times. Every engine ran the same fit, with PolyFun's starting prior variance of 1e-4 and purity over every pair of a set's variants, on Z-scores simulated from each block with 0 to 3 causal variants. On these regions susie-torch's and susie_fast's PIPs on the CPU matched R's to 2.3e-9, with the same variants in credible sets (`bench/results/cannon-agree-regions.md`). The batch and parallel runs and the memory and kernel figures come from an earlier run, which used the first columns of each block whatever their signal and took medians of 3 to 6 runs; R's parallel runs at 12,000 variants ran once.

Seconds for one region, load, LD check and fit, median of 8 regions:

| Variants | R, reference BLAS, 1 core | R, OpenBLAS, 8 cores | susie-torch, 8 CPU cores | susie-torch, H200 |
|---:|---:|---:|---:|---:|
| 2,000 | 14.8 | 3.2 | 1.6 | 0.29 |
| 4,000 | 98.5 | 10.4 | 3.8 | 0.40 |
| 8,000 | 737 | 59.3 | 21.6 | 0.84 |
| 12,000 | 2,456 | 177 | 57.1 | 1.8 |
| 16,000 | 5,657 | 291 | 130 | 3.6 |

Seconds for the fit alone, median of 8 regions:

| Variants | R, OpenBLAS, 8 cores | susie_fast, 1 core | susie-torch, 8 CPU cores | susie-torch, H200 |
|---:|---:|---:|---:|---:|
| 2,000 | 1.4 | 0.17 | 0.49 | 0.25 |
| 4,000 | 2.9 | 0.15 | 0.52 | 0.28 |
| 8,000 | 21.2 | 8.9 | 2.4 | 0.27 |
| 12,000 | 27.7 | 6.5 | 3.5 | 0.28 |
| 16,000 | 29.6 | 0.82 | 5.9 | 0.30 |

A fit's time depends on its region as much as on the block's size, so the faint dots in the figure spread widely. Where weak effects have candidate credible sets of thousands of variants, checking their purity over every pair of variants takes most of the fit: at 8,000 variants the median credible-set step took 9.6 s of R's median fit of 21.2 s, and 1.5 s of susie-torch's 2.4 s on the CPU. susieR also computes the mean and median correlation in each candidate set, which `susie_rss.R` never reports and susie-torch skips. On the H200 the fit took 0.25 to 0.30 s at every size. susie_fast used one core for one region whatever `--threads` said, since it spreads its work across regions. The LD check took 8 to 40% longer in this run than in the earlier one, for R and susie-torch alike (and 1.1 s rather than 0.3 s for susie-torch at 2,000 variants), on a different node of the same partition; every engine here ran on the one node, alternating by block. The H200 times leave out reading the block from network storage, which its 8 regions share and which took 15 s cold at 16,000 variants; the command-line runs read a cached copy in every region but the first.

In batches of 1,024 the H200 fitted 90,920 regions an hour with the LD check and 95,327 without; at 16,000 variants, 55,905 with it. With 8 processes, R fitted 49 an hour with the LD check and 422 without, and susie_fast 1,054. susie-torch on the 8 CPU cores fitted 1,369 and 2,037 in batches of 64. A batch of one is the median of the 8 regions above, fitted one at a time inside one process, so without the start of Python that the table's command-line times include: 72 an hour on the CPU and 1,983 on the H200 with the LD check, and 2,080 and 12,746 without. R's 49 an hour repeats the eigendecomposition for every region, which `estimate_s_rss` can avoid by reusing one stored on the matrix; the 422 without the LD check is the fairer comparison.

The LD check, which is mostly an eigendecomposition, takes most of the time from 8,000 variants up: 118 of R's 177 s at 12,000 variants, and 5,550 of 5,657 s at 16,000 variants with reference BLAS. At 2,000 variants it is 40% of R's time and 12% of the H200's. On the H200, one float64 region used 6.5 GiB of device memory at 12,000 variants and 11.5 GiB at 16,000, and a batch of 1,024 used 12.9 and 17.7 GiB. On the H200, the eigendecomposition alone took 2.8 s at 16,000 variants. Its float64 matrix products ran at 64 TFLOP/s from 8,000 rows up, 96% of the 67 TFLOP/s tensor-core peak.

## Masked regions and the approximate LD check

When each region in a batch has its own mask, the exact LD check repeats the eigendecomposition for every mask. On the H200, with 8 masks each hiding 5% of variants, the exact check took 20.6 s at 16,000 variants and `ld_check_mode="approx"` 3.3 s; at 8,000 variants, 3.7 s and 0.7 s.

`ld_check_mode="approx"` needs one eigendecomposition for the whole batch, which unmasked columns need anyway, and then only the search for `s` in each masked column. `bench/ld_schur.py` timed both on a 4-core VM, on one column per block, with 1% to 30% of variants masked. Each row gives the longest time and largest error of three runs, with 0%, 0.5% and 2% of Z-score signs flipped to create mismatch.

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

## Running the benchmarks

The benchmark follows the rules of [Hoefler and Belli (SC '15)](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf) for reporting performance. Every repeat runs in a fresh process; susie-torch and R alternate on the same node; each result file starts with the CPU, GPU, driver, BLAS and versions it ran on; and the one-region figure shows every region beside the median. Sizes up to 8,000 variants run 6 times, so their minimum and maximum bound the median with 95% confidence; 12,000 and 16,000 run 3 times. R gets all the job's cores, in two ways: one region with every core, and one single-thread process per core across many regions.

Everything runs on a Slurm cluster from one command, in four jobs, so that the GPU is held only while it computes. A prepare job on a CPU node downloads the five UK Biobank blocks (5.7 GB) and draws each block's Z-scores once, so every machine fits the same regions. Once it succeeds, the CPU job and the H200 job start side by side; when both have ended, a collect job draws the figures and packs the run into one archive.

The CPU job runs `bench/susie_rss_timed.R`, susie-torch's command line and, where `SUSIE_FAST` names a [susie_fast](https://github.com/fast-genetics/susie_fast) binary, susie_fast, on the same node with all of the job's cores. susie_fast is a Rust rewrite of `susie_rss()` built to give susieR's numbers. It has no LD check, so it is compared on the fit alone, with the options that make its fit the one the R script runs: a starting prior variance of 1e-4 and purity over all pairs, not its defaults. On one region it used one core whatever `--threads` said, since it spreads its work across regions, so the job also runs R and susie_fast one region per core. `bench.py agree` checks that each engine's PIPs match R's on the benchmark regions. Each run records its wall time, its CPU time and its own peak memory.

The H200 job runs the tests; the timings, for batches of 1 to 1,024 regions with eigendecomposition and matrix product timed alone too; the 16,000-variant comparison with susieR that an 8 GB GPU cannot hold; and the simulated regions. Its batch times include reading the block from disk and copying it to the device; the one-region times of the follow-up run leave out the read. It starts no new repeat of the timings after 25 minutes and has a two-hour limit.

Once, on a login node, after loading Python and R (on FASRC, `module load python R`):

```bash
bench/setup_cluster.sh
```

It prints the four variables the run needs. One of them points at gwas2atlas, the fine-mapping pipeline susie-torch was first written for, which the script clones: the benchmark cuts its LD blocks with that pipeline's code. To see whether an H200 is free, and when Slurm would start the GPU job:

```bash
bench/check_h200.sh
```

Then start the run:

```bash
CPU_PARTITION=<a CPU partition> RUN=$HOME/susie-bench/run1 CACHE=$HOME/susie-bench/ukbb bench/run_cluster.sh
```

When `squeue -u $USER` shows nothing left, the figures, tables and raw results are in `$RUN.tar.gz`.

A second command, with the same variables and `REFBLAS_RSCRIPT` (an R with reference BLAS), times 8 genome-wide significant regions of each block for every engine, runs R with reference BLAS up to 16,000 variants, compares the Alzheimer's disease loci with susieR, and runs every comparison the H200 has not:

```bash
RUN=$HOME/susie-bench/followup CPU_PARTITION=<a CPU partition> CACHE=$HOME/susie-bench/ukbb bench/run_followup.sh
```

Its results are in the `.tar.gz` it names. To redraw the figures elsewhere, `pip install "susie-torch[bench]"` adds matplotlib and pandas:

```bash
python bench/plots.py run1/cpu/bench-*.jsonl run1/h200/bench-*.jsonl --h200-validation run1/h200
python bench/bench.py table run1/cpu/bench-*.jsonl run1/h200/bench-*.jsonl
```

`bench/plots.py` draws the README's three figures.
