# Benchmarks

susie-torch was timed against susieR 0.12.35, run through `susie_rss.R`, and against susie_fast 2.2.4, on FASRC's Cannon cluster. CPU runs used 8 cores of an Intel Xeon Platinum 8268 at 2.9 GHz. R ran with OpenBLAS on all 8 and with R's built-in reference BLAS, which FASRC's R module uses, on one. GPU runs used one NVIDIA H200 (driver 610.57, CUDA 13.2) and an RTX 4070 Laptop GPU. Each region is a UK Biobank block of 2,000 to 16,000 variants with n = 200,000 and L = 10. Each value is the median of 6 runs up to 8,000 variants and of 3 at 12,000 and 16,000, each run a fresh process; R with reference BLAS ran 3 times up to 8,000 variants, and the laptop once. On these regions every engine's PIPs matched R's to 2.1e-9, with the same credible sets (`bench/results/cannon-agree.md`).

Seconds for one region, load, LD check and fit:

| Variants | R, reference BLAS, 1 core | R, OpenBLAS, 8 cores | susie-torch, 8 CPU cores | susie-torch, H200 |
|---:|---:|---:|---:|---:|
| 2,000 | 12.4 | 2.6 | 0.56 | 0.23 |
| 4,000 | 90.1 | 8.2 | 2.4 | 0.48 |
| 8,000 | 715 | 62.5 | 17.5 | 0.94 |
| 12,000 | not run | 100 | 44.8 | 1.8 |
| 16,000 | not run | 325 | 104 | 3.6 |

Seconds for the fit alone:

| Variants | R, OpenBLAS, 8 cores | susie_fast, 1 core | susie-torch, 8 CPU cores | susie-torch, H200 |
|---:|---:|---:|---:|---:|
| 2,000 | 1.3 | 0.25 | 0.28 | 0.17 |
| 4,000 | 2.7 | 0.14 | 0.55 | 0.34 |
| 8,000 | 31.6 | 19.1 | 3.9 | 0.32 |
| 12,000 | 11.9 | 0.29 | 0.83 | 0.25 |
| 16,000 | 136 | 82.3 | 13.3 | 0.32 |

The fit's time depends more on the region than on its size. The 8,000-variant region has no genome-wide significant variant (its largest |z| is 5.15) and the 16,000-variant region a weak one (6.24). In each, nine of the ten effects have 95% candidate credible sets of 7,400 to 15,200 variants, and checking their purity over every pair of variants takes most of the fit: 8.7 of 9.8 s at 8,000 variants and 33.4 of 35.3 s at 16,000, for susie-torch on a 4-core test machine. None of those sets passes. The 12,000-variant region has a strong signal (9.16) and fitted in 1.1 s there. susieR also computes the mean and median correlation in each candidate set, which `susie_rss.R` never reports and susie-torch skips, so R's fit of those regions takes longer still. On the H200 the fit took 0.17 to 0.34 s at every size. susie_fast used one core for one region whatever `--threads` said, since it spreads its work across regions.

In batches of 1,024 the H200 fitted 90,920 regions an hour with the LD check and 95,327 without; at 16,000 variants, 55,905 with it. With 8 processes, R fitted 49 an hour with the LD check and 422 without, and susie_fast 1,054. susie-torch on the 8 CPU cores fitted 1,369 and 2,037 in batches of 64. A batch of one is the 12,000-variant region alone, the quickest region to fit, so on the CPU a batch of one fitted faster per region than larger batches.

The LD check, which is mostly an eigendecomposition, takes most of the time in every engine that runs it: 84 of R's 100 s at 12,000 variants, and 680 of 715 s at 8,000 variants with reference BLAS. Peak memory is resident memory for CPU runs, which for susie-torch includes the Python and torch runtime, and memory allocated on the device for GPU runs; the H200 used 11.5 GiB at 16,000 variants. On the H200, the eigendecomposition alone took 2.8 s at 16,000 variants. Its float64 matrix products ran at 64 TFLOP/s from 8,000 rows up, 96% of the 67 TFLOP/s tensor-core peak.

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

When `squeue -u $USER` shows nothing left, the figures, tables and raw results are in `$RUN.tar.gz`.

A second command, with the same variables and `REFBLAS_RSCRIPT` (an R with reference BLAS), times 8 genome-wide significant regions of each block for every engine, runs R with reference BLAS up to 16,000 variants, compares the Alzheimer's disease loci with susieR, and runs every comparison the H200 has not:

```bash
CPU_PARTITION=<a CPU partition> CACHE=$SCRATCH/susie-bench/ukbb bench/run_followup.sh
```

Its results are in the `.tar.gz` it names. To redraw the figures elsewhere, `pip install "susie-torch[bench]"` adds matplotlib and pandas:

```bash
python bench/plots.py run1/cpu/bench-*.jsonl run1/h200/bench-*.jsonl --h200-validation run1/h200
python bench/bench.py table run1/cpu/bench-*.jsonl run1/h200/bench-*.jsonl
```

`bench/plots.py` draws the README's three figures.
