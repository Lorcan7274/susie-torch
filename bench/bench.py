"""Time and peak memory of susie_rss.R and susie-torch on UK Biobank LD blocks of 2k to 16k variants.

`cpu` runs one engine (R or torch) on one region per size, each in a fresh process; `gpu` fits batches of
regions that share each block on a CUDA device; `table` prints the measured results as Markdown.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

import batch  # noqa: E402

from susie_torch import fit_batch  # noqa: E402

SIZES = {spec["p"]: name for name, spec in batch.SETS.items() if spec["source"] == "ukbb"}
N = 200000


def block(size, args):
    """The LD block, as gwas2atlas loads it, and the first validation column's Z-scores, which have no gaps."""
    name = SIZES[size]
    ld = batch.ukbb_ld(batch.SETS[name]["window"], size, args.cache, args.gwas2atlas)
    with np.load(ROOT / "validation" / "reference" / "batch-openblas" / name / "inputs.npz") as f:
        return ld, f["Z"][:, 0]


def write_inputs(size, args):
    work = Path(args.work) / str(size)
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "ld.f32").exists():
        ld, z = block(size, args)
        np.savetxt(work / "z.txt", z)
        ld.tofile(work / "ld.f32")
    return work


def cpu(args):
    for size in map(int, args.sizes.split(",")):
        work = write_inputs(size, args)
        prefix = work / args.engine
        common = [str(work / "z.txt"), str(work / "ld.f32"), str(N), "10", "0.95", str(prefix), "none", "FALSE", "TRUE"]
        env = {**os.environ, **{k: str(args.threads) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                "MKL_NUM_THREADS")}}
        if args.engine == "torch":
            cmd = [sys.executable, "-m", "susie_torch", *common, "--device", "cpu", "--threads", str(args.threads),
                   "--stats", f"{prefix}.timing.json"]
        else:
            cmd = [args.rscript, str(ROOT / "bench" / "susie_rss_timed.R"), *common]
        start = time.perf_counter()
        done = subprocess.run(cmd, env=env, capture_output=True, text=True)
        wall = time.perf_counter() - start
        if done.returncode:
            raise SystemExit(done.stderr)
        stages = json.loads(Path(f"{prefix}.timing.json").read_text())
        row = {"engine": args.label or args.engine, "device": "cpu", "threads": args.threads, "p": size, "G": 1,
               "wall_seconds": wall, "stages": stages,
               "peak_host_gib": max(s["peak_host_gib"] for s in stages.values())}
        emit(row, args.out)


def draw(ld, z0, G, seed):
    """G columns of Z-scores drawn from the block, the first one the validation column's."""
    rng = np.random.default_rng(seed)
    R = ld.to(torch.float64)
    lam, root = torch.linalg.eigh(R)
    root.mul_(lam.clamp(min=0).sqrt())
    p = R.shape[0]
    beta = torch.zeros((p, G), dtype=torch.float64, device=R.device)
    for g in range(G):
        hit = rng.choice(p, int(rng.choice([0, 1, 2, 3])), replace=False)
        beta[hit, g] = torch.as_tensor(rng.choice([-1, 1], hit.size) * rng.uniform(3, 10, hit.size) / math.sqrt(N),
                                       device=R.device)
    noise = torch.as_tensor(rng.standard_normal((p, G)), device=R.device)
    Z = (math.sqrt(N) * (R @ beta) + root @ noise).cpu().numpy()
    Z[:, 0] = z0
    return Z


def gpu(args):
    device = torch.device(args.device)
    warm = torch.eye(64, dtype=torch.float64)
    fit_batch(np.ones((64, 2)), warm, N, device=device)
    for size in map(int, args.sizes.split(",")):
        ld, z0 = block(size, args)
        load = time.perf_counter()
        X = torch.from_numpy(ld).to(device=device, dtype=torch.float64)
        torch.cuda.synchronize(device)
        load = time.perf_counter() - load
        Z = draw(X, z0, max(map(int, args.batches.split(","))), size)
        for G in map(int, args.batches.split(",")):
            for masked, mode in ((False, "exact"), (True, "exact"), (True, "approx")):
                if masked and G > args.max_masked:
                    continue
                mask = None
                if masked:
                    rng = np.random.default_rng(G)
                    mask = rng.uniform(size=(size, G)) > 0.05
                torch.cuda.empty_cache()
                start, out = time.perf_counter(), None
                try:
                    out = fit_batch(Z[:, :G], X, N, mask=mask, ld_check_mode=mode, device=device)
                except torch.OutOfMemoryError:
                    pass
                seconds = time.perf_counter() - start
                if out is None:
                    print(f"out of GPU memory: {size} variants, batch {G}, {'masked' if masked else 'no masks'}, "
                          f"{mode} LD check", file=sys.stderr, flush=True)
                    continue
                emit({"engine": "torch", "device": torch.cuda.get_device_name(device), "p": size, "G": G,
                      "masks": "own per column" if masked else "none", "ld_check": mode, "load_seconds": load,
                      "seconds": seconds,
                      "fits_per_second": G / seconds, "stages": out.stats,
                      "peak_device_gib": max(s.get("peak_device_gib", 0) for s in out.stats.values()),
                      "converged": int(out.converged.sum()), "errors": sum(e is not None for e in out.error)},
                     args.out)
        del X
        torch.cuda.empty_cache()


def emit(row, out):
    print(json.dumps(row), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


def table(args):
    rows = [json.loads(line) for path in args.results for line in Path(path).read_text().splitlines() if line]
    cpu_rows = [r for r in rows if r["device"] == "cpu"]
    if cpu_rows:
        print("| Engine | Variants | Load (s) | LD check (s) | Fit (s) | Total (s) | Peak memory (GiB) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in sorted(cpu_rows, key=lambda r: (r["engine"], r["p"])):
            st = r["stages"]
            total = sum(s["seconds"] for s in st.values())
            print(f"| {r['engine']} | {r['p']:,} | {st['load']['seconds']:.2f} | {st['ld_check']['seconds']:.2f} | "
                  f"{st['fit']['seconds']:.2f} | {total:.2f} | {r['peak_host_gib']:.2f} |")
    gpu_rows = [r for r in rows if r["device"] != "cpu"]
    if gpu_rows:
        print("\n| Variants | Batch | Masks | LD check | LD check (s) | Fit (s) | Fits per second | "
              "Peak GPU memory (GiB) |")
        print("|---:|---:|---|---|---:|---:|---:|---:|")
        for r in sorted(gpu_rows, key=lambda r: (r["p"], r["G"], r["masks"], r.get("ld_check", "exact"))):
            st = r["stages"]
            print(f"| {r['p']:,} | {r['G']} | {r['masks']} | {r.get('ld_check', 'exact')} | "
                  f"{st['ld_check']['seconds']:.2f} | "
                  f"{st['fit']['seconds']:.2f} | {r['fits_per_second']:.2f} | {r['peak_device_gib']:.2f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["cpu", "gpu", "table"])
    ap.add_argument("results", nargs="*", help="for table: JSON-lines files written with --out")
    ap.add_argument("--engine", choices=["r", "torch"], default="torch")
    ap.add_argument("--label", help="the engine's name in the table, e.g. 'R, OpenBLAS'")
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sizes", default="2000,4000,8000,12000,16000")
    ap.add_argument("--batches", default="1,8,64,256")
    ap.add_argument("--max-masked", type=int, default=8, help="largest batch to run with a mask per column")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--work", default=str(ROOT / "bench" / "work"))
    ap.add_argument("--cache", help="where UK Biobank blocks are kept (default: --work)")
    ap.add_argument("--gwas2atlas", default=os.environ.get("GWAS2ATLAS", str(ROOT.parent / "gwas2atlas")))
    ap.add_argument("--out", help="append one JSON row per run here")
    args = ap.parse_args()
    args.cache = args.cache or args.work
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    {"cpu": cpu, "gpu": gpu, "table": table}[args.action](args)


if __name__ == "__main__":
    main()
