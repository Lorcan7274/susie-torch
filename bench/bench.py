"""Time and peak memory of susie_rss.R and susie-torch on UK Biobank LD blocks of 2k to 16k variants.

`prepare` downloads the blocks and draws each block's Z-scores once, so timed jobs never wait on the network and
every machine fits the same regions; `cli` runs one engine (R or susie-torch's command line) on one region, each run
in a fresh process; `parallel` runs R on many regions at once, several processes of a few threads each, as a CPU
node would fine-map many GWAS; `batch` fits one region, batches of regions that share a block, and batches with a
mask per region, through fit_batch on a GPU or the CPU; `table` prints medians over repeats. Every output file
starts with a row describing the machine and software the runs used.
"""
import argparse
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

import batch  # noqa: E402

from susie_torch import fit_batch, stages as stage_settings  # noqa: E402

SIZES = {spec["p"]: name for name, spec in batch.SETS.items() if spec["source"] == "ukbb"}
N = 200000
SIGNIFICANT = 5.45  # |z| at p = 5e-8, below which gwas2atlas leaves a region out
R_INFO = ('cat(R.version.string, as.character(packageVersion("susieR")), La_library(), extSoftVersion()[["BLAS"]], '
          'sep = "\\n")')


def cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            return next(line.split(":", 1)[1].strip() for line in fh if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def command(*cmd, cwd=None):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def smi(device, fields):
    """nvidia-smi's values of fields for device, or None; the device is found by UUID, else taken as the first."""
    if device.type != "cuda" or not shutil.which("nvidia-smi"):
        return None
    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    for which in ([f"--id=GPU-{uuid}"] if uuid else []) + [None]:
        out = command("nvidia-smi", *([which] if which else []), f"--query-gpu={','.join(fields)}",
                      "--format=csv,noheader,nounits")
        if out:
            return dict(zip(fields, (v.strip() for v in out.splitlines()[0].split(","))))
    return None


STATE = ["clocks.sm", "clocks.max.sm", "temperature.gpu", "power.draw"]


def gpu_state(device):
    """The GPU's clocks, temperature, power and the reasons its clocks are held down, to show throttling."""
    for reasons in ("clocks_event_reasons.active", "clocks_throttle_reasons.active", None):
        state = smi(device, STATE + ([reasons] if reasons else []))
        if state:
            return state
    return None


def environment(device, args, rscript=None, susie_fast=None):
    env = {"kind": "environment", "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "host": platform.node(), "cpu": cpu_model(), "logical_cpus": os.cpu_count(), "threads": args.threads,
           "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "commit": command("git", "rev-parse", "--short", "HEAD", cwd=ROOT),
           "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update(gpu=props.name, gpu_memory_gib=props.total_memory / 2**30, cuda=torch.version.cuda,
                   allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                   linalg=str(torch.backends.cuda.preferred_linalg_library()),
                   **(smi(device, ["driver_version", "serial", "pci.bus_id", "power.limit"]) or {}))
    if rscript:
        info = command(rscript, "-e", R_INFO)
        if info is None:
            raise SystemExit(f"{rscript} cannot load susieR")
        env.update(zip(("r", "susier", "lapack", "blas"), info.splitlines()))
        if env["susier"] != "0.12.35":
            print(f"warning: {rscript} has susieR {env['susier']}, not 0.12.35", file=sys.stderr)
    if susie_fast:
        env["susie_fast"] = command(susie_fast, "--version")
        if env["susie_fast"] is None:
            raise SystemExit(f"{susie_fast} does not run")
    home = str(Path.home())
    return {k: v.replace(home, "~") if isinstance(v, str) else v for k, v in env.items()}


def sizes(args):
    return [int(s) for s in args.sizes.split(",")]


def check_cache(args):
    missing = [s for s in sizes(args) if not (Path(args.cache) / f"{batch.SETS[SIZES[s]]['window']}_{s}.npy").exists()]
    if args.no_download and missing:
        raise SystemExit(f"no block of {', '.join(map(str, missing))} variants in {args.cache}; "
                         "run `bench/bench.py prepare` first")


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


def prepare(args):
    check_cache(args)
    for size in sizes(args):
        columns(size, max(batches(args)), args)
        print(size, write_inputs(size, args), flush=True)


def batches(args):
    return sorted(int(b) for b in args.batches.split(","))


def columns(size, G, args):
    """G columns of Z-scores for the block, drawn once and kept beside it, the first the validation column's."""
    path = Path(args.cache) / f"{batch.SETS[SIZES[size]]['window']}_{size}_Z.npy"
    if path.exists():
        Z = np.load(path)
        if Z.shape[1] >= G:
            return Z[:, :G]
    if args.no_download:
        raise SystemExit(f"no Z-scores for {size} variants in {args.cache}; run `bench/bench.py prepare` first")
    ld, z0 = block(size, args)
    Z = draw(torch.from_numpy(ld), z0, G, size)
    np.save(path, Z)
    return Z


def significant(size, K, args):
    """The numbers of the K Z-score columns of the block, from --first-region on, that hold a genome-wide significant
    variant."""
    Z = columns(size, 64, args)
    keep = [g for g in range(Z.shape[1]) if np.abs(Z[:, g]).max() >= SIGNIFICANT][args.first_region:][:K]
    if len(keep) < K:
        raise SystemExit(f"the first 64 columns of the {size}-variant block hold too few significant regions")
    return keep


def regions_of(size, args, work):
    """(region, Z-score file) for each region a `cli` run fits: the validation column, or --regions significant ones."""
    if not args.regions:
        return [(None, work / "z.txt")]
    Z = columns(size, 64, args)
    out = []
    for g in significant(size, args.regions, args):
        np.savetxt(work / f"z{g}.txt", Z[:, g])
        out.append((g, work / f"z{g}.txt"))
    return out


# a forked child is charged the memory of the process it forked from, so children start from this small launcher
LAUNCHER = ("import os, sys; pid = os.posix_spawnp(sys.argv[2], sys.argv[2:], os.environ); _, s, u = os.wait4(pid, 0); "
            "open(sys.argv[1], 'w').write(f'{u.ru_maxrss} {u.ru_utime + u.ru_stime}'); "
            "sys.exit(os.waitstatus_to_exitcode(s))")


def run_child(cmd, env, log):
    """Run cmd with its output in log; its exit status, its own peak resident memory in GiB (Linux) and its CPU
    seconds, user and system, over all its threads."""
    usage = Path(f"{log}.usage")
    with open(log, "w") as fh:
        code = subprocess.run([sys.executable, "-S", "-c", LAUNCHER, str(usage), *map(str, cmd)], env=env,
                              stdout=fh, stderr=subprocess.STDOUT).returncode
    if not usage.exists():
        return code, math.nan, math.nan
    rss, cpu = usage.read_text().split()
    return code, int(rss) / 2**20, float(cpu)


def thread_env(threads):
    return {**os.environ, **{k: str(threads) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}


def engine_command(engine, args, work, z, prefix, size, check_ld=True):
    """The command that fine-maps one region with z (a file of Z-scores) on the block in work, as susie_rss.R does,
    PolyFun's starting prior variance of 1e-4 included."""
    common = [str(z), str(work / "ld.f32"), str(N), "10", "0.95", str(prefix), "none", "FALSE",
              "TRUE" if check_ld else "FALSE"]
    if engine == "torch":
        return [sys.executable, "-m", "susie_torch", *common, "--device", "cpu", "--threads", str(args.threads),
                "--scaled-prior-variance", "1e-4", "--xcorr", "unscaled", "--stats", f"{prefix}.timing.json"]
    if engine == "r":
        return [args.rscript, str(ROOT / "bench" / "susie_rss_timed.R"), *common]
    table = Path(f"{prefix}.z.tsv")
    table.write_text("z\n" + "".join(f"{float(v)!r}\n" for v in np.loadtxt(z)))
    # susie_fast has no LD check; these options make its fit the one susie_rss.R runs, purity over all pairs
    return [args.susie_fast, "fit", "--sumstats", str(table), "--ld", str(work / "ld.f32"), "--ld-format", "f32",
            "--n", str(N), "--L", "10", "--coverage", "0.95", "--scaled-prior-variance", "1e-4", "--n-purity",
            str(size), "--estimate-residual-variance", "false", "--standardize", "false", "--check-prior", "true",
            "--susier-version", "0.12.35", "--exact", "--threads", str(args.threads), "--out", str(prefix)]


def stages_of(engine, prefix):
    if engine != "susie_fast":
        return json.loads(Path(f"{prefix}.timing.json").read_text())
    s = json.loads(Path(f"{prefix}.summary.json").read_text())
    return {"load": {"seconds": s["seconds_read"]}, "fit": {"seconds": s["seconds_fit"], "niter": s.get("niter")}}


def peak_of(stages, rss):
    """A run's peak memory: R and susie-torch reset the kernel's high-water mark at each step and record each one."""
    return max([rss] + [s["peak_host_gib"] for s in stages.values() if "peak_host_gib" in s])


def cli(args):
    check_cache(args)
    emit(environment(torch.device("cpu"), args, args.rscript if args.engine == "r" else None,
                     args.susie_fast if args.engine == "susie_fast" else None), args.out)
    env = thread_env(args.threads)
    for rep in range(args.first_repeat, args.first_repeat + args.repeats):
        for size in sizes(args):
            work = write_inputs(size, args)
            for region, z in regions_of(size, args, work):
                prefix = work / (args.engine if region is None else f"{args.engine}-{region}")
                cmd = engine_command(args.engine, args, work, z, prefix, size)
                start = time.perf_counter()
                code, rss, cpu_seconds = run_child(cmd, env, f"{prefix}.log")
                wall = time.perf_counter() - start
                if code:
                    raise SystemExit(Path(f"{prefix}.log").read_text()[-4000:])
                stages = stages_of(args.engine, prefix)
                row = {"kind": "run", "mode": "cli", "engine": args.label or args.engine, "device": "cpu",
                       "threads": args.threads, "p": size, "G": 1, "repeat": rep, "wall_seconds": wall,
                       "stages": stages, "cpu_seconds": cpu_seconds, "peak_host_gib": peak_of(stages, rss)}
                emit(row if region is None else {**row, "region": region}, args.out)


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


def runs(G, max_masked):
    """The configurations timed for a batch of G regions: no masks, then a mask per region in each LD check mode."""
    yield None, "exact"
    if G <= max_masked:
        yield "own per column", "exact"
        yield "own per column", "approx"


def batch_runs(args):
    """fit_batch on one region, on batches of regions that share each block, and on batches with a mask per region."""
    check_cache(args)
    stage_settings.RESET_HOST_PEAK = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no CUDA device; --device cpu runs the same steps on the CPU")
    if args.linalg:
        torch.backends.cuda.preferred_linalg_library(args.linalg)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU: {cpu_model()}"
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    emit(environment(device, args), args.out)
    Gs = batches(args)
    warm = torch.eye(256, dtype=torch.float64) * 0.5 + 0.5 / 256
    for masks, mode in runs(Gs[0], args.max_masked):
        fit_batch(np.ones((256, 2)), warm, N, scaled_prior_variance=1e-4, xcorr="unscaled",
                  mask=None if masks is None else np.arange(256) % 7 > 0,
                  ld_check_mode=mode, device=device)
    deadline = time.monotonic() + 60 * args.minutes if args.minutes else math.inf
    peak = "peak_device_gib" if device.type == "cuda" else "peak_host_gib"
    for size in sizes(args):
        start = time.perf_counter()
        ld, _ = block(size, args)
        read = time.perf_counter() - start
        Z = columns(size, max(Gs[-1], 64), args)
        alone = significant(size, args.regions, args) if args.regions else None
        start = time.perf_counter()
        X = torch.from_numpy(ld).to(device=device, dtype=torch.float64)
        sync()
        load = time.perf_counter() - start
        for rep in range(args.first_repeat, args.first_repeat + args.repeats):
            if rep > args.first_repeat and time.monotonic() > deadline:
                print(f"past --minutes: {size} variants ran {rep - args.first_repeat} time(s)", file=sys.stderr,
                      flush=True)
                break
            for G in Gs:
                for (masks, mode), region in [(run, r) for run in runs(G, args.max_masked)
                                              for r in (alone if G == 1 and run[0] is None and alone else [None])]:
                    mask = None if masks is None else np.random.default_rng(G).uniform(size=(size, G)) > 0.05
                    cols = Z[:, :G] if region is None else Z[:, region:region + 1]
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    time.sleep(args.cooldown)
                    state = gpu_state(device)
                    start = time.perf_counter()
                    try:
                        out = fit_batch(cols, X, N, scaled_prior_variance=1e-4, xcorr="unscaled", mask=mask,
                                        ld_check_mode=mode, device=device)
                    except torch.OutOfMemoryError:
                        print(f"out of memory: {size} variants, batch {G}, {masks or 'no masks'}, {mode} LD check",
                              file=sys.stderr, flush=True)
                        emit({"kind": "out_of_memory", "mode": "batch", "engine": "susie-torch", "device": name,
                              "p": size, "G": G, "repeat": rep, "masks": masks or "none", "ld_check": mode}, args.out)
                        continue
                    seconds = time.perf_counter() - start
                    row = {"kind": "run", "mode": "batch", "engine": "susie-torch", "device": name, "p": size,
                           "G": G, "repeat": rep, "masks": masks or "none", "ld_check": mode, "read_seconds": read,
                           "load_seconds": load, "seconds": seconds, "fits_per_second": G / seconds,
                           "stages": out.stats, "peak_device_gib": max(s.get(peak, 0) for s in out.stats.values()),
                           "converged": int(out.converged.sum()), "errors": sum(e is not None for e in out.error),
                           "niter": int(out.niter.max()), "gpu_before": state, "gpu_after": gpu_state(device)}
                    emit(row if region is None else {**row, "region": region}, args.out)
        del X
        if device.type == "cuda":
            torch.cuda.empty_cache()


def kernels(args):
    """eigh and a dense product alone, in float64, at each block size: the core of the LD check, and the rate the
    device reaches on the operation the fit is made of, to set against its peak."""
    check_cache(args)
    device = torch.device(args.device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else f"CPU: {cpu_model()}"
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    if args.linalg:
        torch.backends.cuda.preferred_linalg_library(args.linalg)
    emit(environment(device, args), args.out)
    warm = torch.eye(512, dtype=torch.float64, device=device)
    torch.linalg.eigh(warm)
    warm @ warm
    for size in sizes(args):
        X = torch.from_numpy(block(size, args)[0]).to(device=device, dtype=torch.float64)
        for rep in range(args.first_repeat, args.first_repeat + args.repeats):
            timed = {}
            for op in ("eigh", "gemm"):
                sync()
                start = time.perf_counter()
                out = torch.linalg.eigh(X) if op == "eigh" else X @ X
                sync()
                timed[op] = time.perf_counter() - start
                del out
            emit({"kind": "kernel", "device": name, "p": size, "repeat": rep, "eigh_seconds": timed["eigh"],
                  "gemm_seconds": timed["gemm"], "gemm_tflops": 2 * size**3 / timed["gemm"] / 1e12,
                  "gpu_after": gpu_state(device)}, args.out)
        del X
        if device.type == "cuda":
            torch.cuda.empty_cache()


def parallel(args):
    """K regions of each block at once, in P processes of T threads, as a CPU node fine-maps many GWAS one per run."""
    check_cache(args)
    emit(environment(torch.device("cpu"), args, args.rscript if args.engine == "r" else None,
                     args.susie_fast if args.engine == "susie_fast" else None), args.out)
    env = thread_env(args.threads)
    K = args.regions or 2 * args.processes
    check_ld = args.check_ld and args.engine != "susie_fast"
    for rep in range(args.first_repeat, args.first_repeat + args.repeats):
        for size in sizes(args):
            work = write_inputs(size, args)
            Z = columns(size, K, args)
            todo = []
            for k in range(K):
                np.savetxt(work / f"z{k}.txt", Z[:, k])
                prefix = work / f"parallel-{args.engine}-{k}"
                todo.append((engine_command(args.engine, args, work, work / f"z{k}.txt", prefix, size, check_ld),
                             f"{prefix}.log", prefix))
            start = time.perf_counter()
            with ThreadPoolExecutor(args.processes) as pool:
                done = list(pool.map(lambda job: run_child(job[0], env, job[1]), todo))
            seconds = time.perf_counter() - start
            failed = [log for (code, _, _), (_, log, _) in zip(done, todo) if code]
            if failed:
                raise SystemExit(Path(failed[0]).read_text()[-4000:])
            peaks = [peak_of(stages_of(args.engine, prefix), rss) for (_, rss, _), (_, _, prefix) in zip(done, todo)]
            emit({"kind": "run", "mode": "parallel", "engine": args.label or args.engine, "device": "cpu", "p": size,
                  "G": K, "processes": args.processes, "threads": args.threads, "ld_check": check_ld, "repeat": rep,
                  "seconds": seconds, "fits_per_second": K / seconds, "cpu_seconds": sum(c for _, _, c in done),
                  "peak_host_gib": max(peaks)}, args.out)


def read_pips(path):
    """PIPs and credible-set labels of a .susie.tsv (R, susie-torch) or a susie_fast .variants.tsv."""
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in fh if line.strip()]
    pip, cs = head.index("pip"), head.index("cs")
    label = lambda v: math.nan if v == "NA" else float(v.lstrip("L"))  # noqa: E731
    return np.array([float(r[pip]) for r in rows]), np.array([label(r[cs]) for r in rows])


def agree(args):
    """How far each engine's PIPs from its last `cli` run are from R's on the same inputs, region by region."""
    print("| Variants | Region | Engine | Largest PIP difference from R | Same variants in credible sets |")
    print("|---:|---:|---|---:|---|")
    for size in sizes(args):
        work = Path(args.work) / str(size)
        for r_path in [work / "r.susie.tsv", *sorted(work.glob("r-*.susie.tsv"), key=lambda q: int(q.name[2:-10]))]:
            if not r_path.exists():
                continue
            tag = r_path.name[1:-10]
            rp, rc = read_pips(r_path)
            for name, path in (("susie-torch", work / f"torch{tag}.susie.tsv"),
                               ("susie_fast", work / f"susie_fast{tag}.variants.tsv")):
                if path.exists():
                    tp, tc = read_pips(path)
                    same = np.array_equal(np.isfinite(rc), np.isfinite(tc))
                    print(f"| {size:,} | {tag[1:] or 0} | {name} | {np.abs(rp - tp).max():.2g} | "
                          f"{'yes' if same else 'no'} |")


def emit(row, out):
    print(json.dumps(row), flush=True)
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


def load_rows(paths):
    """The runs in the files, each with the environment row that precedes it in its file."""
    rows = []
    for path in paths:
        env = {}
        for line in Path(path).read_text().splitlines():
            if not line:
                continue
            r = json.loads(line)
            if r.get("kind") == "environment":
                env = r
            elif r.get("kind", "run") == "run":
                r.setdefault("mode", "cli" if r["device"] == "cpu" and "masks" not in r else "batch")
                rows.append({**r, "env": env})
    return rows


def median(rows, get):
    return statistics.median(get(r) for r in rows)


def groups(rows, key):
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def table(args):
    rows = load_rows(args.results)
    cli_rows = [r for r in rows if r["mode"] == "cli"]
    if cli_rows:
        print("| Engine | Variants | Runs | Load (s) | LD check (s) | Fit (s) | Total (s) | CPU time (s) | "
              "Peak memory (GiB) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for (engine, p), rs in sorted(groups(cli_rows, lambda r: (r["engine"], r["p"])).items()):
            st = lambda k: f"{median(rs, lambda r: r['stages'][k]['seconds']):.2f}" \
                if k in rs[0]["stages"] else "none"  # noqa: E731
            total = median(rs, lambda r: sum(s["seconds"] for s in r["stages"].values()))
            cpu = [r["cpu_seconds"] for r in rs if r.get("cpu_seconds") is not None]
            cpu = f"{statistics.median(cpu):.1f}" if cpu else "not recorded"
            print(f"| {engine} | {p:,} | {len(rs)} | {st('load')} | {st('ld_check')} | {st('fit')} | "
                  f"{total:.2f} | {cpu} | {max(r['peak_host_gib'] for r in rs):.2f} |")
    batch_rows = [r for r in rows if r["mode"] == "batch"]
    if batch_rows:
        print("\n| Device | Variants | Batch | Masks | LD check | Runs | LD check (s) | Fit (s) | Fits per second | "
              "Peak memory (GiB) |")
        print("|---|---:|---:|---|---|---:|---:|---:|---:|---:|")
        key = lambda r: (r["device"], r["p"], r["G"], r["masks"], r.get("ld_check", "exact"))  # noqa: E731
        for (device, p, G, masks, mode), rs in sorted(groups(batch_rows, key).items()):
            st = lambda k: median(rs, lambda r: r["stages"][k]["seconds"])  # noqa: E731
            print(f"| {device} | {p:,} | {G} | {masks} | {mode} | {len(rs)} | {st('ld_check'):.2f} | {st('fit'):.2f} | "
                  f"{median(rs, lambda r: r['fits_per_second']):.2f} | {max(r['peak_device_gib'] for r in rs):.2f} |")
    par_rows = [r for r in rows if r["mode"] == "parallel"]
    if par_rows:
        print("\n| Engine | Variants | Regions | Processes x threads | LD check | Runs | Seconds | Fits per second |")
        print("|---|---:|---:|---|---|---:|---:|---:|")
        key = lambda r: (r["engine"], r["p"], r["G"], r["processes"], r["threads"], r.get("ld_check", True))  # noqa
        for (engine, p, G, P, T, ld), rs in sorted(groups(par_rows, key).items()):
            print(f"| {engine} | {p:,} | {G} | {P} x {T} | {'yes' if ld else 'no'} | {len(rs)} | "
                  f"{median(rs, lambda r: r['seconds']):.1f} | {median(rs, lambda r: r['fits_per_second']):.3f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "cli", "parallel", "batch", "kernels", "agree", "table"])
    ap.add_argument("results", nargs="*", help="for table: JSON-lines files written with --out")
    ap.add_argument("--engine", choices=["r", "torch", "susie_fast"], default="torch")
    ap.add_argument("--susie-fast", default="susie_fast", help="the susie_fast binary")
    ap.add_argument("--check-ld", type=lambda s: s.upper() == "TRUE", default=True,
                    help="parallel: TRUE (default) or FALSE, whether R and susie-torch run the LD check")
    ap.add_argument("--label", help="the engine's name in the table, e.g. 'R, OpenBLAS'")
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sizes", default="2000,4000,8000,12000,16000")
    ap.add_argument("--batches", default="1,8,64,256")
    ap.add_argument("--max-masked", type=int, default=8, help="largest batch to run with a mask per column")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--first-repeat", type=int, default=1, help="number of the first repeat, to interleave engines")
    ap.add_argument("--minutes", type=float, help="batch: once past this, run each remaining size only once")
    ap.add_argument("--cooldown", type=float, default=1.0, help="batch: seconds of rest before each run")
    ap.add_argument("--linalg", choices=["cusolver", "magma"], help="batch: the CUDA linear algebra library to use")
    ap.add_argument("--processes", type=int, default=1, help="parallel: R processes at once")
    ap.add_argument("--regions", type=int, help="parallel: regions per block (default: twice --processes); cli and "
                    "batch: fit this many significant regions of each block one at a time")
    ap.add_argument("--first-region", type=int, default=0, help="cli and batch: skip this many significant regions")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--work", default=str(ROOT / "bench" / "work"))
    ap.add_argument("--cache", help="where UK Biobank blocks are kept (default: --work)")
    ap.add_argument("--no-download", action="store_true", help="stop rather than download a missing block")
    ap.add_argument("--gwas2atlas", default=os.environ.get("GWAS2ATLAS", str(ROOT.parent / "gwas2atlas")))
    ap.add_argument("--out", help="append one JSON row per run here")
    args = ap.parse_args()
    args.cache = args.cache or args.work
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "cli": cli, "parallel": parallel, "batch": batch_runs, "kernels": kernels, "agree": agree,
     "table": table}[args.action](args)


if __name__ == "__main__":
    main()
