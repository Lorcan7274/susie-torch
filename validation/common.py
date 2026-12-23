import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from susie_torch import cli
from susie_torch.ibss import FitError

INPUTS = ("z.txt", "ld.f32", "prior.txt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_inputs(work, z, ld, prior, normalized=False):
    """The files gwas2atlas's run_susie writes for the R script, and their checksums; prior is scaled to sum to 1
    unless normalized says it already was."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    np.savetxt(work / "z.txt", z)
    np.asarray(ld, dtype=np.float32).tofile(work / "ld.f32")
    if prior is not None:
        with np.errstate(invalid="ignore"):
            np.savetxt(work / "prior.txt", np.asarray(prior) if normalized else np.asarray(prior) / np.sum(prior))
    elif (work / "prior.txt").exists():
        os.remove(work / "prior.txt")
    return {name: sha256(work / name) for name in INPUTS if (work / name).exists()}


def arguments(work, case, out_prefix):
    prior = str(Path(work) / "prior.txt") if case.get("prior") else "none"
    return [str(Path(work) / "z.txt"), str(Path(work) / "ld.f32"), str(case["n"]), str(case["L"]),
            str(case["coverage"]), str(out_prefix), prior, str(case["erv"]).upper(), str(case["check_ld"]).upper()]


def run_r(rscript, script, work, case, ref_dir, threads=1):
    """Run susie_rss.R on one case and keep its two outputs, exit status, error and time in ref_dir."""
    ref_dir = Path(ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    prefix = Path(work) / "r"
    for ext in (".susie.tsv", ".susie.lambda.txt"):
        if os.path.exists(f"{prefix}{ext}"):
            os.remove(f"{prefix}{ext}")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)}
    start = time.perf_counter()
    done = subprocess.run([rscript, str(script)] + arguments(work, case, prefix),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    status = {"returncode": done.returncode, "seconds": time.perf_counter() - start,
              "stderr": done.stderr[-4000:], "inputs": {k: sha256(Path(work) / k) for k in INPUTS
                                                         if (Path(work) / k).exists()}}
    for src, dst in [(f"{prefix}{ext}", f"r{ext}.gz") for ext in (".susie.tsv", ".susie.lambda.txt")] + \
            [(Path(work) / "z.txt", "z.txt.gz")]:
        if os.path.exists(src):
            with open(src, "rb") as fin, gzip.open(ref_dir / dst, "wb") as fout:
                shutil.copyfileobj(fin, fout)
    (ref_dir / "status.json").write_text(json.dumps(status, indent=1))
    return status


def read_tsv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh][1:]
    pip = np.array([float(r[0]) for r in rows])
    cs = np.array([math.nan if r[1] == "NA" else float(r[1]) for r in rows])
    return pip, cs, {r[2] for r in rows}


def read_text(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        return fh.read().strip()


def run_torch(work, case, device, dtype, threads=None, susier="0.12.35", prior_variance=1e-4, xcorr="unscaled"):
    """Our CLI on the same files, with the starting prior variance and the purity matrix of the reference
    (susie_rss.R's unless told otherwise); (status, prefix) with status 0 or the FitError message."""
    prefix = Path(work) / f"t_{device}_{dtype}"
    for ext in (".susie.tsv", ".susie.lambda.txt"):
        Path(f"{prefix}{ext}").unlink(missing_ok=True)
    argv = arguments(work, case, prefix) + ["--device", device, "--dtype", dtype, "--susier", susier,
                                            "--scaled-prior-variance", repr(prior_variance), "--xcorr", xcorr]
    if threads:
        argv += ["--threads", str(threads)]
    try:
        result = cli.run(cli.parser().parse_args(argv))
    except FitError as e:
        return str(e), prefix, None
    return 0, prefix, result


def compare(ref_dir, prefix, status, r_status, s=None):
    """One row of the validation table: how our files differ from susie_rss.R's."""
    row = {"r_ok": r_status["returncode"] == 0, "t_ok": status == 0}
    if not row["r_ok"] or not row["t_ok"]:
        row["agree"] = row["r_ok"] == row["t_ok"]
        row["note"] = (r_status["stderr"].strip().splitlines() or [""])[-3:] if not row["r_ok"] else ""
        if not row["r_ok"] and not row["t_ok"]:
            row["same_error"] = " ".join(status.split()) in " ".join(r_status["stderr"].split())
            lam = Path(ref_dir) / "r.susie.lambda.txt.gz"
            row["s_r"] = read_text(lam) if lam.exists() else None
            t_lam = Path(f"{prefix}.susie.lambda.txt")
            row["s_t"] = read_text(t_lam) if t_lam.exists() else None
            row["ds"] = None if row["s_r"] in (None, "NA") or row["s_t"] in (None, "NA") else \
                abs(float(row["s_r"]) - float(row["s_t"]))
            close = row["s_r"] == row["s_t"] or (row["ds"] is not None and row["ds"] <= 1e-6)
            row["agree"] = row["same_error"] and close
        return row
    rp, rc, rconv = read_tsv(Path(ref_dir) / "r.susie.tsv.gz")
    tp, tc, tconv = read_tsv(f"{prefix}.susie.tsv")
    rs, ts = read_text(Path(ref_dir) / "r.susie.lambda.txt.gz"), read_text(f"{prefix}.susie.lambda.txt")
    row.update(
        m=rp.size, max_dpip=float(np.max(np.abs(rp - tp))),
        same_labels=bool(np.array_equal(np.nan_to_num(rc, nan=-1), np.nan_to_num(tc, nan=-1))),
        same_sets=same_sets(rc, tc), same_converged=rconv == tconv, converged=sorted(rconv)[0],
        n_sets=int(np.nanmax(rc)) if np.isfinite(rc).any() else 0,
        s_r=rs, s_t=ts, ds=None if rs == "NA" else abs(float(rs) - (float(ts) if s is None else s)))
    row["agree"] = row["same_labels"] and row["same_converged"] and row["max_dpip"] <= 1e-6 and \
        (row["ds"] is None or row["ds"] <= 1e-6)
    return row


def same_sets(a, b):
    """The same variants carry a set label in both, whatever the numbers."""
    return bool(np.array_equal(np.isnan(a), np.isnan(b)))
