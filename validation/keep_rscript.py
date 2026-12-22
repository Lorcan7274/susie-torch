#!/usr/bin/env python3
"""Stands in for Rscript in a gwas2atlas run, as its finemap.rscript. Each region's input files and susie_rss.R's
outputs are kept in KEEP_DIR/<region>, laid out like validation/reference, and gwas2atlas gets R's own results back.
REAL_RSCRIPT names the Rscript that runs. Meant for narrow loci: every region keeps its LD matrix.
"""
import gzip
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    real = os.environ.get("REAL_RSCRIPT", "Rscript")
    args = sys.argv[1:]
    if len(args) != 10 or not args[0].endswith("susie_rss.R"):
        os.execvp(real, [real, *args])
    script, z, ld, n, L, coverage, prefix, prior, erv, check_ld = args
    keep = Path(os.environ["KEEP_DIR"]) / Path(prefix).name
    shutil.rmtree(keep, ignore_errors=True)
    keep.mkdir(parents=True)
    shutil.copyfile(z, keep / "z.txt")
    try:
        os.link(ld, keep / "ld.f32")  # gwas2atlas deletes its own name for the file once R returns
    except OSError:
        shutil.copyfile(ld, keep / "ld.f32")
    if prior != "none":
        shutil.copyfile(prior, keep / "prior.txt")
    case = {"id": keep.name, "n": n, "L": L, "coverage": coverage, "prior": prior != "none", "erv": erv,
            "check_ld": check_ld}
    start = time.perf_counter()
    done = subprocess.run([real, *args], stderr=subprocess.PIPE, text=True)
    sys.stderr.write(done.stderr)
    status = {"returncode": done.returncode, "seconds": time.perf_counter() - start, "stderr": done.stderr[-4000:],
              "inputs": {name: sha256(keep / name) for name in ("z.txt", "ld.f32", "prior.txt")
                         if (keep / name).exists()}}
    for ext in (".susie.tsv", ".susie.lambda.txt"):
        if os.path.exists(f"{prefix}{ext}"):
            with open(f"{prefix}{ext}", "rb") as fin, gzip.open(keep / f"r{ext}.gz", "wb") as fout:
                shutil.copyfileobj(fin, fout)
    (keep / "case.json").write_text(json.dumps(case))
    (keep / "status.json").write_text(json.dumps(status, indent=1))
    if done.returncode < 0:
        signal.signal(-done.returncode, signal.SIG_DFL)
        os.kill(os.getpid(), -done.returncode)
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
