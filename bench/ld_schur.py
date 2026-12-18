"""The LD check of a column that lacks some variants: exact, from an eigendecomposition of its own submatrix as
susie_rss.R does it, against an approximation from one eigendecomposition of the full matrix shared by every column.

With S(s) = (1 - s) R+ + s I for the full matrix's R+ (eigenvalues below 1e-8 set to 0), present variants O and
missing M: log|S_OO| = log|S| + log|(S^-1)_MM| and z' S_OO^-1 z = z' (S^-1)_OO z - b' ((S^-1)_MM)^-1 b, with
b = (S^-1)_MO z. Both are exact for S_OO; the approximation is in using the submatrix of R+ in place of (R_OO)+.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))

import batch  # noqa: E402

from susie_torch.brent import fmin_batch  # noqa: E402
from susie_torch.fit import adjust_z  # noqa: E402
from susie_torch.ldcheck import estimate_s  # noqa: E402

F64 = torch.float64


def full_eigen(X):
    lam, V = torch.linalg.eigh(X.to(F64))
    return torch.where(lam < 1e-8, 0.0, lam), V


def approx_s(lam, V, z, keep):
    """s for one column from the full matrix's eigendecomposition, by the same Brent search as the exact one."""
    miss = torch.as_tensor(np.flatnonzero(~keep), device=V.device)
    zt = torch.as_tensor(np.where(keep, z, 0.0), dtype=F64, device=V.device)
    w = V.mT @ zt
    VM = V.index_select(0, miss)

    def nll(s, idx):
        out = []
        for x in s:
            d = 1.0 / ((1 - x) * lam + x)
            P = (VM * d) @ VM.mT
            b = VM @ (d * w)
            C = torch.linalg.cholesky(P)
            logdet = torch.log((1 - x) * lam + x).sum() + 2 * torch.log(C.diagonal()).sum()
            quad = (w * w * d).sum() - (b * torch.cholesky_solve(b[:, None], C)[:, 0]).sum()
            out.append((0.5 * logdet + 0.5 * quad).item())
        return np.array(out)

    return float(fmin_batch(nll, 0.0, 1.0, 1)[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", default="2000,4000,8000")
    ap.add_argument("--missing", default="0.01,0.05,0.1,0.3")
    ap.add_argument("--flips", default="0,0.005,0.02", help="shares of Z-scores whose sign is flipped, for mismatch")
    ap.add_argument("--work", default=str(ROOT / "bench" / "work"))
    ap.add_argument("--cache")
    ap.add_argument("--gwas2atlas", default=str(ROOT.parent / "gwas2atlas"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()
    args.cache = args.cache or args.work
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    for size in map(int, args.sizes.split(",")):
        name = next(n for n, s in batch.SETS.items() if s.get("window") and s["p"] == size)
        ld = batch.ukbb_ld(batch.SETS[name]["window"], size, args.cache, args.gwas2atlas)
        X = torch.from_numpy(ld).to(device=device, dtype=F64)
        with np.load(ROOT / "validation" / "reference" / "batch-openblas" / name / "inputs.npz") as f:
            z = adjust_z(f["Z"][:, 0], batch.UKBB[0][2])
        start = time.perf_counter()
        lam, V = full_eigen(X)
        shared = time.perf_counter() - start
        rng = np.random.default_rng(size)
        z0 = z
        flips, missing = (list(map(float, x.split(","))) for x in (args.flips, args.missing))
        for flip, share in [(f, m) for f in flips for m in missing]:
            z = z0.copy()
            z[rng.choice(size, int(round(flip * size)), replace=False)] *= -1
            keep = np.ones(size, dtype=bool)
            keep[rng.choice(size, int(round(share * size)), replace=False)] = False
            start = time.perf_counter()
            exact = float(estimate_s(torch.as_tensor(z[:, None], device=device), X, keep[:, None])[0])
            t_exact = time.perf_counter() - start
            start = time.perf_counter()
            approx = approx_s(lam, V, z, keep)
            t_approx = time.perf_counter() - start
            row = {"p": size, "flipped": flip, "missing": share, "s_exact": exact, "s_approx": approx,
                   "abs_diff": abs(exact - approx),
                   "rel_diff": abs(exact - approx) / exact if exact else math.nan, "exact_seconds": t_exact,
                   "approx_seconds": t_approx, "shared_eigh_seconds": shared,
                   "min_eigenvalue": float(torch.linalg.eigvalsh(X)[0]) if size <= 4000 else None}
            print(json.dumps(row), flush=True)
            if args.out:
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
