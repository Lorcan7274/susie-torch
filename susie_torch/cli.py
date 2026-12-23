import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import torch

from . import __version__, stages as stage_settings
from .fit import VERSIONS, fit_batch, pick_device, single
from .ibss import FitError
from .rformat import format_r
from .stages import Stages

LOGICAL = {"TRUE": True, "true": True, "True": True, "T": True,
           "FALSE": False, "false": False, "False": False, "F": False}


def logical(text):
    if text not in LOGICAL:
        raise argparse.ArgumentTypeError(f"{text!r} is not TRUE or FALSE")
    return LOGICAL[text]


def is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def read_numbers(path):
    """The numbers of a whitespace-separated text file, as R's scan() reads them."""
    with open(path) as fh:
        words = fh.read().split()
    bad = next((w for w in words if w != "NA" and ("_" in w or not is_number(w))), None)
    if bad is not None:
        raise ValueError(f"{path} must hold numbers only, one per line; it holds {bad!r}")
    return np.array([math.nan if w == "NA" else float(w) for w in words], dtype=np.float64)


def read_ld(path, m, device, dtype, chunk_bytes=1 << 26):
    """An m x m float32 file as R's readBin and dim<- lay it out (column-major), read in chunks onto the device."""
    size = os.path.getsize(path)
    if size != 4 * m * m:
        raise ValueError(f"{path} is {size:,} bytes, but {m:,} Z-scores need a float32 matrix of {4 * m * m:,} bytes "
                         f"({m:,} x {m:,} values with no header)")
    A = torch.empty((m, m), dtype=dtype, device=device)
    rows = max(1, chunk_bytes // (4 * m))
    with open(path, "rb") as fh:
        for start in range(0, m, rows):
            k = min(rows, m - start)
            block = np.fromfile(fh, dtype="<f4", count=k * m)
            A[start:start + k] = torch.from_numpy(block.reshape(k, m)).to(device=device, dtype=dtype)
    return A.T


def write_results(prefix, result):
    converged = "TRUE" if result.converged else "FALSE"
    with open(f"{prefix}.susie.tsv", "w") as fh:
        fh.write("pip\tcs\tconverged\n")
        for p, c in zip(result.pip, result.cs):
            fh.write(f"{format_r(p)}\t{'NA' if math.isnan(c) else int(c)}\t{converged}\n")


def parser():
    ap = argparse.ArgumentParser(prog="susie-torch",
                                 description="SuSiE fine-mapping of one region from Z-scores and an LD matrix; writes "
                                             "OUT_PREFIX.susie.tsv and OUT_PREFIX.susie.lambda.txt.")
    ap.add_argument("z_file", help="one Z-score per line; NA for a missing one")
    ap.add_argument("ld_f32", help="the LD correlation matrix as raw float32: p x p values and no header")
    ap.add_argument("n", type=float, help="GWAS sample size")
    ap.add_argument("max_causal", type=lambda x: int(float(x)), help="L, the largest number of effects")
    ap.add_argument("coverage", type=float, help="coverage of each credible set, e.g. 0.95")
    ap.add_argument("out_prefix", help="the two output files are written as OUT_PREFIX plus an extension")
    ap.add_argument("prior_file", help="a file of prior weights, or none")
    ap.add_argument("estimate_residual_variance", type=logical, help="TRUE or FALSE")
    ap.add_argument("check_ld", type=logical, help="TRUE to estimate the LD mismatch s, or FALSE")
    ap.add_argument("--version", action="version", version=f"susie-torch {__version__}")
    ap.add_argument("--scaled-prior-variance", type=float, default=0.2,
                    help="each effect's starting prior variance (default 0.2, as susieR; PolyFun uses 1e-4)")
    ap.add_argument("--xcorr", choices=["cov2cor", "unscaled"], default="cov2cor",
                    help="measure purity on cov2cor(XtX), as susie_rss does (default), or on XtX / (n - 1)")
    ap.add_argument("--device", help="cpu, cuda or cuda:N (default: cuda if available)")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64",
                    help="precision of the LD matrix and its products (default float64)")
    ap.add_argument("--threads", type=int, help="CPU threads for torch")
    ap.add_argument("--stats", help="write each step's time and peak memory here, as JSON")
    ap.add_argument("--susier", choices=VERSIONS, default=VERSIONS[0], help="susieR release to match (default 0.12.35)")
    return ap


def run(args):
    """susie_rss.R's steps in its order; the Result, with each step's time and peak memory in stats."""
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    stage_settings.RESET_HOST_PEAK = bool(args.stats)
    stages = Stages(device)
    with stages("load"):
        z = read_numbers(args.z_file)
        if not z.size:
            raise ValueError(f"{args.z_file} holds no Z-scores")
        prior = None if args.prior_file == "none" else read_numbers(args.prior_file)
        X = read_ld(args.ld_f32, z.size, device, getattr(torch, args.dtype))
    out = fit_batch(z, X, args.n, L=args.max_causal, scaled_prior_variance=args.scaled_prior_variance,
                    prior_weights=None if prior is None else [prior],
                    estimate_residual_variance=args.estimate_residual_variance, coverage=args.coverage,
                    check_ld=args.check_ld, susier=args.susier, xcorr=args.xcorr, device=device, dtype=X.dtype)
    out.stats.pop("load", None)
    out.stats = {**stages.stats, **out.stats}
    out.stats["fit"]["niter"] = int(out.niter[0])
    if args.stats:
        with open(args.stats, "w") as fh:
            json.dump(out.stats, fh)
    if not (args.check_ld and out.error[0] is not None and math.isnan(out.s[0])):
        with open(f"{args.out_prefix}.susie.lambda.txt", "w") as fh:
            fh.write(("NA" if not args.check_ld else format_r(float(out.s[0]), digits=7)) + "\n")
    result = single(out, args.max_causal, args.check_ld, 100)
    write_results(args.out_prefix, result)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    warnings.simplefilter("always")
    try:
        run(args)
    except FitError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError) as e:  # a bad file or argument, not one of SuSiE's own errors
        print(f"susie-torch: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
