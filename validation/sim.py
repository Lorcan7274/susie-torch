"""Simulated regions against susieR: `reference` runs susie_rss.R and keeps its outputs, `compare` runs susie-torch."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import simulate  # noqa: E402


def inputs(case, work, ref_dir=None):
    """The case's input files. Z-scores and prior weights come from the reference when it kept them, since another
    machine's BLAS and maths library can round them differently."""
    z, ld, prior = simulate.region(case["seed"], case["p"], case["n"], case["causal"], duplicates=case["duplicates"],
                                   copies=case["copies"], prior=case["prior"], flips=case["flips"],
                                   broken=case["broken"], nan_z=case["nan_z"], dtype=np.float64)
    ld = simulate.as_float32(ld, case["id"])
    kept = None if ref_dir is None else Path(ref_dir) / "z.txt.gz"
    if kept is not None and kept.exists():
        z = np.loadtxt(kept)
    weights = simulate.kept_prior(case["id"]) if ref_dir is not None and prior is not None else None
    if weights is not None:
        return common.write_inputs(Path(work) / case["id"], z, ld, weights, normalized=True)
    return common.write_inputs(Path(work) / case["id"], z, ld, prior)


def reference(args):
    def one(case):
        work = Path(args.work) / case["id"]
        inputs(case, args.work)
        status = common.run_r(args.rscript, args.script, work, case, Path(args.ref) / case["id"])
        print(case["id"], status["returncode"], f"{status['seconds']:.1f}s", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, select(args)))


def compare(args):
    rows = []
    for case in select(args):
        ref_dir = Path(args.ref) / case["id"]
        r_status = json.loads((ref_dir / "status.json").read_text())
        work = Path(args.work) / case["id"]
        sums = inputs(case, args.work, ref_dir)
        if sums != r_status["inputs"]:
            rows.append({"id": case["id"], "agree": False, "note": "inputs differ from the reference's"})
            continue
        status, prefix, result = common.run_torch(work, case, args.device, args.dtype, args.threads, args.susier,
                                                  args.scaled_prior_variance, args.xcorr)
        row = {"id": case["id"], **{k: case[k] for k in ("p", "L", "causal", "erv", "check_ld", "prior", "duplicates")},
               **common.compare(ref_dir, prefix, status, r_status, None if result is None else result.s)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary(rows)
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def summary(rows):
    both = [r for r in rows if r.get("r_ok") and r.get("t_ok")]
    errors = [r for r in rows if not (r.get("r_ok") and r.get("t_ok"))]
    print(f"cases {len(rows)}; fitted by both {len(both)}; stopped with an error {len(errors)}, "
          f"by both {sum(1 for r in errors if r.get('agree'))}")
    if both:
        print(f"max |PIP difference| {max(r['max_dpip'] for r in both):.3g}; "
              f"labels identical {sum(r['same_labels'] for r in both)}/{len(both)}; "
              f"same members {sum(r['same_sets'] for r in both)}/{len(both)}; "
              f"converged flag identical {sum(r['same_converged'] for r in both)}/{len(both)}; "
              f"max |s difference| {max((r['ds'] for r in both if r['ds'] is not None), default=0):.3g}")
    print(f"all criteria met {sum(bool(r.get('agree')) for r in rows)}/{len(rows)}")


def select(args):
    cases = simulate.cases()
    return [c for c in cases if not args.only or c["id"] in args.only.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["reference", "compare"])
    ap.add_argument("--work", required=True, help="scratch directory for the input files")
    ap.add_argument("--ref", default=str(HERE / "reference" / "sim-refblas"), help="where susieR's outputs are kept")
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--script", help="gwas2atlas/susie_rss.R")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--susier", default="0.12.35", help="the susieR release the reference ran")
    ap.add_argument("--scaled-prior-variance", type=float, default=1e-4,
                    help="the starting prior variance the reference used: susie_rss.R's 1e-4, or susieR's own 0.2")
    ap.add_argument("--xcorr", default="unscaled", help="unscaled for susie_rss.R, cov2cor for susieR's susie_rss")
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--out", help="write one JSON row per case here")
    args = ap.parse_args()
    reference(args) if args.action == "reference" else compare(args)


if __name__ == "__main__":
    main()
