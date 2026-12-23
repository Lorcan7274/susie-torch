"""Columns that share one LD matrix against susieR: `reference` runs susie_rss.R on each column's own variants,
`compare` fits every column of a set at once with fit_batch on the full matrix and its masks."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import simulate  # noqa: E402

from susie_torch import fit_batch  # noqa: E402

SETS = {
    "sim-a": dict(source="sim", seed=501, p=1000, G=12, duplicates=20),
    "sim-b": dict(source="sim", seed=502, p=2000, G=6),
    "sim-c": dict(source="sim", seed=503, p=300, G=32, duplicates=10),
    "ukbb-2k": dict(source="ukbb", window="chr11_60000001_63000001", seed=601, p=2000, G=4),
    "ukbb-4k": dict(source="ukbb", window="chr2_100000001_103000001", seed=602, p=4000, G=4),
    "ukbb-8k": dict(source="ukbb", window="chr1_1_3000001", seed=603, p=8000, G=4),
    "ukbb-12k": dict(source="ukbb", window="chr19_44000001_47000001", seed=604, p=12000, G=4),
    "ukbb-16k": dict(source="ukbb", window="chr22_42000001_45000001", seed=605, p=16000, G=4),
}
UKBB = [  # missing share, causal, n, L, erv, prior, check_ld, coverage
    (0.0, 2, 200000, 10, False, None, True, 0.95),
    (0.1, 3, 50000, 10, True, "gamma", False, 0.95),
    (0.3, 1, 500000, 5, False, None, True, 0.99),
    (0.05, 0, 20000, 10, False, "sparse", False, 0.9),
]


def ld_sha(ld):
    return hashlib.sha256(np.ascontiguousarray(ld, dtype=np.float32).tobytes()).hexdigest()


def ukbb_ld(window, p, cache, gwas2atlas):
    """A contiguous block of p variants from the middle of a UK Biobank window, as gwas2atlas's align_to_ukb
    gives it; the window's files are deleted once the block is read, the block is kept in cache."""
    path = Path(cache) / f"{window}_{p}.npy"
    if path.exists():
        return np.load(path)
    sys.path.insert(0, str(gwas2atlas))
    import pandas as pd
    from gwas2atlas import ld as g2a

    prefix = Path(cache) / window
    for ext in (".npz", ".gz"):
        if not g2a.download(f"{g2a.UKB_LD_URL}/{window}{ext}", Path(f"{prefix}{ext}")):
            raise SystemExit(f"{window}{ext} is not on the server")
    try:
        panel, npz = g2a.read_ukb_window(str(prefix))
        unique = panel[~panel.pos.duplicated(keep=False)].index.to_numpy()
        start = (unique.size - p) // 2
        block = panel.loc[unique[start:start + p]]
        locus = pd.DataFrame({"chrom": block.chrom, "pos": block.pos, "ref": block.a2, "alt": block.a1, "z": 0.0})
        out, r = g2a.align_to_ukb(locus, panel, npz)
    finally:
        for ext in (".npz", ".gz"):
            if os.path.exists(f"{prefix}{ext}"):
                os.remove(f"{prefix}{ext}")
    if len(out) != p:
        raise SystemExit(f"{window}: {len(out)} of {p} variants matched")
    r = r.astype(np.float32)
    np.save(path, r)
    return r


def load_ld(name, args):
    spec = SETS[name]
    if spec["source"] == "sim":
        R = simulate.region(spec["seed"], spec["p"], 50000, 0, duplicates=spec.get("duplicates", 0),
                            dtype=np.float64)[1]
        return simulate.as_float32(R, name)
    return ukbb_ld(spec["window"], spec["p"], args.cache, args.gwas2atlas)


def columns(spec, ld):
    """Z-scores drawn from the LD, a mask, and settings for each column; NaN wherever a column lacks a variant."""
    rng = np.random.default_rng(spec["seed"])
    p, G = spec["p"], spec["G"]
    R = torch.from_numpy(ld).to(torch.float64)
    lam, root = torch.linalg.eigh(R)
    root = root.mul_(lam.clamp(min=0).sqrt()).numpy()
    if spec["source"] == "ukbb":
        rows = UKBB
    else:
        rows = [(float(rng.choice([0, 0, 0.05, 0.1, 0.3])), int(rng.choice([0, 1, 2, 3, 5])),
                 int(rng.choice([5000, 50000, 200000])), int(rng.choice([1, 5, 10, 10, 20])), bool(rng.uniform() < 0.3),
                 rng.choice([None, None, "gamma", "sparse"]), bool(rng.uniform() < 0.8),
                 float(rng.choice([0.9, 0.95, 0.99]))) for _ in range(G)]
    Z, mask, prior = np.empty((p, G)), np.ones((p, G), dtype=bool), np.full((p, G), np.nan)
    keys = ("missing", "causal", "n", "L", "erv", "prior", "check_ld", "coverage")
    settings = [dict(zip(keys, row)) for row in rows]
    for g, c in enumerate(settings):
        mask[rng.choice(p, int(round(c["missing"] * p)), replace=False), g] = False
        beta = np.zeros(p)
        hit = rng.choice(np.flatnonzero(mask[:, g]), c["causal"], replace=False)
        beta[hit] = rng.choice([-1, 1], hit.size) * rng.uniform(3, 10, hit.size) / math.sqrt(c["n"])
        Z[:, g] = math.sqrt(c["n"]) * (R @ torch.from_numpy(beta)).numpy() + root @ rng.standard_normal(p)
        if c["prior"] == "gamma":
            prior[:, g] = rng.gamma(0.5, size=p)
        elif c["prior"] == "sparse":
            prior[:, g] = rng.gamma(0.5, size=p) * (rng.uniform(size=p) > 1 / 3)
    Z[~mask] = np.nan
    prior[~mask] = np.nan
    return Z, mask, prior, settings


def case(c, g):
    return {"id": f"c{g:02d}", "n": c["n"], "L": c["L"], "coverage": c["coverage"], "prior": c["prior"],
            "erv": c["erv"], "check_ld": c["check_ld"]}


def reference(args):
    for name in select(args):
        spec, ref = SETS[name], Path(args.ref) / name
        ld = load_ld(name, args)
        Z, mask, prior, settings = columns(spec, ld)
        ref.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ref / "inputs.npz", Z=Z, mask=mask, prior=prior)
        (ref / "inputs.json").write_text(json.dumps({"ld_sha256": ld_sha(ld), "settings": settings}, indent=1))
        for g, c in enumerate(settings):
            idx = np.flatnonzero(mask[:, g])
            work = Path(args.work) / name / f"c{g:02d}"
            common.write_inputs(work, Z[idx, g], ld[np.ix_(idx, idx)], None if c["prior"] is None else prior[idx, g])
            status = common.run_r(args.rscript, args.script, work, case(c, g), ref / f"c{g:02d}", threads=args.threads)
            print(name, g, idx.size, status["returncode"], f"{status['seconds']:.1f}s", flush=True)


def compare(args):
    rows = []
    for name in select(args):
        ref = Path(args.ref) / name
        meta = json.loads((ref / "inputs.json").read_text())
        ld = load_ld(name, args)
        if ld_sha(ld) != meta["ld_sha256"]:
            rows.append({"set": name, "agree": False, "note": "LD differs from the reference's"})
            continue
        with np.load(ref / "inputs.npz") as f:
            Z, mask, prior = f["Z"], f["mask"], f["prior"]
        settings = meta["settings"]
        get = lambda k: np.array([c[k] for c in settings])  # noqa: E731
        out = fit_batch(Z, ld, get("n"), L=get("L"), scaled_prior_variance=1e-4, xcorr="unscaled",
                        estimate_residual_variance=get("erv"), coverage=get("coverage"),
                        check_ld=get("check_ld"), mask=mask, susier=args.susier, ld_check_mode=args.ld_check_mode,
                        device=args.device,
                        dtype=getattr(torch, args.dtype),
                        prior_weights=[None if c["prior"] is None else prior[:, g] for g, c in enumerate(settings)])
        for g, c in enumerate(settings):
            idx = np.flatnonzero(mask[:, g])
            row = {"set": name, "column": g, "p": int(idx.size), **{k: c[k] for k in ("causal", "L", "erv", "prior")},
                   **one(ref / f"c{g:02d}", out, g, idx, c)}
            rows.append(row)
            print(json.dumps(row), flush=True)
        print(name, "fit_batch stages", json.dumps(out.stats), flush=True)
    summary(rows)
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def one(ref, out, g, idx, c):
    """How column g of a fit_batch result differs from susie_rss.R on that column's own variants."""
    status = json.loads((ref / "status.json").read_text())
    row = {"r_ok": status["returncode"] == 0, "t_ok": out.error[g] is None}
    lam = ref / "r.susie.lambda.txt.gz"
    s_r = common.read_text(lam) if lam.exists() else None
    ds = None if s_r in (None, "NA") else float(abs(float(s_r) - out.s[g]))
    if not (row["r_ok"] and row["t_ok"]):
        same = not row["r_ok"] and not row["t_ok"] and \
            " ".join(out.error[g].split()) in " ".join(status["stderr"].split())
        return {**row, "same_error": same, "ds": ds, "agree": same and (ds is None or ds <= 1e-6),
                "note": out.error[g] or status["stderr"][-200:]}
    rp, rc, rconv = common.read_tsv(ref / "r.susie.tsv.gz")
    tp, tc = out.pip[idx, g], out.cs[idx, g]
    row.update(max_dpip=float(np.abs(rp - tp).max()),
               same_labels=bool(np.array_equal(np.nan_to_num(rc, nan=-1), np.nan_to_num(tc, nan=-1))),
               same_converged=rconv == {"TRUE" if out.converged[g] else "FALSE"},
               n_sets=int(np.nanmax(rc)) if np.isfinite(rc).any() else 0, ds=ds,
               absent_nan=bool(np.isnan(np.delete(out.pip[:, g], idx)).all()))
    row["agree"] = row["same_labels"] and row["same_converged"] and row["max_dpip"] <= 1e-6 and row["absent_nan"] \
        and (ds is None or ds <= 1e-6)
    return row


def summary(rows):
    both = [r for r in rows if r.get("r_ok") and r.get("t_ok")]
    print(f"columns {len(rows)}; fitted by both {len(both)}; stopped with the same error "
          f"{sum(1 for r in rows if r.get('same_error'))}")
    if both:
        print(f"max |PIP difference| {max(r['max_dpip'] for r in both):.3g}; labels identical "
              f"{sum(r['same_labels'] for r in both)}/{len(both)}; converged flag identical "
              f"{sum(r['same_converged'] for r in both)}/{len(both)}; max |s difference| "
              f"{max((r['ds'] for r in both if r['ds'] is not None), default=0):.3g}")
    print(f"all criteria met {sum(bool(r.get('agree')) for r in rows)}/{len(rows)}")


def select(args):
    return [n for n in SETS if not args.only or n in args.only.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["reference", "compare"])
    ap.add_argument("--work", required=True, help="scratch directory for the R input files")
    ap.add_argument("--cache", help="where UK Biobank blocks are kept (default: --work)")
    ap.add_argument("--gwas2atlas", default=os.environ.get("GWAS2ATLAS", str(HERE.parents[1] / "gwas2atlas")),
                    help="a gwas2atlas checkout, for its UK Biobank loader")
    ap.add_argument("--ref", default=str(HERE / "reference" / "batch-openblas"))
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--script", default=str(HERE / "susie_rss.R"))
    ap.add_argument("--threads", type=int, default=1, help="BLAS threads for R")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--susier", default="0.12.35")
    ap.add_argument("--ld-check-mode", default="exact", choices=["exact", "approx"])
    ap.add_argument("--torch-threads", type=int)
    ap.add_argument("--only", help="comma-separated set names")
    ap.add_argument("--out", help="write one JSON row per column here")
    args = ap.parse_args()
    args.cache = args.cache or args.work
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    reference(args) if args.action == "reference" else compare(args)


if __name__ == "__main__":
    main()
