"""susie-torch against susie_rss.R on real GWAS loci, as gwas2atlas fits them.

prepare: copy a gwas2atlas config so that it writes to RUN/gwas2atlas and runs R through validation/keep_rscript.py;
    relative paths in it are read from --data, and a relative loci.file from RUN.
pick: write that loci.file, COUNT loci spread from the strongest to the weakest signal, and RUN/windows.txt, the UK
    Biobank LD windows they need.
compare: fit every region keep_rscript.py kept with susie-torch's command line and compare with R's outputs.

    python -m validation.loci prepare --config validation/loci/ad.yaml --data $DATA --run $RUN
    python -m validation.loci pick --run $RUN
    KEEP_DIR=$RUN/kept REAL_RSCRIPT=$(command -v Rscript) gwas2atlas $RUN/config.yaml
    python -m validation.loci compare --keep $RUN/kept --device cuda --out loci-ad-cuda-float64.jsonl
"""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from validation import common
from validation.sim import summary

HERE = Path(__file__).resolve().parent


def prepare(args):
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    data = Path(args.data or Path(args.config).parent).resolve()
    s, f, c = cfg.setdefault("sumstats", {}), cfg.setdefault("finemap", {}), cfg.get("loci") or {}
    for block, key, folder in ((s, "path", data), (s, "chain", data), (cfg, "output_chain", data),
                               (f, "ld_dir", data), (c, "file", run)):
        if block.get(key) and not Path(block[key]).is_absolute():
            block[key] = str(folder / block[key])
    cfg["out_dir"] = str(run / "gwas2atlas")
    f["rscript"] = str(HERE / "keep_rscript.py")
    cfg["after"] = []
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(run / "config.yaml")


def leads(df, z_min):
    """The variant with the largest |z| in each run of genome-wide significant variants less than 1 Mb apart."""
    hits = df[df.z.abs() >= z_min].sort_values(["chrom", "pos"])
    cluster = ((hits.chrom != hits.chrom.shift()) | (hits.pos.diff() > 1_000_000)).cumsum()
    return hits.loc[hits.z.abs().groupby(cluster).idxmax()].sort_values("z", key=abs, ascending=False)


def pick(args):
    import yaml
    from gwas2atlas import ld, loci, run as g2a
    from scipy.stats import norm

    run = Path(args.run).resolve()
    cfg = g2a.settle(yaml.safe_load((run / "config.yaml").read_text()))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df, _ = g2a.stage_sumstats(cfg, out, g2a.study_metadata(cfg, out) if g2a.from_catalog(cfg) else None)
    df = loci.drop_regions(df, loci.LONG_RANGE_LD_HG19)
    rows = []
    for lead in leads(df, norm.isf(5e-8 / 2)).itertuples():
        half = args.half_width
        if ((df.chrom == lead.chrom) & df.pos.between(lead.pos - half, lead.pos + half)).sum() > 10_000:
            half = 400_000
        region = SimpleNamespace(chrom=lead.chrom, start=max(1, lead.pos - half), end=lead.pos + half)
        if not loci.overlaps(region, loci.LONG_RANGE_LD_HG19) and ld.ukb_window(region.start, region.end):
            rows.append((f"chr{lead.chrom}_{lead.pos}", region.chrom, region.start, region.end))
    chosen = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, min(args.count, len(rows))).round().astype(int))]
    table = Path(cfg["loci"]["file"])
    table.write_text("locus_id\tchrom\tstart\tend\n" + "".join("\t".join(map(str, r)) + "\n" for r in chosen))
    windows = sorted({"chr{}_{}_{}".format(c, *ld.ukb_window(s, e)) for _, c, s, e in chosen})
    (run / "windows.txt").write_text("".join(w + "\n" for w in windows))
    print(f"{len(chosen)} of {len(rows)} loci -> {table}; {len(windows)} LD windows -> {run / 'windows.txt'}")


def natural(path):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def compare(args):
    rows = []
    for work in sorted((d for d in Path(args.keep).iterdir() if (d / "status.json").exists()), key=natural):
        case = json.loads((work / "case.json").read_text())
        r_status = json.loads((work / "status.json").read_text())
        sums = {name: common.sha256(work / name) for name in common.INPUTS if (work / name).exists()}
        if sums != r_status["inputs"]:
            rows.append({"id": case["id"], "agree": False, "note": "inputs differ from the ones R read"})
            continue
        status, prefix, result = common.run_torch(work, case, args.device, args.dtype, args.threads)
        row = {"id": case["id"], "L": int(case["L"]), "erv": case["erv"] == "TRUE",
               "check_ld": case["check_ld"] == "TRUE", "prior": case["prior"],
               **common.compare(work, prefix, status, r_status, None if result is None else result.s)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary(rows)
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["prepare", "pick", "compare"])
    ap.add_argument("--config", help="prepare: the gwas2atlas YAML file to copy")
    ap.add_argument("--data", help="prepare: where the config's relative paths are (default: the config's folder)")
    ap.add_argument("--run", help="prepare, pick: the folder for the copy and gwas2atlas's output")
    ap.add_argument("--count", type=int, default=20, help="pick: how many loci")
    ap.add_argument("--half-width", type=int, default=500_000, help="pick: bases each side of the lead variant")
    ap.add_argument("--keep", help="compare: the KEEP_DIR keep_rscript.py wrote")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", help="write one JSON row per region here")
    args = ap.parse_args()
    {"prepare": prepare, "pick": pick, "compare": compare}[args.action](args)


if __name__ == "__main__":
    main()
