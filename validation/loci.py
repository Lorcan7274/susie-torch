"""susie-torch against susie_rss.R on real GWAS loci, as gwas2atlas fits them.

prepare: copy a gwas2atlas config so that it writes to RUN/gwas2atlas and runs R through validation/keep_rscript.py.
compare: fit every region keep_rscript.py kept with susie-torch's command line and compare with R's outputs.

    python -m validation.loci prepare --config ptsd.yaml --run $RUN
    KEEP_DIR=$RUN/kept REAL_RSCRIPT=$(command -v Rscript) gwas2atlas $RUN/config.yaml
    python -m validation.loci compare --keep $RUN/kept --device cuda --out loci-ptsd-cuda-float64.jsonl
"""
import argparse
import json
import re
from pathlib import Path

from validation import common
from validation.sim import summary

HERE = Path(__file__).resolve().parent


def prepare(args):
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    cfg["out_dir"] = str(run / "gwas2atlas")
    cfg.setdefault("finemap", {})["rscript"] = str(HERE / "keep_rscript.py")
    cfg["after"] = []
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(run / "config.yaml")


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
    ap.add_argument("action", choices=["prepare", "compare"])
    ap.add_argument("--config", help="prepare: the gwas2atlas YAML file to copy")
    ap.add_argument("--run", help="prepare: the folder for the copy and gwas2atlas's output")
    ap.add_argument("--keep", help="compare: the KEEP_DIR keep_rscript.py wrote")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", help="write one JSON row per region here")
    args = ap.parse_args()
    if args.action == "prepare":
        prepare(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
