"""Records the parts of the simulated inputs that another machine can compute differently: the float32 LD values of
the simulated regions and batch sets that lie within 1e-13 of a float32 rounding tie, where another BLAS's last-bit
differences could round them the other way, and the prior weights, scaled to sum to 1, whose draws and sums go through
the maths library. sim.py and batch.py apply them, so the references' inputs are rebuilt exactly.

Run it only where the rebuilt inputs already match every reference checksum.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import batch  # noqa: E402
import simulate  # noqa: E402


def regions():
    """Each simulated LD in float64, with the checksum of the float32 LD its reference ran on."""
    for case in simulate.cases():
        status = json.loads((HERE / "reference" / "sim-refblas" / case["id"] / "status.json").read_text())
        R = simulate.region(case["seed"], case["p"], case["n"], case["causal"], duplicates=case["duplicates"],
                            copies=case["copies"], prior=case["prior"], flips=case["flips"], broken=case["broken"],
                            nan_z=case["nan_z"], dtype=np.float64)[1]
        yield case["id"], R, status["inputs"]["ld.f32"]
    for name, spec in batch.SETS.items():
        if spec["source"] == "sim":
            meta = json.loads((HERE / "reference" / "batch-openblas" / name / "inputs.json").read_text())
            R = simulate.region(spec["seed"], spec["p"], 50000, 0, duplicates=spec.get("duplicates", 0),
                                dtype=np.float64)[1]
            yield name, R, meta["ld_sha256"]


def priors():
    """Each simulated region's prior weights, scaled to sum to 1, checked against its reference's prior file."""
    out = {}
    for case in simulate.cases():
        if case["prior"] is None:
            continue
        status = json.loads((HERE / "reference" / "sim-refblas" / case["id"] / "status.json").read_text())
        w = simulate.region(case["seed"], case["p"], case["n"], case["causal"], duplicates=case["duplicates"],
                            copies=case["copies"], prior=case["prior"], flips=case["flips"], broken=case["broken"],
                            nan_z=case["nan_z"])[2]
        with np.errstate(invalid="ignore"):
            w = w / np.sum(w)
        with tempfile.NamedTemporaryFile(suffix=".txt") as fh:
            np.savetxt(fh.name, w)
            if hashlib.sha256(Path(fh.name).read_bytes()).hexdigest() != status["inputs"]["prior.txt"]:
                raise SystemExit(f"{case['id']}: this machine's prior weights differ from the reference's")
        out[case["id"]] = w
    return out


def main():
    weights = priors()
    np.savez_compressed(simulate.PRIORS, **weights)
    print(f"{len(weights)} prior weight vectors")
    out = {}
    for key, R, sha in regions():
        if hashlib.sha256(R.astype(np.float32).tobytes()).hexdigest() != sha:
            raise SystemExit(f"{key}: this machine's LD differs from the reference's, so its ties cannot be recorded")
        out[f"{key}__idx"], out[f"{key}__val"] = simulate.near_ties(R)
    np.savez_compressed(simulate.TIES, **out)
    print(f"{len(out) // 2} regions, {sum(v.size for k, v in out.items() if k.endswith('__idx'))} entries")


if __name__ == "__main__":
    main()
