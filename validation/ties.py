"""Records the float32 LD values of the simulated regions and batch sets that lie within 1e-13 of a float32 rounding
tie, so that a machine whose BLAS rounds float64 products differently rebuilds the references' LD exactly.

Run it only where the rebuilt LD already matches every reference checksum; sim.py and batch.py apply what it writes.
"""
import hashlib
import json
import sys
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


def main():
    out = {}
    for key, R, sha in regions():
        if hashlib.sha256(R.astype(np.float32).tobytes()).hexdigest() != sha:
            raise SystemExit(f"{key}: this machine's LD differs from the reference's, so its ties cannot be recorded")
        out[f"{key}__idx"], out[f"{key}__val"] = simulate.near_ties(R)
    np.savez_compressed(simulate.TIES, **out)
    print(f"{len(out) // 2} regions, {sum(v.size for k, v in out.items() if k.endswith('__idx'))} entries")


if __name__ == "__main__":
    main()
