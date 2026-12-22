from functools import cache
from pathlib import Path

import numpy as np

TIES = Path(__file__).resolve().parent / "reference" / "sim-ld-ties.npz"
PRIORS = Path(__file__).resolve().parent / "reference" / "sim-priors.npz"


def region(seed, p, n, causal, n_ref=1000, block=20, duplicates=0, copies=3, prior=None, flips=0, broken=None,
           nan_z=0, dtype=np.float32):
    """Z-scores and float32 LD for a simulated region; duplicates groups of copies variants are perfectly correlated.

    prior: None, "gamma" (all positive), "sparse" (a third of the weights zero) or "zero" (all zero);
    broken: None, "nonpsd" (a 3-variant block no genotypes could give) or "nan_ld" (one missing pair);
    nan_z: how many Z-scores are missing.
    """
    rng = np.random.default_rng(seed)
    unique = p - duplicates * (copies - 1)
    load = rng.uniform(0.3, 0.97, unique)
    latent = rng.standard_normal((n_ref, -(-unique // block)))
    G = latent[:, np.arange(unique) // block] * load + rng.standard_normal((n_ref, unique)) * np.sqrt(1 - load**2)
    G = (G - G.mean(0)) / G.std(0)
    R = G.T @ G / n_ref
    R = (R + R.T) / 2
    np.fill_diagonal(R, 1.0)
    beta = np.zeros(unique)
    hit = rng.choice(unique, causal, replace=False)
    beta[hit] = rng.choice([-1, 1], causal) * rng.uniform(3, 12, causal) / np.sqrt(n)
    z = np.sqrt(n) * R @ beta + G.T @ rng.standard_normal(n_ref) / np.sqrt(n_ref)
    order = np.arange(unique)
    if duplicates:
        extra = np.repeat(rng.choice(unique, duplicates, replace=False), copies - 1)
        order = np.sort(np.concatenate([order, extra]), kind="stable")
    R, z = R[np.ix_(order, order)], z[order]
    if flips:
        z[rng.choice(p, flips, replace=False)] *= -1
    if broken == "nonpsd":
        R[:3, :] = R[:, :3] = 0.0
        R[:3, :3] = [[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]]
        z[:3] = [5, -5, 5]
    elif broken == "nan_ld":
        R[3, 7] = R[7, 3] = np.nan
    if nan_z:
        z[rng.choice(p, nan_z, replace=False)] = np.nan
    weights = None
    if prior == "zero":
        weights = np.zeros(p)
    elif prior == "gamma":
        weights = rng.gamma(0.5, size=p)
    elif prior == "sparse":
        weights = rng.gamma(0.5, size=p) * (rng.uniform(size=p) > 1 / 3)
    return z, R.astype(dtype), weights


def near_ties(R, tol=1e-13):
    """Flat indices and float32 values of the entries of R within tol of a float32 rounding tie, where another
    BLAS's last-bit differences in R could round them the other way."""
    f = R.astype(np.float32)
    mid = [(f.astype(np.float64) + np.nextafter(f, np.float32(d)).astype(np.float64)) / 2 for d in (np.inf, -np.inf)]
    with np.errstate(invalid="ignore"):
        idx = np.flatnonzero(np.minimum(np.abs(R - mid[0]), np.abs(R - mid[1])) < tol)
    return idx.astype(np.uint32), f.ravel()[idx]


@cache
def ties():
    return dict(np.load(TIES)) if TIES.exists() else {}


@cache
def kept_priors():
    return dict(np.load(PRIORS)) if PRIORS.exists() else {}


def kept_prior(key):
    """The prior weights, scaled to sum to 1, that the reference for key ran with (see validation/ties.py)."""
    return kept_priors().get(key)


def as_float32(R, key):
    """R in float32, with the near-tie entries recorded for key (see validation/ties.py) as the references have them."""
    f = R.astype(np.float32)
    if f"{key}__idx" in ties():
        f.ravel()[ties()[f"{key}__idx"]] = ties()[f"{key}__val"]
    return f


def cases():
    """The simulated validation grid: a fixed set of edge cases, then 120 drawn at random."""
    fixed = [
        dict(p=50, n=50000, causal=0, L=10),
        dict(p=300, n=50000, causal=0, L=10, erv=True),
        dict(p=300, n=50000, causal=1, L=1),
        dict(p=300, n=50000, causal=1, L=10, erv=True),
        dict(p=500, n=500000, causal=5, L=5),
        dict(p=500, n=500000, causal=8, L=20, erv=True),
        dict(p=8, n=50000, causal=2, L=10),
        dict(p=400, n=500, causal=2, L=10),
        dict(p=400, n=50000, causal=2, L=10, duplicates=40, copies=2),
        dict(p=400, n=50000, causal=3, L=10, duplicates=10, copies=20),
        dict(p=600, n=50000, causal=3, L=10, duplicates=30, copies=5, erv=True, prior="gamma"),
        dict(p=400, n=50000, causal=3, L=10, prior="sparse"),
        dict(p=400, n=50000, causal=3, L=10, flips=20),
        dict(p=400, n=500000, causal=4, L=10, flips=60),
        dict(p=1000, n=50000, causal=3, L=10, coverage=0.99),
        dict(p=1000, n=50000, causal=3, L=10, coverage=0.5, check_ld=False),
    ]
    rng = np.random.default_rng(2026)
    drawn = []
    for _ in range(120):
        p = int(rng.choice([20, 100, 300, 600, 1000, 2000]))
        drawn.append(dict(
            p=p, n=int(rng.choice([1000, 10000, 50000, 200000, 500000])),
            causal=int(rng.choice([0, 1, 1, 2, 3, 5, 8])), L=int(rng.choice([1, 2, 5, 10, 10, 20])),
            erv=bool(rng.uniform() < 0.4), prior=rng.choice([None, None, "gamma", "sparse"]),
            check_ld=bool(rng.uniform() < 0.8), coverage=float(rng.choice([0.9, 0.95, 0.95, 0.99])),
            duplicates=int(rng.choice([0, 0, 0, p // 20])), copies=int(rng.choice([2, 3, 10])),
            flips=int(rng.choice([0, 0, 0, 0, p // 50]))))
    errors = [
        dict(p=100, n=50000, causal=1, L=10, broken="nonpsd", erv=True),
        dict(p=100, n=50000, causal=1, L=10, broken="nonpsd"),
        dict(p=100, n=50000, causal=1, L=10, prior="zero"),
        dict(p=100, n=1, causal=1, L=10),
        dict(p=300, n=50000, causal=2, L=10, nan_z=5),
        dict(p=300, n=50000, causal=2, L=10, nan_z=5, check_ld=False),
        dict(p=100, n=50000, causal=1, L=10, broken="nan_ld", check_ld=False),
    ]
    out = []
    for i, c in enumerate(fixed + drawn + errors):
        c = {"seed": 1000 + i, "erv": False, "check_ld": True, "coverage": 0.95, "prior": None,
             "duplicates": 0, "copies": 3, "flips": 0, "broken": None, "nan_z": 0, **c}
        c["copies"] = min(c["copies"], max(2, c["p"] // max(c["duplicates"], 1)))
        out.append({"id": f"sim{i:03d}", **c})
    return out
