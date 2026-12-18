import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from .ibss import F64, FitError, ibss
from .ldcheck import estimate_s
from .sets import credible_sets, labels, pip, rsum
from .stages import Stages

SCALED_PRIOR_VARIANCE = 1e-4
MAX_ITER = 100


@dataclass
class Result:
    """What susie_rss.R reports for one region, and the fit behind it."""
    pip: np.ndarray
    cs: np.ndarray
    converged: bool
    s: float | None
    sets: list
    purity: list
    effects: list
    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    V: np.ndarray
    sigma2: float
    elbo: list
    niter: int
    stats: dict = field(default_factory=dict)


def pick_device(device=None):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def adjust_z(z, n):
    """susie_rss.R's z <- z * sqrt((n - 1) / (z^2 + n - 2))."""
    z = np.asarray(z, dtype=np.float64)
    return z * np.sqrt((n - 1) / (z * z + n - 2))


def as_matrix(R, device, dtype):
    X = R if torch.is_tensor(R) else torch.from_numpy(np.asarray(R))
    if X.ndim != 2 or X.shape[0] != X.shape[1]:
        raise ValueError("R must be a square matrix")
    return X.to(device=device, dtype=dtype)


def has_nan(X, rows=1024):
    return any(torch.isnan(X[i:i + rows]).any().item() for i in range(0, X.shape[0], rows))


def fit_suff_stat(z, X, n, L, coverage, prior_weights, estimate_residual_variance, stages):
    """susie_suff_stat as susie_rss.R calls it on z already adjusted, then its credible sets and PIPs."""
    p = z.size
    if n <= 1:
        raise FitError("n must be greater than 1")
    if X.shape[0] != p:
        raise FitError(f"The dimension of XtX ({X.shape[0]} by {X.shape[1]}) does not agree with expected ({p} by {p})")
    Xty = math.sqrt(n - 1) * z
    if np.isinf(Xty).any():
        raise FitError("Input Xty contains infinite values")
    if has_nan(X):
        raise FitError("Input XtX matrix contains NAs")
    Xty[np.isnan(Xty)] = 0.0
    if prior_weights is None:
        prior = np.full(p, 1.0 / p)
    else:
        prior = np.asarray(prior_weights, dtype=np.float64)
        if np.all(prior == 0):
            raise FitError("Prior weight should greater than 0 for at least one variable.")
        prior = prior / rsum(prior)
        if prior.size != p:
            raise FitError("Prior weights must have length p")
    var_y = (n - 1) / (n - 1)
    with stages("fit"):
        out = ibss(X, n - 1, torch.as_tensor(Xty, dtype=F64, device=X.device), n - 1, n, L,
                   torch.as_tensor(prior, dtype=F64, device=X.device), SCALED_PRIOR_VARIANCE * var_y, var_y,
                   estimate_residual_variance, max_iter=MAX_ITER)
        alpha = out["alpha"].cpu().numpy()
        sets = credible_sets(alpha, out["V"], X, n - 1, coverage)
        pips = pip(alpha, out["V"])
    if not out["converged"]:
        warnings.warn(f"IBSS algorithm did not converge in {MAX_ITER} iterations!", stacklevel=2)
    return Result(pip=pips, cs=labels(sets, p), converged=out["converged"], s=None,
                  sets=[s for _, s, _ in sets], purity=[q for _, _, q in sets], effects=[l for l, _, _ in sets],
                  alpha=alpha, mu=out["mu"].cpu().numpy(), mu2=out["mu2"].cpu().numpy(), V=np.array(out["V"]),
                  sigma2=out["sigma2"], elbo=out["elbo"], niter=out["niter"], stats=stages.stats)


def fit(z, R, n, L=10, coverage=0.95, prior_weights=None, estimate_residual_variance=False, check_ld=True,
        device=None, dtype=torch.float64):
    """Fine-map one region as gwas2atlas's susie_rss.R does, on the GPU if there is one.

    z: Z-scores (length m); R: m x m LD correlation matrix, numpy or torch, never modified;
    n: GWAS sample size; L: most causal effects; prior_weights: optional, normalised here.
    Raises FitError where susieR would stop with an error.
    """
    device = pick_device(device)
    stages = Stages(device)
    n = float(n)
    z = adjust_z(z, n)
    with stages("load"):
        X = as_matrix(R, device, dtype)
    s = None
    if check_ld:
        with stages("ld_check"):
            s = estimate_s(torch.as_tensor(z, device=device), X)
    try:
        result = fit_suff_stat(z, X, n, L, coverage, prior_weights, estimate_residual_variance, stages)
    except FitError as e:
        e.s = s
        raise
    result.s = s
    return result
