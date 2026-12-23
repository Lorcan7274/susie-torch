import math
import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from .ibss import F64, FitError, ibss
from .ldcheck import MODES, estimate_s, has_nan
from .sets import XCORR, credible_sets, labels, pip, rsum
from .stages import Stages

SQRT_EPS = math.sqrt(sys.float_info.epsilon)
VERSIONS = ("0.12.35", "0.14.2")
MASKED_NAN = "R has missing values among variants this column leaves out; remove them from R instead"
EIGEN_NAN = "infinite or missing values in 'x'"


@dataclass
class Result:
    """One region's fit: PIPs, credible-set numbers, convergence and LD mismatch, and the model behind them."""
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
    lbf: np.ndarray
    sigma2: float
    elbo: list
    niter: int
    stats: dict = field(default_factory=dict)


@dataclass
class BatchResult:
    """G fits on one LD matrix: column g of each array, or entry g of each list, is column g's fit.

    pip and cs are NaN for variants a column leaves out and for every variant of a column whose fit
    stopped with error[g]; s is NaN where the LD check was off or found missing values in R; alpha, mu
    and mu2 are L x p x G, and V and lbf, each effect's prior variance and log Bayes factor, L x G.
    """
    pip: np.ndarray
    cs: np.ndarray
    converged: np.ndarray
    s: np.ndarray
    error: list
    sets: list
    purity: list
    effects: list
    alpha: np.ndarray
    mu: np.ndarray
    mu2: np.ndarray
    V: np.ndarray
    lbf: np.ndarray
    sigma2: np.ndarray
    elbo: list
    niter: np.ndarray
    stats: dict = field(default_factory=dict)


def pick_device(device=None):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def adjust_z(z, n):
    """susie_rss.R's z <- z * sqrt((n - 1) / (z^2 + n - 2))."""
    z = np.asarray(z, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return z * np.sqrt((n - 1) / (z * z + n - 2))


def as_matrix(R, device, dtype):
    """R on the device in dtype, copied only when it is not there already; R itself is never modified."""
    X = R if torch.is_tensor(R) else torch.from_numpy(np.asarray(R))
    if X.ndim != 2 or X.shape[0] != X.shape[1]:
        raise ValueError("R must be a square matrix")
    return X.to(device=device, dtype=dtype)


def nan_in_columns(X, present, rows=1024):
    """Whether each column's own block of X holds a NaN."""
    keep = present.to(X.dtype)
    count = torch.zeros(present.shape[1], dtype=F64, device=X.device)
    for i in range(0, X.shape[0], rows):
        block = torch.isnan(X[i:i + rows]).to(X.dtype)
        count += ((block @ keep) * keep[i:i + rows]).sum(0).to(F64)
    return (count > 0).cpu().numpy()


def per_column(x, G, name):
    a = np.asarray(x)
    if a.ndim == 0:
        return np.full(G, a.item())
    if a.shape != (G,):
        raise ValueError(f"{name} must be one value or one per column")
    return a


def prior_columns(prior_weights, p, G):
    if prior_weights is None:
        return [None] * G
    if isinstance(prior_weights, (list, tuple)) and any(w is None or np.ndim(w) == 1 for w in prior_weights):
        if len(prior_weights) != G:
            raise ValueError("prior_weights must hold one entry per column")
        out = [None if w is None else np.asarray(w, dtype=np.float64) for w in prior_weights]
    else:
        a = np.asarray(prior_weights, dtype=np.float64)
        out = [a] * G if a.ndim == 1 else [a[:, g] for g in range(G)] if a.shape == (p, G) else None
        if out is None:
            raise ValueError("prior_weights must be a vector of length p or a p x G matrix")
    if any(w is not None and w.shape != (p,) for w in out):
        raise ValueError("Prior weights must have length p")
    return out


def mask_columns(mask, p, G):
    if mask is None:
        return None
    m = np.asarray(mask, dtype=bool)
    if m.ndim == 1:
        m = np.repeat(m[:, None], G, axis=1)
    if m.shape != (p, G):
        raise ValueError("mask must have length p or be p x G")
    return None if m.all() else m


def fit_batch(Z, R, n, L=10, scaled_prior_variance=0.2, prior_weights=None, estimate_residual_variance=False,
              coverage=0.95, min_abs_corr=0.5, max_iter=100, tol=1e-3, check_ld=True, mask=None, susier="0.12.35",
              ld_check_mode="exact", xcorr="cov2cor", device=None, dtype=torch.float64):
    """Fine-map G regions that share one LD matrix, each as fit does one.

    Z: p x G Z-scores; R: p x p LD correlations, numpy or torch, never modified; n, L, coverage,
    estimate_residual_variance and check_ld: one value or one per column; prior_weights: None, one
    vector, a p x G matrix or a list of G vectors or Nones; mask: p x G (or length p) booleans, False
    where a column lacks a variant, which is then fitted as if it were not in R at all. susier picks
    the release to match: "0.12.35" or "0.14.2", which weighs priors as log(weight + sqrt(eps)).
    ld_check_mode "exact" computes a masked column's s from its own submatrix, as estimate_s_rss would;
    "approx" computes it from one eigendecomposition of the full R shared by all columns. That is the same
    where R is positive definite, and moved s by up to 2e-4 on UK Biobank LD, which is not; it changes s only.
    xcorr "cov2cor" measures a set's purity on cov2cor(XtX), as susie_rss does; "unscaled" measures it on
    XtX / (n - 1), as a script that calls susie_get_cs itself does, which can number tied sets in another order.
    A column on which susieR would stop gets its message in error and NaN results; nothing is raised.
    """
    if susier not in VERSIONS:
        raise ValueError(f"susier must be one of {', '.join(VERSIONS)}")
    if ld_check_mode not in MODES:
        raise ValueError(f"ld_check_mode must be one of {', '.join(MODES)}")
    if xcorr not in XCORR:
        raise ValueError(f"xcorr must be one of {', '.join(XCORR)}")
    device = pick_device(device)
    stages = Stages(device)
    Z = np.asarray(Z, dtype=np.float64)
    Z = Z[:, None] if Z.ndim == 1 else Z
    p, G = Z.shape
    n = per_column(n, G, "n").astype(np.float64)
    L = per_column(L, G, "L").astype(int)
    coverage = per_column(coverage, G, "coverage").astype(np.float64)
    erv = per_column(estimate_residual_variance, G, "estimate_residual_variance").astype(bool)
    check_ld = per_column(check_ld, G, "check_ld").astype(bool)
    priors = prior_columns(prior_weights, p, G)
    present = mask_columns(mask, p, G)
    keep = np.ones((p, G), dtype=bool) if present is None else present

    with stages("load"):
        X = as_matrix(R, device, dtype)
        if X.shape[0] != p:
            raise ValueError(f"R is {X.shape[0]} x {X.shape[1]} but Z has {p} rows")
    Z = adjust_z(Z, n[None, :])
    s = np.full(G, math.nan)
    if check_ld.any():
        with stages("ld_check"):
            cols = np.flatnonzero(check_ld)
            s[cols] = estimate_s(torch.as_tensor(np.nan_to_num(Z[:, cols], nan=0.0), device=device), X,
                                 None if present is None else present[:, cols], mode=ld_check_mode)

    with stages("fit"):
        error = [None] * G
        with np.errstate(invalid="ignore"):
            Xty = np.sqrt(n - 1)[None, :] * Z
        nan = has_nan(X)
        if nan:
            own_nan = np.ones(G, dtype=bool) if present is None else \
                nan_in_columns(X, torch.as_tensor(present, device=device))
        prior = np.zeros((p, G))
        for g in range(G):
            here = keep[:, g]
            if not here.any():
                error[g] = "The column has no variants"
            elif nan and own_nan[g] and check_ld[g]:
                error[g], s[g] = EIGEN_NAN, math.nan
            elif n[g] <= 1:
                error[g], s[g] = "n must be greater than 1", math.nan
            elif np.isinf(Xty[here, g]).any():
                error[g] = "Input Xty contains infinite values"
            elif nan and own_nan[g]:
                error[g] = "Input XtX matrix contains NAs"
            elif nan:
                error[g] = MASKED_NAN
            elif priors[g] is None:
                prior[here, g] = 1.0 / here.sum()
            elif not ((priors[g][here] != 0) & ~np.isnan(priors[g][here])).any():
                error[g] = "missing value where TRUE/FALSE needed" if np.isnan(priors[g][here]).any() else \
                    "Prior weight should greater than 0 for at least one variable."
            else:
                prior[here, g] = priors[g][here] / rsum(priors[g][here])
        Xty[~keep | np.isnan(Xty)] = 0.0
        ok = np.flatnonzero([e is None for e in error])
        Lg = np.minimum(L, keep.sum(0))
        out = None
        if ok.size:
            kw = {"dtype": F64, "device": device}
            sub = None if present is None else torch.as_tensor(present[:, ok], device=device)
            weights = torch.as_tensor(prior[:, ok], **kw)
            logprior = None
            if susier == "0.14.2":
                weights, logprior = None, torch.log(weights + SQRT_EPS)
            var_y = (n[ok] - 1) / (n[ok] - 1)
            out = ibss(X, n[ok] - 1, torch.as_tensor(Xty[:, ok], **kw), n[ok] - 1, n[ok], Lg[ok], weights, logprior,
                       sub, var_y, scaled_prior_variance * var_y, erv[ok], np.ones(ok.size, dtype=bool),
                       max_iter=max_iter, tol=tol)
            for j, g in enumerate(ok):
                error[g] = out["error"][j]
        start = time.perf_counter()
        result = collect(out, ok, error, X, keep, Lg, n, coverage, min_abs_corr, int(L.max()), p, G, xcorr)
        sets_seconds = time.perf_counter() - start
    stages.stats["fit"]["sets_seconds"] = sets_seconds
    result.s = s
    result.stats = stages.stats
    return result


def collect(out, ok, error, X, keep, Lg, n, coverage, min_abs_corr, Lmax, p, G, xcorr):
    """Every column's PIPs and credible sets, in a BatchResult; NaN where a variant or a fit is missing."""
    nan = math.nan
    res = BatchResult(pip=np.full((p, G), nan), cs=np.full((p, G), nan), converged=np.zeros(G, dtype=bool),
                      s=None, error=error, sets=[[] for _ in range(G)], purity=[[] for _ in range(G)],
                      effects=[[] for _ in range(G)], alpha=np.full((Lmax, p, G), nan), mu=np.full((Lmax, p, G), nan),
                      mu2=np.full((Lmax, p, G), nan), V=np.full((Lmax, G), nan), lbf=np.full((Lmax, G), nan),
                      sigma2=np.full(G, nan),
                      elbo=[[] for _ in range(G)], niter=np.zeros(G, dtype=int))
    if out is None:
        return res
    alpha, mu, mu2 = (out[k].cpu().numpy() for k in ("alpha", "mu", "mu2"))
    for j, g in enumerate(ok):
        res.niter[g], res.elbo[g] = out["niter"][j], out["elbo"][j]
        if error[g] is not None:
            continue
        idx, Lj = np.flatnonzero(keep[:, g]), Lg[g]
        a, V = alpha[:Lj, idx, j], out["V"][:Lj, j]
        sets = credible_sets(a, V, X, n[g] - 1, coverage[g], index=idx, min_abs_corr_threshold=min_abs_corr,
                             xcorr=xcorr)
        res.pip[idx, g] = pip(a, V)
        res.cs[:, g] = labels(sets, p)
        res.converged[g], res.sigma2[g] = out["converged"][j], out["sigma2"][j]
        res.sets[g], res.purity[g], res.effects[g] = [v for _, v, _ in sets], [q for _, _, q in sets], \
            [l for l, _, _ in sets]
        res.V[:Lj, g], res.lbf[:Lj, g] = V, out["lbf"][:Lj, j]
        for full, part in ((res.alpha, alpha), (res.mu, mu), (res.mu2, mu2)):
            full[:Lj, idx, g] = part[:Lj, idx, j]
    return res


def fit(z, R, n, L=10, scaled_prior_variance=0.2, prior_weights=None, estimate_residual_variance=False,
        coverage=0.95, min_abs_corr=0.5, max_iter=100, tol=1e-3, check_ld=True, susier="0.12.35",
        xcorr="cov2cor", device=None, dtype=torch.float64):
    """Fine-map one region as susieR's susie_rss(z, R, n) does, and estimate the LD mismatch as its estimate_s_rss.

    z: Z-scores (length p); R: p x p LD correlations with a unit diagonal, numpy or torch, never modified; n: GWAS
    sample size. The defaults are susie_rss's, except that a credible set's purity is the smallest absolute
    correlation over all its pairs of variants, where susieR samples 100 variants of a larger set. A missing
    Z-score counts as 0. Raises FitError where susieR stops with an error, and warns where it
    warns that IBSS did not converge. fit_batch is this for many regions at once.
    """
    z = np.asarray(z, dtype=np.float64).ravel()
    out = fit_batch(z[:, None], R, n, L=L, scaled_prior_variance=scaled_prior_variance,
                    prior_weights=None if prior_weights is None else [prior_weights],
                    estimate_residual_variance=estimate_residual_variance, coverage=coverage,
                    min_abs_corr=min_abs_corr, max_iter=max_iter, tol=tol, check_ld=check_ld, susier=susier,
                    xcorr=xcorr, device=device, dtype=dtype)
    return single(out, L, check_ld, max_iter)


def single(out, L, check_ld, max_iter):
    """The one column of a fit_batch result as a Result, raising or warning as susieR would."""
    s = float(out.s[0]) if check_ld and not math.isnan(out.s[0]) else None
    if out.error[0] is not None:
        e = FitError(out.error[0])
        e.s = s
        raise e
    if not out.converged[0]:
        warnings.warn(f"IBSS algorithm did not converge in {max_iter} iterations!", stacklevel=3)
    Lj = min(L, out.pip.shape[0])
    return Result(pip=out.pip[:, 0], cs=out.cs[:, 0], converged=bool(out.converged[0]), s=s, sets=out.sets[0],
                  purity=out.purity[0], effects=out.effects[0], alpha=out.alpha[:Lj, :, 0], mu=out.mu[:Lj, :, 0],
                  mu2=out.mu2[:Lj, :, 0], V=out.V[:Lj, 0], lbf=out.lbf[:Lj, 0], sigma2=float(out.sigma2[0]),
                  elbo=out.elbo[0],
                  niter=int(out.niter[0]), stats=out.stats)
