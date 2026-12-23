import math

import numpy as np
import torch


def rsum(x):
    """R's sum(): a running sum in long double, rounded once."""
    return float(np.cumsum(x, dtype=np.longdouble)[-1])


def pip(alpha, V, prior_tol=1e-9):
    """susie_get_pip with its defaults."""
    keep = np.flatnonzero(np.asarray(V) > prior_tol)
    if keep.size == 0:
        return np.zeros(alpha.shape[1])
    prod = np.ones(alpha.shape[1], dtype=np.longdouble)
    for row in 1.0 - alpha[keep]:
        prod *= row
    return 1.0 - prod.astype(np.float64)


def in_cs(x, coverage):
    """The variants in_CS_x puts in one effect's set, in ascending order."""
    order = np.argsort(-x, kind="stable")
    total = np.cumsum(x[order], dtype=np.longdouble).astype(np.float64)
    return np.sort(order[:min(int((total < coverage).sum()) + 1, x.size)])


XCORR = ("cov2cor", "unscaled")


def min_abs_corr(X, scale, pos, xcorr="cov2cor", block_bytes=1 << 25):
    """get_purity's minimum over every pair of the variants pos. Xcorr is cov2cor(scale * X), as susie_rss forms
    it, or for "unscaled" (scale * X) / scale; the two differ in the last bit, which orders sets tied in purity."""
    if pos.size == 1:
        return 1.0
    idx = torch.as_tensor(pos, device=X.device)
    if xcorr == "cov2cor":
        diagonal = X.diagonal().index_select(0, idx).to(torch.float64).cpu().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = torch.as_tensor(1.0 / np.sqrt(diagonal * scale), device=X.device)
    cols = torch.arange(pos.size, device=X.device)
    rows = max(1, block_bytes // (8 * pos.size))
    low = math.inf
    for start in range(0, pos.size - 1, rows):
        block = X.index_select(0, idx[start:start + rows]).index_select(1, idx).to(torch.float64)
        if xcorr == "cov2cor":
            block = (inverse[start:start + rows, None] * (block * scale) * inverse[None, :]).abs()
        else:
            block = (block * scale / scale).abs()
        upper = cols[None, :] > torch.arange(start, start + block.shape[0], device=X.device)[:, None]
        value = block[upper].min().item()
        if math.isnan(value):
            return value
        low = min(low, value)
    return low


def credible_sets(alpha, V, X, scale, coverage, index=None, min_abs_corr_threshold=0.5, xcorr="cov2cor"):
    """susie_get_cs with Xcorr given, dedup on and purity over all pairs: (effect, variants, purity) in susieR's order.

    alpha holds only the variants a column has; index maps them to rows of X.
    """
    sets = [in_cs(row, coverage) for row in alpha]
    if index is not None:
        sets = [index[s] for s in sets]
    seen, keep = set(), []
    for l, s in enumerate(sets):
        key = s.tobytes()
        if V[l] > 1e-9 and key not in seen:
            keep.append(l)
        seen.add(key)
    pure = []
    for l in keep:
        purity = min_abs_corr(X, scale, sets[l], xcorr)
        if purity >= min_abs_corr_threshold:
            pure.append((l, sets[l], purity))
    return sorted(pure, key=lambda t: -t[2])


def labels(sets, p):
    """Each variant's set number, 1-based, NaN outside every set; a variant in two keeps the first."""
    out = np.full(p, np.nan)
    for i in reversed(range(len(sets))):
        out[sets[i][1]] = i + 1
    return out
