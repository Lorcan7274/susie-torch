import math

import numpy as np
import torch

from .brent import fmin_batch

F64 = torch.float64
MODES = ("exact", "approx")


def has_nan(X, rows=1024):
    return any(torch.isnan(X[i:i + rows]).any().item() for i in range(0, X.shape[0], rows))


def submatrix(X, idx, block_bytes=1 << 26):
    """X[idx, idx], gathered a block of rows at a time so no p_g x p intermediate is built."""
    k = idx.numel()
    out = torch.empty((k, k), dtype=X.dtype, device=X.device)
    rows = max(1, block_bytes // (X.element_size() * X.shape[1]))
    for start in range(0, k, rows):
        out[start:start + rows] = X.index_select(0, idx[start:start + rows]).index_select(1, idx)
    return out


def eigen(X):
    """Eigenvalues of X in float64, those below 1e-8 set to 0, and its eigenvectors; all NaN if X holds a NaN,
    which LAPACK passes through but CUDA's solver stops on."""
    if has_nan(X):
        return torch.full((X.shape[0],), math.nan, dtype=F64, device=X.device), torch.full_like(X, math.nan)
    lam, vec = torch.linalg.eigh(X)
    lam = lam.to(F64)
    return torch.where(lam < 1e-8, 0.0, lam), vec


def squares(vec, Z):
    U = (vec.mT @ Z.to(vec.dtype)).to(F64)
    return U * U


def projections(Z, X):
    """Eigenvalues of X, those below 1e-8 set to 0, and the squared projections of each column of Z."""
    lam, vec = eigen(X)
    return lam, squares(vec, Z)


def mismatch(lam, U2):
    """estimate_s_rss's null-mle estimate of s for each column, by Brent minimisation on [0, 1]."""
    def nll(s, idx):
        s = torch.as_tensor(s, dtype=F64, device=lam.device)
        t = (1 - s)[None, :] * lam[:, None] + s[None, :]
        a, b = torch.stack((torch.log(t).sum(0), (U2[:, idx] / t).sum(0))).cpu().numpy()
        return 0.5 * a + 0.5 * b

    return fmin_batch(nll, 0.0, 1.0, U2.shape[1])


def shared_mismatch(lam, vec, Z, keep):
    """The approximate s of columns of Z that lack the variants where keep is False, from the full matrix's
    eigendecomposition: the exact one's objective with (R+)_OO, R+ of the full matrix, in place of (R_OO)+.

    With S = (1 - s) R+ + s I, missing M and present O: log|S_OO| = log|S| + log|(S^-1)_MM| and
    z' S_OO^-1 z = z' (S^-1)_OO z - b' ((S^-1)_MM)^-1 b, with b = (S^-1)_MO z.
    """
    held = torch.as_tensor(keep, device=vec.device)
    VM = vec.index_select(0, torch.as_tensor(np.flatnonzero(~keep), device=vec.device)).to(F64)
    W = (vec.mT @ Z.masked_fill(~held[:, None], 0.0).to(vec.dtype)).to(F64)

    def nll(s, idx):
        out = np.empty(len(idx))
        for j, (x, i) in enumerate(zip(s, idx)):
            t = (1 - float(x)) * lam + float(x)
            d = 1.0 / t
            C, info = torch.linalg.cholesky_ex((VM * d) @ VM.mT)
            if info.item():
                out[j] = math.inf
                continue
            w = W[:, i]
            b = VM @ (d * w)
            quad = (w * w * d).sum() - (b * torch.cholesky_solve(b[:, None], C)[:, 0]).sum()
            out[j] = (0.5 * (torch.log(t).sum() + 2 * torch.log(C.diagonal()).sum()) + 0.5 * quad).item()
        return out

    return fmin_batch(nll, 0.0, 1.0, Z.shape[1])


def estimate_s(Z, X, present=None, mode="exact"):
    """The LD mismatch estimate susie_rss.R reports for each column of Z (p x k), on that column's variants.

    Columns that share a mask share one eigendecomposition; for "exact", a masked one is of the gathered
    submatrix, as susie_rss.R would compute it; for "approx", every column uses the full matrix's.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    k = Z.shape[1]
    s = np.empty(k)
    if present is None:
        groups = [(None, np.arange(k))]
    else:
        keys, inverse = np.unique(present.T, axis=0, return_inverse=True)
        groups = [(keys[i], np.flatnonzero(inverse.ravel() == i)) for i in range(len(keys))]
    full = None
    if mode == "approx" and any(keep is not None and 0 < keep.sum() < keep.size for keep, _ in groups) \
            and not has_nan(X):
        full = eigen(X)
    for keep, cols in groups:
        c = torch.as_tensor(cols, device=Z.device)
        if keep is None or keep.all():
            lam, U2 = projections(Z.index_select(1, c), X) if full is None else \
                (full[0], squares(full[1], Z.index_select(1, c)))
            s[cols] = mismatch(lam, U2)
        elif full is not None and keep.any():
            s[cols] = shared_mismatch(*full, Z.index_select(1, c), keep)
        else:
            idx = torch.as_tensor(np.flatnonzero(keep), device=X.device)
            sub = submatrix(X, idx)
            lam, U2 = projections(Z.index_select(1, c).index_select(0, idx), sub)
            del sub
            s[cols] = mismatch(lam, U2)
    return s
