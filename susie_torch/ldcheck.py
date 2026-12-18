import numpy as np
import torch

from .brent import fmin_batch

F64 = torch.float64


def submatrix(X, idx, block_bytes=1 << 26):
    """X[idx, idx], gathered a block of rows at a time so no p_g x p intermediate is built."""
    k = idx.numel()
    out = torch.empty((k, k), dtype=X.dtype, device=X.device)
    rows = max(1, block_bytes // (X.element_size() * X.shape[1]))
    for start in range(0, k, rows):
        out[start:start + rows] = X.index_select(0, idx[start:start + rows]).index_select(1, idx)
    return out


def projections(Z, X):
    """Eigenvalues of X, those below 1e-8 set to 0, and the squared projections of each column of Z."""
    lam, vec = torch.linalg.eigh(X)
    U = vec.mT @ Z.to(vec.dtype)
    del vec
    lam, U = lam.to(F64), U.to(F64)
    return torch.where(lam < 1e-8, 0.0, lam), U * U


def mismatch(lam, U2):
    """estimate_s_rss's null-mle estimate of s for each column, by Brent minimisation on [0, 1]."""
    def nll(s, idx):
        s = torch.as_tensor(s, dtype=F64, device=lam.device)
        t = (1 - s)[None, :] * lam[:, None] + s[None, :]
        a, b = torch.stack((torch.log(t).sum(0), (U2[:, idx] / t).sum(0))).cpu().numpy()
        return 0.5 * a + 0.5 * b

    return fmin_batch(nll, 0.0, 1.0, U2.shape[1])


def estimate_s(Z, X, present=None):
    """The LD mismatch estimate susie_rss.R reports for each column of Z (p x k), on that column's variants.

    Columns that share a mask share one eigendecomposition; a masked one is of the gathered submatrix.
    """
    k = Z.shape[1]
    s = np.empty(k)
    if present is None:
        groups = [(None, np.arange(k))]
    else:
        keys, inverse = np.unique(present.T, axis=0, return_inverse=True)
        groups = [(keys[i], np.flatnonzero(inverse.ravel() == i)) for i in range(len(keys))]
    for keep, cols in groups:
        c = torch.as_tensor(cols, device=Z.device)
        if keep is None or keep.all():
            s[cols] = mismatch(*projections(Z.index_select(1, c), X))
        else:
            idx = torch.as_tensor(np.flatnonzero(keep), device=X.device)
            sub = submatrix(X, idx)
            lam, U2 = projections(Z.index_select(1, c).index_select(0, idx), sub)
            del sub
            s[cols] = mismatch(lam, U2)
    return s
