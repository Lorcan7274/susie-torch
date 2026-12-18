import torch

from .brent import fmin


def projections(z, X):
    """Eigenvalues of X, those below 1e-8 set to 0, and the squared projections of z on its eigenvectors."""
    lam, vec = torch.linalg.eigh(X)
    u = vec.mT @ z.to(vec.dtype)
    del vec
    lam, u = lam.to(torch.float64), u.to(torch.float64)
    return torch.where(lam < 1e-8, 0.0, lam), u * u


def mismatch(lam, u2):
    """estimate_s_rss's null-mle estimate of s by Brent minimisation on [0, 1]."""
    def nll(s):
        t = (1 - s) * lam + s
        a, b = torch.stack((torch.log(t).sum(), (u2 / t).sum())).tolist()
        return 0.5 * a + 0.5 * b

    return fmin(nll, 0.0, 1.0)


def estimate_s(z, X):
    """The LD mismatch estimate susie_rss.R reports, as estimate_s_rss gives it."""
    return mismatch(*projections(z, X))
