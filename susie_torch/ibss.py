import math

import numpy as np
import torch

from .brent import fmin_batch

LN_SQRT_2PI = 0.918938533204672741780329736406
F64 = torch.float64
NEGATIVE_SIGMA2 = "Estimating residual variance failed: the estimated value is negative"
PRIOR_TOO_LARGE = ("The estimated prior variance is unreasonably large.\n"
                   "\t     This is usually caused by mismatch between the summary statistics and the LD matrix.\n"
                   "             Please check the input.")


class FitError(RuntimeError):
    """An input on which susieR stops with an error."""


def rlog(x):
    return math.log(x) if x > 0 else -math.inf if x == 0 else math.nan


def rlogs(xs):
    return np.array([rlog(x) for x in xs])


def rexps(xs):
    return np.array([math.exp(x) for x in xs])


def log_dnorm(x, sd):
    """R's dnorm(x, 0, sd, log = TRUE) for finite positive sd."""
    x = (x / sd).abs()
    return -(LN_SQRT_2PI + 0.5 * x * x + torch.log(sd))


class Effects:
    """single_effect_regression_ss for one effect in each of k columns.

    Exactly one of prior (susieR 0.12.35 weighs each Bayes factor by it) and logprior (0.14.2 adds
    log(weight + sqrt(eps)) to each log Bayes factor) is given. Absent variants score -Inf: they weigh
    nothing and never set the maximum, as if they were not there.
    """

    def __init__(self, XtR, d, inv_d, sigma2, prior, logprior, absent):
        self.XtR, self.d, self.prior, self.logprior, self.absent = XtR, d, prior, logprior, absent
        self.betahat = inv_d * XtR
        self.shat2 = sigma2[None, :] / d
        self.zero = torch.isinf(self.shat2)
        self.null = log_dnorm(self.betahat, torch.sqrt(self.shat2))
        self.k = XtR.shape[1]
        self.V = np.zeros(self.k)

    def score(self, V):
        """Each variant's log Bayes factor, its weight up to a constant, and that constant's log."""
        V = torch.as_tensor(V, dtype=F64, device=self.XtR.device)
        lbf = log_dnorm(self.betahat, torch.sqrt(V[None, :] + self.shat2)) - self.null
        lbf = lbf.masked_fill(self.zero, 0.0)
        score = lbf if self.logprior is None else (lbf + self.logprior).masked_fill(self.zero, 0.0)
        if self.absent is not None:
            score = score.masked_fill(self.absent, -math.inf)
        top = score.max(0).values
        w = torch.exp(score - top)
        return lbf, w if self.prior is None else w * self.prior, top

    def loglik(self, V, idx=None):
        """loglik(V) of the columns idx; every column is computed, the others at their last V."""
        if idx is None:
            self.V = np.asarray(V, dtype=np.float64)
        else:
            self.V[idx] = V
        _, w, top = self.score(self.V)
        total, top = torch.stack((w.sum(0), top)).cpu().numpy()
        out = rlogs(total) + top
        return out if idx is None else out[idx]

    def prior_variance(self, V):
        """optimize_prior_variance with method "optim" and check_null_threshold 0, for every column."""
        def neg(lV, idx=None):
            return -self.loglik(rexps(lV), idx)

        lV = fmin_batch(neg, -30.0, 15.0, self.k)
        current = np.array([rlog(v) for v in V])
        lV = np.where(neg(lV) > neg(current), current, lV)
        V = rexps(lV)
        return np.where(self.loglik(np.zeros(self.k)) >= self.loglik(V), 0.0, V)

    def posterior(self, V, sigma2):
        """alpha, mu, mu2, each column's log Bayes factor for the model, and its expected log-likelihood term."""
        lbf, w, top = self.score(V)
        inv_V = torch.as_tensor([math.inf if v == 0 else 1.0 / v for v in V], dtype=F64, device=w.device)
        post_var = 1.0 / (inv_V[None, :] + self.d / sigma2[None, :])
        mu = (1.0 / sigma2)[None, :] * post_var * self.XtR
        mu2 = post_var + mu * mu
        total = w.sum(0)
        alpha = w / total
        b = alpha * mu
        total, top, s1, s2 = torch.stack((total, top, (b * self.XtR).sum(0),
                                          (self.d * (alpha * mu2)).sum(0))).cpu().numpy()
        return alpha, mu, mu2, top + rlogs(total), -2 * s1 + s2


def expected_rss(Xty, yty, d, alpha, mu, mu2, XtXb):
    """get_ER2_ss for each column, each XtX %*% (alpha[l, ] * mu[l, ]) taken from the effect updates."""
    B = alpha * mu
    betabar = B.sum(0)
    xb2, t1, t2, t3 = torch.stack(((B * XtXb).sum((0, 1)), (betabar * Xty).sum(0), (betabar * XtXb.sum(0)).sum(0),
                                   (d[None] * (alpha * mu2)).sum((0, 1)))).cpu().numpy()
    return yty - 2 * t1 + t2 - xb2 + t3


def ibss(X, scale, Xty, yty, n, L, prior, logprior, present, var_y, V0, erv, active, max_iter=100, tol=1e-3,
         check_prior=True):
    """susie_suff_stat's IBSS loop (standardize = FALSE) for G columns, column g with XtX = scale[g] * X.

    Xty: p x G, 0 where a variant is absent; present: p x G bool, or None when every variant is;
    L: each column's effect count, at most its variant count; scale, yty, n, var_y, V0, erv: per column;
    active: the columns to fit. Every effect update is one X @ B over the columns still running.
    """
    dev = Xty.device
    p, G = Xty.shape
    kw = {"dtype": F64, "device": dev}
    n = np.asarray(n, dtype=np.float64)
    scale = torch.as_tensor(scale, **kw)
    d = X.diagonal().to(F64)[:, None] * scale[None, :]
    inv_d = 1.0 / d
    absent = None if present is None else ~present
    z = (inv_d * Xty / torch.sqrt(torch.as_tensor(var_y, **kw)[None, :] / d)).abs()
    zm = z.masked_fill(torch.isnan(z) if absent is None else torch.isnan(z) | absent, -math.inf).max(0).values
    zm = zm.cpu().numpy()

    Lmax = int(L.max())
    count = torch.full((G,), float(p), **kw) if present is None else present.sum(0).to(F64)
    start = (1.0 / count)[None, :].expand(p, G)
    if present is not None:
        start = torch.where(present, start, 0.0)
    alpha = start[None].repeat(Lmax, 1, 1)
    mu, mu2, XtXb = (torch.zeros((Lmax, p, G), **kw) for _ in range(3))
    XtXr = torch.zeros((p, G), **kw)
    V = np.tile(np.asarray(V0, dtype=np.float64), (Lmax, 1))
    KL, lbf = np.full((Lmax, G), math.nan), np.full((Lmax, G), math.nan)
    sigma2 = np.array(var_y, dtype=np.float64)
    elbo, previous = [[] for _ in range(G)], np.full(G, -math.inf)
    niter, converged, error = np.zeros(G, dtype=int), np.zeros(G, dtype=bool), [None] * G
    active = np.array(active, dtype=bool)

    for it in range(1, max_iter + 1):
        act = np.flatnonzero(active)
        if act.size == 0:
            break
        niter[act] = it
        for l in range(Lmax):
            cols = act[L[act] > l]
            if cols.size == 0:
                continue
            every = cols.size == G
            c = torch.as_tensor(cols, device=dev)

            def take(t):
                return t if t is None or every else t.index_select(t.dim() - 1, c)

            XtXr_c = take(XtXr) - take(XtXb[l])
            XtR = take(Xty) - XtXr_c
            s2 = torch.as_tensor(sigma2[cols], **kw)
            effect = Effects(XtR, take(d), take(inv_d), s2, take(prior), take(logprior), take(absent))
            V[l, cols] = effect.prior_variance(V[l, cols])
            a, m, m2, lbf[l, cols], loglik_term = effect.posterior(V[l, cols], s2)
            KL[l, cols] = -lbf[l, cols] + (-0.5 / sigma2[cols]) * loglik_term
            new = (X @ (a * m).to(X.dtype)).to(F64) * take(scale)[None, :]
            for t, value in ((alpha[l], a), (mu[l], m), (mu2[l], m2), (XtXb[l], new), (XtXr, XtXr_c + new)):
                if every:
                    t.copy_(value)
                else:
                    t.index_copy_(1, c, value)

        if check_prior:
            for g in act:
                if (V[:L[g], g] > 100 * (zm[g] * zm[g])).any():
                    error[g], active[g] = PRIOR_TOO_LARGE, False
        act = np.flatnonzero(active)
        if act.size == 0:
            break
        c = torch.as_tensor(act, device=dev)
        er2 = expected_rss(Xty.index_select(1, c), np.asarray(yty)[act], d.index_select(1, c),
                           *(t.index_select(2, c) for t in (alpha, mu, mu2, XtXb)))
        for j, g in enumerate(act):
            objective = (-n[g] / 2) * math.log(2 * math.pi * sigma2[g]) - (1 / (2 * sigma2[g])) * er2[j] \
                - math.fsum(KL[:L[g], g])
            if math.isinf(objective):
                error[g], active[g] = "The objective becomes infinite. Please check the input.", False
            elif math.isnan(objective):
                error[g], active[g] = "missing value where TRUE/FALSE needed", False
            else:
                elbo[g].append(objective)
                if objective - previous[g] < tol:
                    converged[g], active[g] = True, False
                    continue
                previous[g] = objective
                if erv[g]:
                    estimate = (1 / n[g]) * er2[j]
                    if estimate < 0:
                        error[g], active[g] = NEGATIVE_SIGMA2, False
                    else:
                        sigma2[g] = estimate

    return {"alpha": alpha, "mu": mu, "mu2": mu2, "V": V, "KL": KL, "lbf": lbf, "sigma2": sigma2, "elbo": elbo,
            "niter": niter, "converged": converged, "error": error}
