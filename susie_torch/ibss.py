import math

import torch

from .brent import fmin

LN_SQRT_2PI = 0.918938533204672741780329736406
F64 = torch.float64
PRIOR_TOO_LARGE = ("The estimated prior variance is unreasonably large.\n"
                   "\t     This is usually caused by mismatch between the summary statistics and the LD matrix.\n"
                   "             Please check the input.")


class FitError(RuntimeError):
    """An input on which susieR stops with an error."""


def rlog(x):
    return math.log(x) if x > 0 else -math.inf if x == 0 else math.nan


def log_dnorm(x, sd):
    """R's dnorm(x, 0, sd, log = TRUE) for finite positive sd."""
    x = (x / sd).abs()
    return -(LN_SQRT_2PI + 0.5 * x * x + torch.log(sd))


class SingleEffect:
    """single_effect_regression_ss on one vector of residual X'y."""

    def __init__(self, XtR, d, inv_d, sigma2, prior):
        self.XtR, self.d, self.prior = XtR, d, prior
        self.betahat = inv_d * XtR
        self.shat2 = sigma2 / d
        self.infinite = torch.isinf(self.shat2)
        self.null = log_dnorm(self.betahat, torch.sqrt(self.shat2))

    def lbf(self, V):
        lbf = log_dnorm(self.betahat, torch.sqrt(V + self.shat2)) - self.null
        return lbf.masked_fill(self.infinite, 0.0)

    def loglik(self, V):
        lbf = self.lbf(V)
        top = lbf.max()
        total, top = torch.stack(((torch.exp(lbf - top) * self.prior).sum(), top)).tolist()
        return rlog(total) + top

    def prior_variance(self, V):
        """optimize_prior_variance with method "optim" and check_null_threshold 0."""
        def neg(lV):
            return -self.loglik(math.exp(lV))

        lV = fmin(neg, -30.0, 15.0)
        current = math.log(V) if V > 0 else -math.inf
        if neg(lV) > neg(current):
            lV = current
        V = math.exp(lV)
        return 0.0 if self.loglik(0.0) >= self.loglik(V) else V

    def posterior(self, V, sigma2):
        lbf = self.lbf(V)
        top = lbf.max()
        w = torch.exp(lbf - top) * self.prior
        total = w.sum()
        alpha = w / total
        post_var = 1.0 / ((math.inf if V == 0 else 1.0 / V) + self.d / sigma2)
        mu = (1.0 / sigma2) * post_var * self.XtR
        total, top = torch.stack((total, top)).tolist()
        return alpha, mu, post_var + mu * mu, lbf, top + rlog(total)


def expected_rss(Xty, yty, d, alpha, mu, mu2, XtXb):
    """get_ER2_ss, with each XtX %*% (alpha[l, ] * mu[l, ]) taken from the effect updates."""
    B = alpha * mu
    betabar = B.sum(0)
    xb2, t1, t2, t3 = torch.stack(((B * XtXb).sum(), (betabar * Xty).sum(),
                                   (betabar * XtXb.sum(0)).sum(), (d * (alpha * mu2)).sum())).tolist()
    return yty - 2 * t1 + t2 - xb2 + t3


def ibss(X, scale, Xty, yty, n, L, prior, V, sigma2, estimate_residual_variance,
         max_iter=100, tol=1e-3, check_prior=True):
    """susie_suff_stat's IBSS loop on XtX = scale * X with standardize = FALSE and the other defaults."""
    def xtx(b):
        return torch.mv(X, b.to(X.dtype)).to(F64) * scale

    p = Xty.numel()
    L = min(L, p)
    d = X.diagonal().to(F64) * scale
    inv_d = 1.0 / d
    shat = torch.sqrt(sigma2 / d)
    z = inv_d * Xty / shat
    z = z[~torch.isnan(z)]
    zm = z.abs().max().item() if z.numel() else -math.inf

    kw = {"dtype": F64, "device": Xty.device}
    alpha = torch.full((L, p), 1.0 / p, **kw)
    mu, mu2, XtXb = (torch.zeros((L, p), **kw) for _ in range(3))
    lbf_variable = torch.full((L, p), math.nan, **kw)
    XtXr = torch.zeros(p, **kw)
    V = [V] * L
    KL, lbf, elbo = [math.nan] * L, [math.nan] * L, []
    converged, previous = False, -math.inf

    for niter in range(1, max_iter + 1):
        for l in range(L):
            XtXr = XtXr - XtXb[l]
            XtR = Xty - XtXr
            effect = SingleEffect(XtR, d, inv_d, sigma2, prior)
            V[l] = effect.prior_variance(V[l])
            alpha[l], mu[l], mu2[l], lbf_variable[l], lbf[l] = effect.posterior(V[l], sigma2)
            b = alpha[l] * mu[l]
            s1, s2 = torch.stack(((b * XtR).sum(), (d * (alpha[l] * mu2[l])).sum())).tolist()
            KL[l] = -lbf[l] + (-0.5 / sigma2) * (-2 * s1 + s2)
            XtXb[l] = xtx(b)
            XtXr = XtXr + XtXb[l]
        if check_prior and any(v > 100 * (zm * zm) for v in V):
            raise FitError(PRIOR_TOO_LARGE)
        er2 = expected_rss(Xty, yty, d, alpha, mu, mu2, XtXb)
        objective = (-n / 2) * math.log(2 * math.pi * sigma2) - (1 / (2 * sigma2)) * er2 - math.fsum(KL)
        if math.isinf(objective):
            raise FitError("The objective becomes infinite. Please check the input.")
        if math.isnan(objective):
            raise FitError("missing value where TRUE/FALSE needed")
        elbo.append(objective)
        if objective - previous < tol:
            converged = True
            break
        previous = objective
        if estimate_residual_variance:
            sigma2 = (1 / n) * er2
            if sigma2 < 0:
                raise FitError("Estimating residual variance failed: the estimated value is negative")

    return {"alpha": alpha, "mu": mu, "mu2": mu2, "lbf_variable": lbf_variable, "V": V, "KL": KL,
            "lbf": lbf, "sigma2": sigma2, "elbo": elbo, "niter": niter, "converged": converged}
