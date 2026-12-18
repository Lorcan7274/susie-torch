import math
import sys

import numpy as np

GOLDEN = (3.0 - math.sqrt(5.0)) * 0.5
SQRT_EPS = math.sqrt(sys.float_info.epsilon)
DBL_MAX = sys.float_info.max


def fmin_batch(f, lower, upper, size, tol=SQRT_EPS):
    """R's Brent_fmin, as optim(method = "Brent") runs it, for size problems at once.

    f(x, idx) returns the values at x of the problems numbered idx; each problem follows the
    scalar algorithm step for step, so its answer does not depend on the others.
    """
    def g(x, idx):
        y = np.asarray(f(x, idx), dtype=np.float64)
        return np.where(np.isfinite(y), y, DBL_MAX)

    a = np.full(size, lower, dtype=np.float64)
    b = np.full(size, upper, dtype=np.float64)
    x = a + GOLDEN * (b - a)
    v, w = x.copy(), x.copy()
    d, e = np.zeros(size), np.zeros(size)
    fx = g(x, np.arange(size))
    fv, fw = fx.copy(), fx.copy()
    tol3 = tol / 3.0
    live = np.ones(size, dtype=bool)
    while True:
        tol1 = SQRT_EPS * np.abs(x) + tol3
        live &= ~(np.abs(x - (a + b) * 0.5) <= tol1 * 2.0 - (b - a) * 0.5)
        i = np.flatnonzero(live)
        if i.size == 0:
            return x
        A, B, V, W, X, D, E = a[i], b[i], v[i], w[i], x[i], d[i], e[i]
        FX, FV, FW, T1 = fx[i], fv[i], fw[i], tol1[i]
        xm, t2 = (A + B) * 0.5, T1 * 2.0
        fit = np.abs(E) > T1
        r = (X - W) * (FX - FV)
        q = (X - V) * (FX - FW)
        p = (X - V) * q - (X - W) * r
        q = (q - r) * 2.0
        p = np.where(q > 0.0, -p, p)
        q = np.abs(q)
        p, q, r = np.where(fit, p, 0.0), np.where(fit, q, 0.0), np.where(fit, E, 0.0)
        E = np.where(fit, D, E)
        golden = (np.abs(p) >= np.abs(q * 0.5 * r)) | (p <= q * (A - X)) | (p >= q * (B - X))
        step = np.where(X < xm, B - X, A - X)
        with np.errstate(divide="ignore", invalid="ignore"):
            dp = p / q
        u = X + dp
        dp = np.where((u - A < t2) | (B - u < t2), np.where(X < xm, T1, -T1), dp)
        E = np.where(golden, step, E)
        D = np.where(golden, GOLDEN * step, dp)
        u = np.where(np.abs(D) >= T1, X + D, np.where(D > 0.0, X + T1, X - T1))
        fu = g(u, i)
        better, left = fu <= FX, u < X
        a[i] = np.where(better, np.where(left, A, X), np.where(left, u, A))
        b[i] = np.where(better, np.where(left, X, B), np.where(left, B, u))
        to_w = ~better & ((fu <= FW) | (W == X))
        to_v = ~better & ~to_w & ((fu <= FV) | (V == X) | (V == W))
        v[i] = np.where(better | to_w, W, np.where(to_v, u, V))
        fv[i] = np.where(better | to_w, FW, np.where(to_v, fu, FV))
        w[i] = np.where(better, X, np.where(to_w, u, W))
        fw[i] = np.where(better, FX, np.where(to_w, fu, FW))
        x[i] = np.where(better, u, X)
        fx[i] = np.where(better, fu, FX)
        d[i], e[i] = D, E


def fmin(f, lower, upper, tol=SQRT_EPS):
    """fmin_batch for one scalar function."""
    return float(fmin_batch(lambda x, idx: [f(float(x[0]))], lower, upper, 1, tol)[0])
