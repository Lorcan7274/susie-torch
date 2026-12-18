import math
import sys

GOLDEN = (3.0 - math.sqrt(5.0)) * 0.5
SQRT_EPS = math.sqrt(sys.float_info.epsilon)


def fmin(f, ax, bx, tol=SQRT_EPS):
    """R's Brent_fmin as optim(method = "Brent") runs it: reltol as tol, non-finite values as DBL_MAX."""
    def g(x):
        y = f(x)
        return y if math.isfinite(y) else sys.float_info.max

    a, b = ax, bx
    v = w = x = a + GOLDEN * (b - a)
    d = e = 0.0
    fx = fv = fw = g(x)
    tol3 = tol / 3.0
    while True:
        xm = (a + b) * 0.5
        tol1 = SQRT_EPS * abs(x) + tol3
        t2 = tol1 * 2.0
        if abs(x - xm) <= t2 - (b - a) * 0.5:
            return x
        p = q = r = 0.0
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * 0.5 * r) or p <= q * (a - x) or p >= q * (b - x):
            e = b - x if x < xm else a - x
            d = GOLDEN * e
        else:
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1 if x < xm else -tol1
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.0:
            u = x + tol1
        else:
            u = x - tol1
        fu = g(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
