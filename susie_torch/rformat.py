import math

KP_MAX = 27


def format_r(x, digits=15):
    """One number as R's formatReal writes it alone: write.table uses digits 15, format() 7."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0:
        return "0"
    neg = int(x < 0)
    r = abs(x)
    mantissa, exponent = f"{r:.{digits - 1}e}".split("e")
    nsig = len(mantissa.replace(".", "").rstrip("0")) or 1
    kpower = int(exponent)
    rgt = min(max(digits - kpower, 0), KP_MAX)
    widens = 0 < kpower <= KP_MAX and r < 10.0 ** kpower - 0.5 / 10.0 ** rgt
    left = kpower + 1 - widens
    right = max(nsig - left, 0)
    width_f = neg + max(left, 1) + right + (right != 0)
    e = 2 if left > 100 or left <= -99 else 1
    width_e = neg + (nsig > 1) + (nsig - 1) + 4 + e
    return f"{x:.{right}f}" if width_f <= width_e else f"{x:.{nsig - 1}e}"
