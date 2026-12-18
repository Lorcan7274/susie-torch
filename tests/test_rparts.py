import math

import numpy as np
import pytest

from susie_torch.brent import fmin
from susie_torch.rformat import format_r
from susie_torch.sets import in_cs, labels, pip

# printed by R 4.4.3: format(x, digits = 15) and format(x)
FORMATS = [
    (0.5, "0.5", "0.5"), (1e-04, "1e-04", "1e-04"), (6.103515625e-05, "6.103515625e-05", "6.103516e-05"),
    (0.123456789, "0.123456789", "0.1234568"), (0.0, "0", "0"), (1.0, "1", "1"),
    (0.00012345678, "0.00012345678", "0.0001234568"), (1 - 1e-12, "0.999999999999", "1"),
    (123456.7891234567, "123456.789123457", "123456.8"), (1 / 3, "0.333333333333333", "0.3333333"),
    (2 / 3 * 1e-5, "6.66666666666667e-06", "6.666667e-06"), (0.1 + 0.2, "0.3", "0.3"),
    (0.000123456789012345678, "0.000123456789012346", "0.0001234568"), (99999.99999999999, "1e+05", "1e+05"),
    (1e-300, "1e-300", "1e-300"), (0.999999999999999, "0.999999999999999", "1"), (2.5e-16, "2.5e-16", "2.5e-16"),
    (123456789012345678, "123456789012345680", "1.234568e+17"),
]


@pytest.mark.parametrize("x,fifteen,seven", FORMATS)
def test_format_matches_r(x, fifteen, seven):
    assert format_r(x) == fifteen
    assert format_r(x, digits=7) == seven


@pytest.mark.parametrize("f,lower,upper,expected", [
    (lambda x: (x - 0.3) ** 2 + math.sin(5 * x), -2, 3, -0.2682947474561958),
    (lambda x: -math.log(x) + x * x, 0, 5, 0.70710678892002432),
    (lambda x: abs(x - 2.5), -30, 15, 2.499999999021278),
])
def test_brent_matches_r_optim(f, lower, upper, expected):
    assert fmin(f, lower, upper) == expected


def test_brent_treats_non_finite_as_largest_value():
    assert 0.5 < fmin(lambda x: math.inf if x < 0.5 else (x - 0.7) ** 2, 0, 1) < 0.8


def test_in_cs_keeps_tied_variants_in_index_order():
    x = np.array([0.1, 0.3, 0.3, 0.2, 0.3, 0.1]) / 1.3
    assert in_cs(x, 0.4).tolist() == [1, 2]
    assert in_cs(x, 0.5).tolist() == [1, 2, 4]
    assert in_cs(x, 0.95).tolist() == [0, 1, 2, 3, 4, 5]


def test_in_cs_takes_at_least_one_variant():
    assert in_cs(np.array([0.99, 0.01]), 0.5).tolist() == [0]


def test_pip_skips_effects_with_zero_prior_variance():
    alpha = np.array([[0.5, 0.5], [0.9, 0.1]])
    assert np.allclose(pip(alpha, [0.0, 1.0]), [0.9, 0.1])
    assert np.allclose(pip(alpha, [1.0, 1.0]), [0.95, 0.55])
    assert pip(alpha, [0.0, 1e-10]).tolist() == [0.0, 0.0]


def test_labels_give_a_shared_variant_to_the_first_set():
    sets = [(3, np.array([1, 2])), (0, np.array([2, 4]))]
    out = labels(sets, 5)
    assert np.isnan(out[[0, 3]]).all()
    assert out[[1, 2, 4]].tolist() == [1, 1, 2]
