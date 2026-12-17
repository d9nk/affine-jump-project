from __future__ import annotations

import numpy as np
import pytest

from affinejump.inference import break_test, hac_mean_test, holm, sign_test, sup_f


def test_hac_without_lags_is_the_usual_t_test():
    x = np.random.default_rng(0).normal(0.3, 1.0, 200)
    result = hac_mean_test(x, lags=0)
    assert result["t"] == pytest.approx(x.mean() / (x.std() / np.sqrt(200)))


def test_hac_widens_the_error_of_a_persistent_series():
    rng, x = np.random.default_rng(1), np.zeros(500)
    for i in range(1, 500):
        x[i] = 0.7 * x[i - 1] + rng.normal()
    assert hac_mean_test(x, 4)["std_error"] > 1.5 * hac_mean_test(x, 0)["std_error"]


def test_sign_test_by_hand():
    result = sign_test([1, 2, 3, -1, 0])
    assert result["n"] == 4 and result["share"] == 0.75
    assert result["p"] == pytest.approx(2 * (4 + 1) / 16)


def test_holm_by_hand():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.9, 0.8]), [1.0, 1.0])


def test_break_is_found_where_it_is():
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0, 1, 120), rng.normal(1.5, 1, 80)]
    _, cut = sup_f(x)
    assert abs(cut - 120) < 6
    assert break_test(x, reps=199)["p"] < 0.02


def test_no_break_in_noise():
    x = np.random.default_rng(3).normal(size=200)
    assert break_test(x, reps=199)["p"] > 0.05
