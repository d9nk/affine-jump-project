from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from affinejump import paper
from affinejump.pricing import forward_calls, implied_vol
from affinejump.simulate import lag_correlation, simulate_trend_variance, stationary_autocorrelation

SHAPE = {"kappa": 4.0, "kappa0": 0.5, "sigma": 0.3, "sigma0": 0.1}


def curve(root, figure, name):
    table = pd.read_csv(root / "data" / "spx1993" / "figure_curves.csv", dtype={"curve": str})
    part = table[(table.figure == figure) & (table.curve == name)]
    return part.x.to_numpy(), part.iv.to_numpy()


def smile(model, x, model_years, quote_years):
    return 100.0 * implied_vol(forward_calls(model, [model_years], [x], 300)[0], 1.0, x, quote_years)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_smiles_are_quoted_on_the_trading_year(root):
    x, iv = curve(root, 2, "SVJ-Y")
    model = paper.table_model("SVJ-Y")
    assert rmse(smile(model, x, 17 / 365, 17 / 252), iv) < 0.05
    assert rmse(smile(model, x, 17 / 365, 17 / 365), iv) > 2.0


def test_figure_6_uses_the_vol_of_vol_of_the_other_column(root):
    for label, rho in (("1.0", 1.0), ("0", 0.0), ("-1.0", -1.0)):
        x, iv = curve(root, 6, label)
        printed = paper.with_jump_correlation(paper.table_model("SVJJ"), rho)
        swapped = paper.with_jump_correlation(paper.table_model("SVJJ").with_(sigma=0.27), rho)
        assert rmse(smile(swapped, x, 30 / 252, 30 / 252), iv) < 0.05
        assert rmse(smile(printed, x, 30 / 252, 30 / 252), iv) > 0.5


def test_figure_6_left_side(root):
    x, iv = curve(root, 6, "bundle")
    middle = [np.mean([smile(paper.with_jump_correlation(paper.table_model("SVJJ").with_(sigma=s), r), x, 30 / 252, 30 / 252)
                       for r in (-1.0, 0.0, 1.0)], axis=0) for s in (0.14, 0.27)]
    assert rmse(middle[1], iv) < 0.1 < rmse(middle[0], iv)


def test_jump_correlation_keeps_the_jump_moments():
    base = paper.table_model("SVJJ")
    for rho in (-1.0, -0.5, 0.0, 0.5, 1.0):
        model = paper.with_jump_correlation(base, rho)
        spread = np.hypot(model.sig_cy, model.rho_j * model.mu_cv)
        assert model.mu_cy + model.rho_j * model.mu_cv == pytest.approx(base.mu_cy + base.rho_j * base.mu_cv)
        assert spread == pytest.approx(np.hypot(base.sig_cy, base.rho_j * base.mu_cv), rel=1e-6)
        assert model.rho_j * model.mu_cv / spread == pytest.approx(rho, abs=1e-5)


@pytest.mark.parametrize("share", [0.15, 0.30])
def test_jumpiness_with_the_second_moment_keeps_the_variance(share):
    base = paper.table_model("SV")
    target = base.sigma ** 2 * base.v0

    right = paper.add_volatility_jumps(base, 0.1, share, 2.0)
    jump = 0.1 * 2.0 * right.mu_v ** 2
    assert jump + right.sigma ** 2 * right.v0 == pytest.approx(target)
    assert jump / target == pytest.approx(share)

    used = paper.add_volatility_jumps(base, 0.1, share, 1.0)
    assert 0.1 * 2.0 * used.mu_v ** 2 + used.sigma ** 2 * used.v0 == pytest.approx((1 + share) * target)
    assert used.kappa * (used.vbar - used.v0) + 0.1 * used.mu_v == pytest.approx(base.kappa * (base.vbar - base.v0))


def test_corrected_autocorrelation_is_exact():
    lags = np.array([0.1, 0.5, 1.0, 3.0])
    exact = stationary_autocorrelation(lags, vbar=0.02, **SHAPE)
    assert np.allclose(paper.corrected_autocorrelation(lags, **SHAPE), exact, atol=1e-12)
    assert np.abs(paper.printed_autocorrelation(lags, **SHAPE) - exact).max() > 0.2


def test_printed_autocorrelation_misses_the_fast_reversion_limit():
    fast = {**SHAPE, "kappa": 1e5}
    assert paper.corrected_autocorrelation(1.0, **fast) == pytest.approx(np.exp(-0.5), abs=1e-3)
    assert paper.printed_autocorrelation(1.0, **fast) < 1e-3


def test_simulated_variance_prefers_the_corrected_formula():
    v = simulate_trend_variance(4.0, 0.5, 0.02, 0.3, 0.1, years=20, paths=400, steps_per_year=200,
                                rng=np.random.default_rng(0), keep_every=10)
    found = lag_correlation(v, 20).mean()
    assert abs(found - paper.corrected_autocorrelation(1.0, **SHAPE)) < 0.04
    assert abs(found - paper.printed_autocorrelation(1.0, **SHAPE)) > 0.2
