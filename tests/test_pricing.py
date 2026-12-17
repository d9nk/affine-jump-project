from __future__ import annotations

import numpy as np
import pytest

from affinejump import paper
from affinejump.models import DoubleJump, StochasticTrend
from affinejump.pricing import black_call, forward_calls, implied_vol, paper_call
from affinejump.simulate import monte_carlo_calls


@pytest.mark.parametrize("name,change,strike,years,published", paper.BROADIE_KAYA)
def test_prices_of_broadie_and_kaya(name, change, strike, years, published):
    model = paper.table_model(name).with_(**change)
    assert paper_call(model, 100.0, strike, years, paper.RATE)[0] == pytest.approx(published, abs=6e-5)


@pytest.mark.parametrize("name", ["SV", "SVJ-Y", "SVJJ"])
def test_two_inversions_agree(name):
    model, k = paper.table_model(name), np.array([0.8, 0.95, 1.0, 1.08])
    for tau in (0.1, 0.9):
        discount = np.exp(-paper.RATE * tau)
        slow = paper_call(model, 100.0 * discount, 100.0 * k, tau, paper.RATE)
        fast = 100.0 * discount * forward_calls(model, [tau], [k])[0]
        assert np.allclose(slow, fast, atol=1e-6)


def test_black_scholes_limit():
    model = DoubleJump(1.0, 0.04, 0.0005, 0.0, 0.04)
    k = np.array([0.8, 1.0, 1.2])
    assert np.allclose(forward_calls(model, [1.0], [k], 400)[0], black_call(1.0, k, 0.2, 1.0), atol=1e-6)


def test_trend_model_without_trend_noise_is_heston():
    heston = DoubleJump(5.0, 0.02, 0.5, -0.6, 0.015)
    trend = StochasticTrend(5.0, 0.5, 0.02, 0.5, 1e-6, -0.6, 0.015, 0.02)
    k = [np.linspace(0.8, 1.2, 9)] * 2
    for a, b in zip(forward_calls(heston, [0.1, 0.8], k), forward_calls(trend, [0.1, 0.8], k)):
        assert np.allclose(a, b, atol=1e-7)


def test_implied_vol_round_trip():
    k = np.linspace(0.6, 1.5, 19)
    vols = np.linspace(0.15, 0.9, 19)
    price = black_call(100.0, 100.0 * k, vols, 0.5, 0.97)
    assert np.allclose(implied_vol(price, 100.0, 100.0 * k, 0.5, 0.97), vols, atol=1e-7)


def test_implied_vol_outside_the_bounds_is_missing():
    assert np.isnan(implied_vol(np.array([0.1]), 1.0, np.array([0.8]), 0.5))[0]
    assert np.isnan(implied_vol(np.array([1.1]), 1.0, np.array([0.8]), 0.5))[0]


def test_prices_fall_with_the_strike_and_stay_convex():
    k = np.linspace(0.7, 1.3, 61)
    for name in ("SV", "SVJ-Y", "SVJJ"):
        price = forward_calls(paper.table_model(name), [0.25], [k])[0]
        assert (np.diff(price) < 0).all()
        assert (np.diff(price, 2) > -1e-10).all()


def test_simulation_agrees_with_the_transform():
    model, k = paper.table_model("SVJJ"), np.array([0.95, 1.0])
    mean, error = monte_carlo_calls(model, 0.1, k, 20_000, 200, np.random.default_rng(3))
    assert (np.abs(mean - forward_calls(model, [0.1], [k])[0]) < 4 * error).all()
