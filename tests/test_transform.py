from __future__ import annotations

import numpy as np
import pytest

from affinejump import paper
from affinejump.models import (DoubleJump, StochasticTrend, characteristic_double_jump, characteristic_stochastic_trend,
                               jump_mean_from_mubar)
from affinejump.transform import closed_form, double_jump_transform, runge_kutta, trend_coefficients

NAMES = ["SV", "SVJ-Y", "SVJJ"]
MIXED = DoubleJump(3.0, 0.02, 0.4, -0.6, 0.015, lam_y=0.3, mu_y=-0.05, sig_y=0.08, lam_v=0.4, mu_v=0.03,
                   lam_c=0.5, mu_cy=-0.04, sig_cy=0.05, mu_cv=0.06, rho_j=-0.5)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("tau", [17 / 365, 1.0, 5.0])
def test_closed_form_solves_the_ode(name, tau):
    model = paper.table_model(name)
    u = np.array([0.0, 0.5, 1.0])[:, None] + 1j * np.array([0.3, 2.0, 15.0, 120.0])[None, :]
    u = u.ravel()
    alpha, beta = runge_kutta(characteristic_double_jump(model, 0.03, 0.01), np.stack([u, 0 * u]), tau, 3000)
    exact_alpha, exact_beta = closed_form(model, u, tau, 0.03, 0.01)

    assert np.allclose(beta[0], u)
    assert np.allclose(np.exp(alpha + beta[1] * model.v0), np.exp(exact_alpha + exact_beta * model.v0), atol=1e-10)


def test_all_three_jump_types_together():
    u = 0.5 + 1j * np.linspace(0.1, 60.0, 25)
    alpha, beta = runge_kutta(characteristic_double_jump(MIXED, 0.02, 0.0), np.stack([u, 0 * u]), 0.75, 3000)
    exact_alpha, exact_beta = closed_form(MIXED, u, 0.75, 0.02, 0.0)
    assert np.allclose(np.exp(alpha + beta[1] * MIXED.v0), np.exp(exact_alpha + exact_beta * MIXED.v0), atol=1e-10)


@pytest.mark.parametrize("model", [paper.table_model(n) for n in NAMES] + [MIXED])
def test_discounted_price_is_a_martingale(model):
    value = double_jump_transform(model, np.array([1.0 + 0j, 0.0 + 0j]), np.log(100.0), 0.8, 0.05, 0.02)
    assert value[0].real == pytest.approx(100.0 * np.exp(-0.02 * 0.8), rel=1e-12)
    assert value[1].real == pytest.approx(np.exp(-0.05 * 0.8), rel=1e-12)


def test_singular_points_are_the_limit_of_their_neighbours():
    model = paper.table_model("SVJJ")
    for point in (0.0, 1.0):
        at = closed_form(model, np.array([point + 0j]), 1.0)[0]
        near = closed_form(model, np.array([point + 1e-7j]), 1.0)[0]
        assert np.isfinite(at).all()
        assert np.allclose(at, near, atol=1e-6)


def test_jump_transform_and_compensator():
    model = paper.table_model("SVJJ")
    assert model.mubar == pytest.approx(-0.10)
    assert model.jump_transform(0.0, 0.0) == pytest.approx(1.0)
    assert jump_mean_from_mubar(-0.12, 0.15) == pytest.approx(np.log(0.88) - 0.5 * 0.15 ** 2)


def test_stochastic_trend_against_the_general_solver():
    model = StochasticTrend(4.0, 0.7, 0.02, 0.5, 0.15, -0.7, 0.012, 0.018)
    u = 0.5 + 1j * np.array([0.2, 3.0, 25.0, 90.0])
    taus = np.array([0.05, 0.4, 1.2])
    alpha, beta, trend = trend_coefficients(model, u, taus, steps=200)

    for j, tau in enumerate(taus):
        a, b = runge_kutta(characteristic_stochastic_trend(model, 0.0, 0.0), np.stack([u, 0 * u, 0 * u]), tau, 4000)
        general = np.exp(a + b[1] * model.v0 + b[2] * model.trend0)
        special = np.exp(alpha[j] + beta[j] * model.v0 + trend[j] * model.trend0)
        assert np.allclose(general, special, atol=1e-8)
