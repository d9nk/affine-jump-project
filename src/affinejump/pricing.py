from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from affinejump.models import DoubleJump, StochasticTrend
from affinejump.transform import closed_form, double_jump_transform, trend_coefficients

NODES = 160
REACH = 8.0
TAIL = 16.0
MAX_REACH = 5000.0


def black_call(forward, strike, vol, tau, discount=1.0):
    total = np.maximum(np.asarray(vol, float) * np.sqrt(tau), 1e-12)
    d1 = np.log(forward / strike) / total + 0.5 * total
    return discount * (forward * ndtr(d1) - strike * ndtr(d1 - total))


def black_vega(forward, strike, vol, tau, discount=1.0):
    total = np.asarray(vol, float) * np.sqrt(tau)
    d1 = np.log(forward / strike) / total + 0.5 * total
    return discount * forward * np.exp(-0.5 * d1 ** 2) / np.sqrt(2.0 * np.pi) * np.sqrt(tau)


def implied_vol(price, forward, strike, tau, discount=1.0, tol: float = 1e-12):
    price, forward, strike, tau, discount = np.broadcast_arrays(*(np.asarray(v, float) for v in (price, forward, strike, tau, discount)))
    floor = discount * np.maximum(forward - strike, 0.0)
    valid = (price > floor) & (price < discount * forward)

    low, high = np.full(price.shape, 1e-4), np.full(price.shape, 5.0)
    vol = np.full(price.shape, 0.2)
    for _ in range(100):
        error = black_call(forward, strike, vol, tau, discount) - price
        low, high = np.where(error < 0, vol, low), np.where(error < 0, high, vol)

        vega = np.maximum(black_vega(forward, strike, vol, tau, discount), 1e-300)
        step = vol - error / vega
        inside = (step > low) & (step < high)
        update = np.where(inside, step, 0.5 * (low + high))
        if np.nanmax(np.abs(update - vol)) < tol:
            vol = update
            break
        vol = update

    return np.where(valid, vol, np.nan)


@lru_cache(maxsize=32)
def legendre(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(nodes)
    return 0.5 * (x + 1.0), 0.5 * w


def inversion_g(transform, a: float, b: float, y, limit: float, nodes: int = 4000) -> np.ndarray:
    x, w = legendre(nodes)
    v, w = limit * x, limit * w
    y = np.atleast_1d(np.asarray(y, float))

    values = transform(a + 1j * v * b)
    waves = np.exp(-1j * np.outer(y, v))
    return np.real(transform(np.array([a + 0j])))[0] / 2.0 - (np.imag(values * waves) / v) @ w / np.pi


def paper_call(m: DoubleJump, spot: float, strike, tau: float, rate: float, dividend: float = 0.0,
               limit: float = 3000.0, nodes: int = 8000) -> np.ndarray:
    strike = np.atleast_1d(np.asarray(strike, float))

    def transform(u):
        return double_jump_transform(m, u, np.log(spot), tau, rate, dividend)

    first = inversion_g(transform, 1.0, -1.0, -np.log(strike), limit, nodes)
    second = inversion_g(transform, 0.0, -1.0, -np.log(strike), limit, nodes)
    return first - strike * second


def _reach(m: DoubleJump | StochasticTrend, level: float, tau: float) -> float:
    pull = m.kappa * (m.vbar if isinstance(m, DoubleJump) else m.trend0)
    gaussian = REACH / np.sqrt(max(level, 2e-4) * tau)
    exponential = TAIL * m.sigma / (np.sqrt(max(1.0 - m.rho ** 2, 1e-4)) * (m.v0 + pull * tau))
    return float(min(max(gaussian, exponential), MAX_REACH))


def _nodes(limit: float, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = legendre(nodes)
    return limit * x ** 2, 2.0 * limit * x * w


def _single_integral(log_phi: np.ndarray, v: np.ndarray, w: np.ndarray, log_moneyness: np.ndarray) -> np.ndarray:
    integrand = np.exp(1j * np.outer(log_moneyness, v) + log_phi)
    integral = (np.real(integrand) / (v ** 2 + 0.25)) @ w
    return 1.0 - np.exp(-0.5 * log_moneyness) * integral / np.pi


def forward_calls(m: DoubleJump | StochasticTrend, taus, moneyness: list[np.ndarray], nodes: int = NODES) -> list[np.ndarray]:
    taus = np.asarray(taus, float)
    prices = []

    if isinstance(m, StochasticTrend):
        v, w = _nodes(_reach(m, min(m.v0, m.trend0), taus[0]), nodes)
        alpha, beta, trend = trend_coefficients(m, 0.5 + 1j * v, taus)
        for j, ratio in enumerate(moneyness):
            log_phi = alpha[j] + beta[j] * m.v0 + trend[j] * m.trend0
            prices.append(_single_integral(log_phi, v, w, -np.log(ratio)))
        return prices

    for tau, ratio in zip(taus, moneyness):
        v, w = _nodes(_reach(m, min(m.v0, m.vbar), tau), nodes)
        alpha, beta = closed_form(m, 0.5 + 1j * v, tau)
        prices.append(_single_integral(alpha + beta * m.v0, v, w, -np.log(ratio)))

    return prices
