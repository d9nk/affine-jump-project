from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

from affinejump.models import DoubleJump


def stationary_autocorrelation(delta, kappa: float, kappa0: float, vbar: float, sigma: float, sigma0: float) -> np.ndarray:
    pull = np.array([[-kappa, kappa], [0.0, -kappa0]])
    noise = np.diag([sigma ** 2 * vbar, sigma0 ** 2 * vbar])
    cov = solve_continuous_lyapunov(pull, -noise)

    return np.array([(expm(pull * d) @ cov)[0, 0] / cov[0, 0] for d in np.atleast_1d(delta)])


def simulate_trend_variance(kappa: float, kappa0: float, vbar: float, sigma: float, sigma0: float, years: float,
                            paths: int, steps_per_year: int, rng: np.random.Generator, keep_every: int) -> np.ndarray:
    h = 1.0 / steps_per_year
    trend = rng.gamma(2.0 * kappa0 * vbar / sigma0 ** 2, sigma0 ** 2 / (2.0 * kappa0), paths)
    v = trend.copy()
    burn, total = int(5.0 / min(kappa, kappa0) * steps_per_year), int(years * steps_per_year)

    kept = []
    for step in range(burn + total):
        dw = rng.standard_normal((2, paths)) * np.sqrt(h)
        plus, plus_trend = np.maximum(v, 0.0), np.maximum(trend, 0.0)
        v = v + kappa * (plus_trend - plus) * h + sigma * np.sqrt(plus) * dw[0]
        trend = trend + kappa0 * (vbar - plus_trend) * h + sigma0 * np.sqrt(plus_trend) * dw[1]
        if step >= burn and (step - burn) % keep_every == 0:
            kept.append(np.maximum(v, 0.0))

    return np.array(kept)


def lag_correlation(v: np.ndarray, lag: int) -> np.ndarray:
    centre = v.mean()
    front, back = v[:len(v) - lag] - centre, v[lag:] - centre
    return (front * back).mean(axis=0) / ((v - centre) ** 2).mean()


def monte_carlo_calls(m: DoubleJump, tau: float, moneyness: np.ndarray, paths: int, steps: int,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    h = tau / steps
    v = np.full(2 * paths, m.v0)
    x = np.zeros(2 * paths)

    for _ in range(steps):
        z = rng.standard_normal((2, paths))
        z = np.concatenate([z, -z], axis=1) * np.sqrt(h)
        plus = np.maximum(v, 0.0)

        x += (-m.lam * m.mubar - 0.5 * plus) * h + np.sqrt(plus) * z[0]
        v += m.kappa * (m.vbar - plus) * h + m.sigma * np.sqrt(plus) * (m.rho * z[0] + np.sqrt(1.0 - m.rho ** 2) * z[1])

        for intensity, kind in ((m.lam_y, "y"), (m.lam_v, "v"), (m.lam_c, "c")):
            if intensity == 0.0:
                continue
            count = rng.poisson(intensity * h, 2 * paths)
            hit = np.flatnonzero(count)
            size = count[hit]
            if kind == "y":
                x[hit] += m.mu_y * size + m.sig_y * np.sqrt(size) * rng.standard_normal(len(hit))
            elif kind == "v":
                v[hit] += rng.gamma(size, m.mu_v)
            else:
                up = rng.gamma(size, m.mu_cv)
                v[hit] += up
                x[hit] += m.mu_cy * size + m.rho_j * up + m.sig_cy * np.sqrt(size) * rng.standard_normal(len(hit))

    payoff = np.maximum(np.exp(x)[:, None] - np.asarray(moneyness)[None, :], 0.0)
    pairs = 0.5 * (payoff[:paths] + payoff[paths:])
    return pairs.mean(axis=0), pairs.std(axis=0, ddof=1) / np.sqrt(paths)
