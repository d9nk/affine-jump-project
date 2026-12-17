from __future__ import annotations

import numpy as np

from affinejump.models import AffineCharacteristic, DoubleJump, StochasticTrend


def _jump_log_term(gamma, b, a, mu, c, decay):
    mix = (gamma + b) * c - mu * a
    return np.log(1.0 - mix / (2.0 * gamma * c) * decay)


def _jump_time(gamma, b, a, sigma, mu, c, decay, tau):
    drift = (gamma - b) / ((gamma - b) * c + mu * a) * tau
    scale = 2.0 * mu / (sigma ** 2 * c ** 2 + 2.0 * b * c * mu - mu ** 2 * a)
    return drift - scale * _jump_log_term(gamma, b, a, mu, c, decay)


def closed_form(m: DoubleJump, u, tau, rate: float = 0.0, dividend: float = 0.0):
    u = np.asarray(u, complex)
    a = u * (1.0 - u)
    b = m.sigma * m.rho * u - m.kappa
    gamma = np.sqrt(b ** 2 + a * m.sigma ** 2)
    decay = 1.0 - np.exp(-gamma * tau)

    beta = -a * decay / (2.0 * gamma - (gamma + b) * decay)
    log_term = np.log(1.0 - (gamma + b) / (2.0 * gamma) * decay)
    alpha = -rate * tau + (rate - dividend) * u * tau
    alpha = alpha - m.kappa * m.vbar / m.sigma ** 2 * ((gamma + b) * tau + 2.0 * log_term)
    if m.lam == 0.0:
        return alpha, beta

    jumps = np.zeros_like(alpha)
    if m.lam_y > 0.0:
        jumps = jumps + m.lam_y * tau * np.exp(m.mu_y * u + 0.5 * m.sig_y ** 2 * u ** 2)
    if m.lam_v > 0.0:
        jumps = jumps + m.lam_v * _jump_time(gamma, b, a, m.sigma, m.mu_v, 1.0, decay, tau)
    if m.lam_c > 0.0:
        c = 1.0 - m.rho_j * m.mu_cv * u
        size = np.exp(m.mu_cy * u + 0.5 * m.sig_cy ** 2 * u ** 2)
        jumps = jumps + m.lam_c * size * _jump_time(gamma, b, a, m.sigma, m.mu_cv, c, decay, tau)

    return alpha - m.lam * tau * (1.0 + m.mubar * u) + jumps, beta


def double_jump_transform(m: DoubleJump, u, y: float, tau, rate: float = 0.0, dividend: float = 0.0):
    alpha, beta = closed_form(m, u, tau, rate, dividend)
    return np.exp(alpha + np.asarray(u, complex) * y + beta * m.v0)


def riccati_rhs(chi: AffineCharacteristic, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    jump = chi.jump(beta) - 1.0
    quadratic = np.einsum("iq,ijk,jq->kq", beta, chi.h1, beta)

    d_beta = chi.k1.T @ beta + 0.5 * quadratic + np.outer(chi.l1, jump) - chi.r1[:, None]
    d_alpha = chi.k0 @ beta + 0.5 * np.einsum("iq,ij,jq->q", beta, chi.h0, beta) + chi.l0 * jump - chi.r0
    return d_alpha, d_beta


def runge_kutta(chi: AffineCharacteristic, u: np.ndarray, tau: float, steps: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    beta = np.asarray(u, complex).copy()
    alpha = np.zeros(beta.shape[1], complex)
    grid = tau * np.linspace(0.0, 1.0, steps + 1) ** 2

    for h in np.diff(grid):
        a1, b1 = riccati_rhs(chi, beta)
        a2, b2 = riccati_rhs(chi, beta + 0.5 * h * b1)
        a3, b3 = riccati_rhs(chi, beta + 0.5 * h * b2)
        a4, b4 = riccati_rhs(chi, beta + h * b3)

        alpha = alpha + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        beta = beta + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)

    return alpha, beta


def trend_coefficients(m: StochasticTrend, u, taus, steps: int = 48):
    u = np.asarray(u, complex)
    a = u * (1.0 - u)
    b = m.sigma * m.rho * u - m.kappa
    gamma = np.sqrt(b ** 2 + a * m.sigma ** 2)

    def beta_v(t):
        decay = 1.0 - np.exp(-gamma * t)
        return -a * decay / (2.0 * gamma - (gamma + b) * decay)

    def slope(x, bv):
        return m.kappa * bv - m.kappa0 * x + 0.5 * m.sigma0 ** 2 * x ** 2

    taus = np.asarray(taus, float)
    out_alpha, out_trend = np.zeros((len(taus),) + u.shape, complex), np.zeros((len(taus),) + u.shape, complex)
    trend, area, start, left = np.zeros_like(u), np.zeros_like(u), 0.0, np.zeros_like(u)

    for j, stop in enumerate(taus):
        grid = start + (stop - start) * np.linspace(0.0, 1.0, steps + 1) ** (2 if j == 0 else 1)
        for t0, t1 in zip(grid[:-1], grid[1:]):
            h = t1 - t0
            middle, right = beta_v(t0 + 0.5 * h), beta_v(t1)

            k1 = slope(trend, left)
            k2 = slope(trend + 0.5 * h * k1, middle)
            k3 = slope(trend + 0.5 * h * k2, middle)
            k4 = slope(trend + h * k3, right)

            area = area + h * (trend + h / 6.0 * (k1 + k2 + k3))
            trend = trend + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            left = right

        out_alpha[j], out_trend[j] = m.kappa0 * m.vbar * area, trend
        start = stop

    return out_alpha, np.stack([beta_v(t) for t in taus]), out_trend
