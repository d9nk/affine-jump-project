from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np


@dataclass(frozen=True)
class DoubleJump:
    kappa: float
    vbar: float
    sigma: float
    rho: float
    v0: float
    lam_y: float = 0.0
    mu_y: float = 0.0
    sig_y: float = 0.0
    lam_v: float = 0.0
    mu_v: float = 0.0
    lam_c: float = 0.0
    mu_cy: float = 0.0
    sig_cy: float = 0.0
    mu_cv: float = 0.0
    rho_j: float = 0.0

    @property
    def lam(self) -> float:
        return self.lam_y + self.lam_v + self.lam_c

    def jump_transform(self, c1, c2):
        if self.lam == 0.0:
            return np.ones_like(np.asarray(c1, complex) + np.asarray(c2, complex))

        price = np.exp(self.mu_y * c1 + 0.5 * self.sig_y ** 2 * c1 ** 2)
        variance = 1.0 / (1.0 - self.mu_v * c2)
        both = np.exp(self.mu_cy * c1 + 0.5 * self.sig_cy ** 2 * c1 ** 2)
        both = both / (1.0 - self.mu_cv * c2 - self.rho_j * self.mu_cv * c1)
        return (self.lam_y * price + self.lam_v * variance + self.lam_c * both) / self.lam

    @property
    def mubar(self) -> float:
        return float(np.real(self.jump_transform(1.0, 0.0))) - 1.0

    @property
    def feller(self) -> float:
        return 2.0 * self.kappa * self.vbar / self.sigma ** 2

    def with_(self, **changes) -> DoubleJump:
        return replace(self, **changes)

    def as_dict(self) -> dict[str, float]:
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class StochasticTrend:
    kappa: float
    kappa0: float
    vbar: float
    sigma: float
    sigma0: float
    rho: float
    v0: float
    trend0: float

    def as_dict(self) -> dict[str, float]:
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}


def jump_mean_from_mubar(mubar: float, sig: float, mu_v: float = 0.0, rho_j: float = 0.0) -> float:
    return float(np.log((1.0 + mubar) * (1.0 - rho_j * mu_v)) - 0.5 * sig ** 2)


@dataclass(frozen=True)
class AffineCharacteristic:
    k0: np.ndarray
    k1: np.ndarray
    h0: np.ndarray
    h1: np.ndarray
    l0: float
    l1: np.ndarray
    jump: object
    r0: float
    r1: np.ndarray


def characteristic_double_jump(m: DoubleJump, rate: float, dividend: float) -> AffineCharacteristic:
    h1 = np.zeros((2, 2, 2))
    h1[:, :, 1] = [[1.0, m.rho * m.sigma], [m.rho * m.sigma, m.sigma ** 2]]

    return AffineCharacteristic(
        k0=np.array([rate - dividend - m.lam * m.mubar, m.kappa * m.vbar]),
        k1=np.array([[0.0, -0.5], [0.0, -m.kappa]]),
        h0=np.zeros((2, 2)), h1=h1,
        l0=m.lam, l1=np.zeros(2),
        jump=lambda beta: m.jump_transform(beta[0], beta[1]),
        r0=rate, r1=np.zeros(2))


def characteristic_stochastic_trend(m: StochasticTrend, rate: float, dividend: float) -> AffineCharacteristic:
    h1 = np.zeros((3, 3, 3))
    h1[:2, :2, 1] = [[1.0, m.rho * m.sigma], [m.rho * m.sigma, m.sigma ** 2]]
    h1[2, 2, 2] = m.sigma0 ** 2

    return AffineCharacteristic(
        k0=np.array([rate - dividend, 0.0, m.kappa0 * m.vbar]),
        k1=np.array([[0.0, -0.5, 0.0], [0.0, -m.kappa, m.kappa], [0.0, 0.0, -m.kappa0]]),
        h0=np.zeros((3, 3)), h1=h1,
        l0=0.0, l1=np.zeros(3),
        jump=lambda beta: np.ones_like(beta[0]),
        r0=rate, r1=np.zeros(3))
