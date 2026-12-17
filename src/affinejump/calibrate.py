from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from affinejump.models import DoubleJump, StochasticTrend
from affinejump.pricing import black_call, black_vega, forward_calls, implied_vol

MODEL_NAMES = ["SV", "SVJ-Y", "SVJJ", "SVT"]
FIT_NODES = 96
PENALTY = 1.0

BOX = {
    "kappa": (0.05, 40.0, 0.3, 15.0),
    "kappa0": (0.01, 10.0, 0.05, 2.0),
    "vbar": (0.0005, 1.0, 0.3, 3.0),
    "sigma": (0.02, 8.0, 0.05, 2.5),
    "sigma0": (0.005, 4.0, 0.01, 0.5),
    "rho": (-0.999, 0.999, -0.98, 0.0),
    "v0": (0.0002, 2.0, 0.4, 2.0),
    "trend0": (0.0005, 1.0, 0.3, 3.0),
    "lam_y": (0.001, 15.0, 0.02, 5.0),
    "mu_y": (-1.5, 0.6, -0.5, 0.05),
    "sig_y": (0.0001, 1.0, 0.002, 0.4),
    "lam_c": (0.001, 15.0, 0.02, 5.0),
    "mu_cy": (-1.5, 0.6, -0.5, 0.05),
    "sig_cy": (0.0001, 1.0, 0.002, 0.3),
    "mu_cv": (1e-7, 2.0, 0.05, 8.0),
    "rho_j": (-20.0, 4.0, -3.0, 0.5),
}
SCALED = {"vbar", "v0", "trend0", "mu_cv"}
FREE = {
    "SV": ["kappa", "vbar", "sigma", "rho", "v0"],
    "SVJ-Y": ["kappa", "vbar", "sigma", "rho", "v0", "lam_y", "mu_y", "sig_y"],
    "SVJJ": ["kappa", "vbar", "sigma", "rho", "v0", "lam_c", "mu_cy", "sig_cy", "mu_cv", "rho_j"],
    "SVT": ["kappa", "kappa0", "vbar", "sigma", "sigma0", "rho", "v0", "trend0"],
}


@dataclass(frozen=True)
class Chain:
    taus: np.ndarray
    moneyness: tuple[np.ndarray, ...]
    prices: tuple[np.ndarray, ...]
    scales: tuple[np.ndarray, ...]

    @property
    def size(self) -> int:
        return sum(len(k) for k in self.moneyness)

    @property
    def groups(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.taus)), [len(k) for k in self.moneyness])

    def subset(self, keep: np.ndarray) -> Chain:
        parts = np.split(np.asarray(keep, bool), np.cumsum([len(k) for k in self.moneyness])[:-1])
        chosen = [j for j, part in enumerate(parts) if part.any()]

        def pick(values):
            return tuple(values[j][parts[j]] for j in chosen)

        return Chain(self.taus[chosen], pick(self.moneyness), pick(self.prices), pick(self.scales))

    def with_prices(self, flat: np.ndarray) -> Chain:
        cuts = np.cumsum([len(k) for k in self.moneyness])[:-1]
        return Chain(self.taus, self.moneyness, tuple(np.split(np.asarray(flat, float), cuts)), self.scales)

    def flat(self, name: str) -> np.ndarray:
        return np.concatenate(getattr(self, name))

    def implied(self) -> np.ndarray:
        return np.concatenate([implied_vol(p, 1.0, k, t) for p, k, t in zip(self.prices, self.moneyness, self.taus)])

    def level(self) -> float:
        near = [np.argmin(np.abs(k - 1.0)) for k in self.moneyness]
        vols = [float(implied_vol(p[i], 1.0, k[i], t)) for p, k, t, i in zip(self.prices, self.moneyness, self.taus, near)]
        return float(np.nanmedian(np.array(vols) ** 2))


def chain_from_vols(table: pd.DataFrame, vol_year: float, model_year: float = 365.0, rate: float = 0.0,
                    index_units: bool = True) -> Chain:
    taus, moneyness, prices, scales = [], [], [], []
    for days, part in table.groupby("days"):
        k = (part.strike / part.forward).to_numpy(float)
        tau = days / model_year

        taus.append(tau)
        moneyness.append(k)
        prices.append(black_call(1.0, k, part.iv.to_numpy(float) / 100.0, days / vol_year))
        unit = part.forward.to_numpy(float) if index_units else np.full(len(part), 100.0)
        scales.append(unit * np.exp(-rate * tau))

    return Chain(np.array(taus), tuple(moneyness), tuple(prices), tuple(scales))


def discount_on_quote_clock(chain: Chain, rate: float, vol_year: float, model_year: float = 365.0) -> Chain:
    prices = []
    for price, k, tau in zip(chain.prices, chain.moneyness, chain.taus):
        factor = np.exp(-rate * tau * (model_year / vol_year - 1.0))
        put_side = k < 1.0
        prices.append(np.where(put_side, 1.0 - k + factor * (price - 1.0 + k), factor * price))
    return Chain(chain.taus, chain.moneyness, tuple(prices), chain.scales)


def build(name: str, values) -> DoubleJump | StochasticTrend:
    named = dict(zip(FREE[name], (float(v) for v in values)))
    return StochasticTrend(**named) if name == "SVT" else DoubleJump(**named)


def vector(name: str, model: DoubleJump | StochasticTrend) -> np.ndarray:
    return np.array([getattr(model, p) for p in FREE[name]])


def errors(model: DoubleJump | StochasticTrend, chain: Chain, nodes: int = FIT_NODES) -> np.ndarray:
    values = forward_calls(model, chain.taus, list(chain.moneyness), nodes)
    gaps = np.concatenate([(v - p) * s for v, p, s in zip(values, chain.prices, chain.scales)])
    return np.where(np.isfinite(gaps), gaps, PENALTY * chain.flat("scales"))


def mse(model: DoubleJump | StochasticTrend, chain: Chain) -> float:
    return float(np.mean(errors(model, chain, 200) ** 2))


def vol_errors(model: DoubleJump | StochasticTrend, chain: Chain) -> np.ndarray:
    values = forward_calls(model, chain.taus, list(chain.moneyness), 200)
    model_vol = np.concatenate([implied_vol(v, 1.0, k, t) for v, k, t in zip(values, chain.moneyness, chain.taus)])
    return 100.0 * (model_vol - chain.implied())


def vega_weights(chain: Chain, floor: float = 0.02) -> Chain:
    scales = []
    for p, k, t in zip(chain.prices, chain.moneyness, chain.taus):
        vega = black_vega(1.0, k, implied_vol(p, 1.0, k, t), t)
        scales.append(100.0 * 0.01 / np.maximum(vega * 0.01, floor * 0.01 * np.sqrt(t)))
    return Chain(chain.taus, chain.moneyness, chain.prices, tuple(scales))


@dataclass(frozen=True)
class Fit:
    name: str
    model: DoubleJump | StochasticTrend
    mse: float
    starts: np.ndarray


def _start(name: str, rng: np.random.Generator, level: float) -> np.ndarray:
    values = []
    for p in FREE[name]:
        low, high = BOX[p][2:]
        draw = np.exp(rng.uniform(np.log(low), np.log(high))) if low > 0 else rng.uniform(low, high)
        values.append(draw * level if p in SCALED else draw)
    return np.array(values)


def fit(name: str, chain: Chain, starts: int = 12, seed: int = 0, fixed: dict[str, float] | None = None,
        warm: list[np.ndarray] | None = None, max_nfev: int = 200) -> Fit:
    fixed = fixed or {}
    names = FREE[name]
    free = [j for j, p in enumerate(names) if p not in fixed]
    low = np.array([BOX[p][0] for p in names])
    high = np.array([BOX[p][1] for p in names])

    rng, level = np.random.default_rng(seed), chain.level()
    points = [np.asarray(w, float) for w in (warm or [])] + [_start(name, rng, level) for _ in range(starts)]

    def full(x):
        values = np.array([fixed.get(p, 0.0) for p in names])
        values[free] = x
        return values

    best, costs = None, []
    for point in points:
        x0 = np.clip(point, low * (1.0 + 1e-6 * np.sign(low)), high - 1e-9)[free]
        result = least_squares(lambda x: errors(build(name, full(x)), chain), x0, bounds=(low[free], high[free]),
                               x_scale=np.maximum(np.abs(x0), 1e-3), max_nfev=max_nfev)
        costs.append(2.0 * result.cost / chain.size)
        if best is None or result.cost < best.cost:
            best = result

    model = build(name, full(best.x))
    return Fit(name, model, mse(model, chain), np.array(costs))
