from __future__ import annotations

import numpy as np

from affinejump.calibrate import FREE, Chain, Fit, errors, fit, vector
from affinejump.models import DoubleJump, StochasticTrend

STATES = {"SV": ["v0"], "SVJ-Y": ["v0"], "SVJJ": ["v0"], "SVT": ["v0", "trend0"]}


def nested_starts(name: str, done: dict[str, Fit], level: float) -> list[np.ndarray]:
    starts = []
    if name == "SVJ-Y" and "SV" in done:
        starts.append(np.r_[vector("SV", done["SV"].model), 0.05, -0.05, 0.05])
    if name == "SVJ-Y" and "SVJJ" in done:
        m = done["SVJJ"].model
        spread = np.hypot(m.sig_cy, m.rho_j * m.mu_cv)
        starts.append(np.array([m.kappa, m.vbar, m.sigma, m.rho, m.v0, m.lam_c, m.mu_cy + m.rho_j * m.mu_cv, spread]))
    if name == "SVT" and "SV" in done:
        m = done["SV"].model
        starts.append(np.array([m.kappa, 0.05, m.vbar, m.sigma, 0.01, m.rho, m.v0, m.vbar]))
    if name == "SVJJ" and "SVJ-Y" in done:
        m = done["SVJ-Y"].model
        for share in (0.0, 0.02, 0.5):
            starts.append(np.array([m.kappa, m.vbar, m.sigma, m.rho, m.v0, m.lam_y, m.mu_y, m.sig_y, share * level, 0.0]))
    return starts


def cross_refit(done: dict[str, Fit], chain: Chain, rounds: int = 2) -> dict[str, Fit]:
    done, level = dict(done), chain.level()
    for _ in range(rounds):
        for name in ("SVJ-Y", "SVJJ"):
            if name not in done:
                return done
            again = fit(name, chain, starts=0, warm=nested_starts(name, done, level))
            if again.mse < done[name].mse:
                done[name] = again
    return done


def fit_all(chain: Chain, names: list[str], starts: dict[str, int], seed: int = 0) -> dict[str, Fit]:
    done: dict[str, Fit] = {}
    for name in names:
        done[name] = fit(name, chain, starts=starts[name], seed=seed, warm=nested_starts(name, done, chain.level()))
    return cross_refit(done, chain)


def update_state(name: str, model: DoubleJump | StochasticTrend, chain: Chain) -> Fit:
    states = STATES[name]
    fixed = {p: getattr(model, p) for p in FREE[name] if p not in states}
    return fit(name, chain, starts=3, fixed=fixed, warm=[vector(name, model)])


def split_errors(names: list[str], chain: Chain, train: np.ndarray, starts: dict[str, int], seed: int) -> dict[str, np.ndarray]:
    fits = fit_all(chain.subset(train), names, starts, seed=seed)
    test = chain.subset(~train)
    return {name: errors(fitted.model, test, 200) for name, fitted in fits.items()}
