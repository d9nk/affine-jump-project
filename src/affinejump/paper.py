from __future__ import annotations

import numpy as np

from affinejump.models import DoubleJump, jump_mean_from_mubar

RATE = 0.0319
MODEL_YEAR = 365.0
QUOTE_YEAR = 252.0
N_OPTIONS = 87
VIX_CLOSE = 11.74

TABLE_1 = {
    "SV": {"rho": -0.70, "vbar": 0.019, "kappa": 6.21, "sigma": 0.61, "sqrt_v0": 10.1, "mse": 0.0124},
    "SVJ-Y": {"rho": -0.79, "vbar": 0.014, "kappa": 3.99, "sigma": 0.27, "lam": 0.11, "mubar": -0.12, "sig_y": 0.15,
              "sqrt_v0": 9.4, "mse": 0.0071},
    "SVJJ": {"rho": -0.82, "vbar": 0.008, "kappa": 3.46, "sigma": 0.14, "lam": 0.47, "mubar": -0.10, "sig_y": 0.0001,
             "mu_v": 0.05, "rho_j": -0.38, "sqrt_v0": 8.7, "mse": 0.0041},
}
DECIMALS = {"rho": 2, "vbar": 3, "kappa": 2, "sigma": 2, "lam": 2, "mubar": 2, "sig_y": 2, "mu_v": 2, "rho_j": 2,
            "sqrt_v0": 1, "mse": 4}

BROADIE_KAYA = [
    ("SV", {"v0": 0.010201}, 100.0, 1.0, 6.8061),
    ("SVJ-Y", {"v0": 0.008836}, 100.0, 5.0, 20.1642),
    ("SVJJ", {"v0": 0.007569}, 100.0, 1.0, 6.8619),
]


def table_model(name: str, row: dict[str, float] | None = None) -> DoubleJump:
    row = row or TABLE_1[name]
    base = DoubleJump(row["kappa"], row["vbar"], row["sigma"], row["rho"], (row["sqrt_v0"] / 100.0) ** 2)

    if name == "SV":
        return base
    if name == "SVJ-Y":
        return base.with_(lam_y=row["lam"], mu_y=jump_mean_from_mubar(row["mubar"], row["sig_y"]), sig_y=row["sig_y"])

    mean = jump_mean_from_mubar(row["mubar"], row["sig_y"], row["mu_v"], row["rho_j"])
    return base.with_(lam_c=row["lam"], mu_cy=mean, sig_cy=row["sig_y"], mu_cv=row["mu_v"], rho_j=row["rho_j"])


def table_row(name: str, model: DoubleJump, mse: float) -> dict[str, float]:
    row = {"rho": model.rho, "vbar": model.vbar, "kappa": model.kappa, "sigma": model.sigma}
    if name == "SVJ-Y":
        row |= {"lam": model.lam_y, "mubar": model.mubar, "sig_y": model.sig_y}
    if name == "SVJJ":
        row |= {"lam": model.lam_c, "mubar": model.mubar, "sig_y": model.sig_cy, "mu_v": model.mu_cv, "rho_j": model.rho_j}
    return row | {"sqrt_v0": 100.0 * np.sqrt(model.v0), "mse": mse}


def add_volatility_jumps(base: DoubleJump, intensity: float, share: float, second_moment: float, drift_sign: float = -1.0) -> DoubleJump:
    mean = np.sqrt(share * base.sigma ** 2 * base.v0 / (second_moment * intensity))
    shrink = np.sqrt(1.0 - share)
    return base.with_(lam_v=intensity, mu_v=float(mean), sigma=base.sigma * shrink, rho=base.rho / shrink,
                      vbar=base.vbar + drift_sign * intensity * float(mean) / base.kappa)


def with_jump_correlation(base: DoubleJump, correlation: float) -> DoubleJump:
    spread = np.hypot(base.sig_cy, base.rho_j * base.mu_cv)
    centre = base.mu_cy + base.rho_j * base.mu_cv
    slope = correlation * spread / base.mu_cv

    return base.with_(rho_j=slope, sig_cy=float(spread * np.sqrt(max(1.0 - correlation ** 2, 1e-12))),
                      mu_cy=centre - slope * base.mu_cv)


def printed_autocorrelation(delta, kappa, kappa0, sigma, sigma0):
    delta = np.asarray(delta, float)
    weight = kappa * sigma0 ** 2 / (kappa - kappa0)
    weight = weight / ((kappa + kappa0) * sigma ** 2 / kappa + kappa * sigma0 ** 2 / kappa0)
    return np.exp(-kappa * delta) + (np.exp(-kappa0 * delta) - np.exp(-kappa * delta)) * weight


def corrected_autocorrelation(delta, kappa, kappa0, sigma, sigma0):
    delta = np.asarray(delta, float)
    weight = kappa ** 2 * sigma0 ** 2 / (kappa0 * (kappa - kappa0))
    weight = weight / ((kappa + kappa0) * sigma ** 2 / kappa + kappa * sigma0 ** 2 / kappa0)
    return np.exp(-kappa * delta) + (np.exp(-kappa0 * delta) - np.exp(-kappa * delta)) * weight
