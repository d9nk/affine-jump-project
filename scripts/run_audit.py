from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump import paper
from affinejump.calibrate import build, chain_from_vols, mse, vol_errors
from affinejump.models import DoubleJump
from affinejump.pricing import forward_calls, implied_vol
from affinejump.simulate import lag_correlation, simulate_trend_variance, stationary_autocorrelation

DATA = ROOT / "data" / "spx1993"
OUT = ROOT / "results" / "audit"
NAMES = ["SV", "SVJ-Y", "SVJJ"]
SMILE_YEARS = 30.0 / 252.0
CORRELATIONS = {"1.0": 1.0, "0.5": 0.5, "0": 0.0, "-0.5": -0.5, "-1.0": -1.0}
TREND = {"kappa": 4.0, "kappa0": 0.5, "vbar": 0.02, "sigma": 0.3, "sigma0": 0.1}
MC_PATHS, MC_YEARS, MC_STEPS, MC_SEEDS = 500, 40, 500, 12


def smile(model: DoubleJump, x: np.ndarray, model_years: float = SMILE_YEARS, quote_years: float = SMILE_YEARS) -> np.ndarray:
    price = forward_calls(model, [model_years], [np.asarray(x, float)], 300)[0]
    return 100.0 * implied_vol(price, 1.0, x, quote_years)


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


class Curves:
    def __init__(self, table: pd.DataFrame):
        self.table = table

    def __call__(self, figure: int, curve: str) -> tuple[np.ndarray, np.ndarray]:
        part = self.table[(self.table.figure == figure) & (self.table.curve == curve)]
        return part.x.to_numpy(), part.iv.to_numpy()


def recover_sv_curve(curves: Curves, chain) -> pd.DataFrame:
    pieces = [(17, *curves(2, "SV")), (318, *curves(3, "SV"))]

    def gaps(p):
        model = build("SV", p)
        values = [smile(model, x, days / 365.0, days / 252.0) - iv for days, x, iv in pieces]
        return np.nan_to_num(np.concatenate(values), nan=5.0)

    rng = np.random.default_rng(0)
    low, high = [0.05, 0.0005, 0.02, -0.999, 0.0005], [60.0, 0.3, 8.0, 0.999, 0.2]
    best = None
    for _ in range(24):
        start = rng.uniform([1.0, 0.005, 0.2, -0.9, 0.003], [25.0, 0.03, 2.0, -0.4, 0.02])
        result = least_squares(gaps, start, bounds=(low, high), x_scale=start.__abs__())
        best = result if best is None or result.cost < best.cost else best

    rows = []
    days = np.repeat([17, 45, 80, 136, 227, 318], [len(k) for k in chain.moneyness])
    for label, model in (("plotted", build("SV", best.x)), ("printed", paper.table_model("SV"))):
        vols = vol_errors(model, chain) * np.sqrt(252.0 / 365.0)
        rows.append({"source": label, **{k: v for k, v in model.as_dict().items() if k in ("kappa", "vbar", "sigma", "rho", "v0")},
                     "curve_rmse": float(np.sqrt(np.mean(gaps([model.kappa, model.vbar, model.sigma, model.rho, model.v0]) ** 2))),
                     "mse": mse(model, chain), "vol_rmse_17": float(np.sqrt(np.mean(vols[days == 17] ** 2))),
                     "vol_rmse_318": float(np.sqrt(np.mean(vols[days == 318] ** 2)))})
    return pd.DataFrame(rows)


def recover_figure_6(curves: Curves) -> pd.DataFrame:
    base = paper.table_model("SVJJ")
    left_x, left_iv = curves(6, "bundle")

    def left(model):
        values = [smile(paper.with_jump_correlation(model, rho), left_x) for rho in CORRELATIONS.values()]
        return rmse(np.mean(values, axis=0), left_iv)

    def gaps(model):
        values = []
        for label, rho in CORRELATIONS.items():
            x, iv = curves(6, label)
            values.append(smile(paper.with_jump_correlation(model, rho), x) - iv)
        return np.concatenate(values)

    rows = [{"change": "Table I as printed", "parameter": "", "value": np.nan, "rmse": float(np.sqrt(np.mean(gaps(base) ** 2))),
             "rmse_left": left(base)},
            {"change": "sigma of the SVJ-Y column", "parameter": "sigma", "value": 0.27,
             "rmse": float(np.sqrt(np.mean(gaps(base.with_(sigma=0.27)) ** 2))), "rmse_left": left(base.with_(sigma=0.27))}]
    for name, low, high in (("sigma", 0.05, 1.5), ("rho", -0.999, -0.05), ("kappa", 0.1, 40.0), ("vbar", 0.0005, 0.1),
                            ("v0", 0.0005, 0.1), ("lam_c", 0.01, 5.0), ("mu_cv", 0.005, 0.5)):
        start = getattr(base, name)
        result = least_squares(lambda p: np.nan_to_num(gaps(base.with_(**{name: float(p[0])})), nan=5.0), [start],
                               bounds=([low], [high]), x_scale=[abs(start)])
        rows.append({"change": f"free {name}", "parameter": name, "value": float(result.x[0]),
                     "rmse": float(np.sqrt(np.mean(result.fun ** 2))), "rmse_left": left(base.with_(**{name: float(result.x[0])}))})
    return pd.DataFrame(rows)


def jumpiness(curves: Curves) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, smiles = [], []
    for figure, name, intensity in ((4, "SV", 0.10), (5, "SVJ-Y", 0.11)):
        base = paper.table_model(name)
        for label, share in (("15%", 0.15), ("30%", 0.30)):
            x, iv = curves(figure, label)
            for second_moment in (1.0, 2.0):
                for sign in (-1.0, 1.0):
                    model = paper.add_volatility_jumps(base, intensity, share, second_moment, sign)
                    jump = 2.0 * intensity * model.mu_v ** 2
                    diffusion = model.sigma ** 2 * model.v0
                    rows.append({"figure": figure, "curve": label, "second_moment": second_moment, "drift_sign": sign,
                                 "rmse": rmse(smile(model, x), iv), "mu_v": model.mu_v, "true_share": jump / (jump + diffusion),
                                 "variance_ratio": (jump + diffusion) / (base.sigma ** 2 * base.v0),
                                 "correlation_ratio": model.rho * np.sqrt(diffusion / (jump + diffusion)) / base.rho})

            grid = np.round(np.arange(0.90, 1.1001, 0.005), 3)
            for second_moment in (1.0, 2.0):
                model = paper.add_volatility_jumps(base, intensity, share, second_moment)
                smiles += [{"figure": figure, "curve": label, "second_moment": second_moment, "x": a, "iv": b, "base": c}
                           for a, b, c in zip(grid, smile(model, grid), smile(base, grid))]
    return pd.DataFrame(rows), pd.DataFrame(smiles)


def autocorrelation() -> tuple[pd.DataFrame, pd.DataFrame]:
    lags = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    keep = 25
    steps = (lags * MC_STEPS / keep).round().astype(int)

    def one(seed):
        v = simulate_trend_variance(**TREND, years=MC_YEARS, paths=MC_PATHS, steps_per_year=MC_STEPS,
                                    rng=np.random.default_rng(seed), keep_every=keep)
        return np.array([np.mean(lag_correlation(v, int(s))) if s else 1.0 for s in steps])

    draws = np.array(Parallel(n_jobs=-3)(delayed(one)(s) for s in range(MC_SEEDS)))
    shape = {k: v for k, v in TREND.items() if k != "vbar"}
    table = pd.DataFrame({"lag": lags, "monte_carlo": draws.mean(axis=0), "std_error": draws.std(axis=0, ddof=1) / np.sqrt(MC_SEEDS),
                          "lyapunov": stationary_autocorrelation(lags, **TREND), "printed": paper.printed_autocorrelation(lags, **shape),
                          "corrected": paper.corrected_autocorrelation(lags, **shape), "one_factor": np.exp(-TREND["kappa"] * lags)})

    rng, rows = np.random.default_rng(1), []
    for _ in range(1000):
        kappa, kappa0 = rng.uniform(1.0, 10.0), rng.uniform(0.05, 0.9)
        p = {"kappa": kappa, "kappa0": kappa0, "sigma": rng.uniform(0.1, 1.0), "sigma0": rng.uniform(0.02, 0.5)}
        lag = rng.uniform(0.05, 5.0)
        exact = stationary_autocorrelation(lag, p["kappa"], p["kappa0"], 0.02, p["sigma"], p["sigma0"])[0]
        rows.append({**p, "lag": lag, "gap_printed": float(paper.printed_autocorrelation(lag, **p)) - exact,
                     "gap_corrected": float(paper.corrected_autocorrelation(lag, **p)) - exact})
    return table, pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    options = pd.read_csv(DATA / "options.csv")
    curves = Curves(pd.read_csv(DATA / "figure_curves.csv", dtype={"curve": str}))
    chain = chain_from_vols(options, paper.QUOTE_YEAR, paper.MODEL_YEAR, paper.RATE)

    recover_sv_curve(curves, chain).to_csv(OUT / "sv_curve.csv", index=False)
    recover_figure_6(curves).to_csv(OUT / "figure6.csv", index=False)

    table, smiles = jumpiness(curves)
    table.to_csv(OUT / "jumpiness.csv", index=False)
    smiles.to_csv(OUT / "jumpiness_smiles.csv", index=False)

    table, draws = autocorrelation()
    table.to_csv(OUT / "autocorrelation.csv", index=False)
    draws.to_csv(OUT / "autocorrelation_random.csv", index=False)
