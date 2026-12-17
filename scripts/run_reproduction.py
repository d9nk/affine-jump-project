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
from affinejump.calibrate import chain_from_vols, discount_on_quote_clock, errors, fit, mse, vector, vol_errors
from affinejump.models import characteristic_double_jump
from affinejump.pricing import black_call, forward_calls, implied_vol, paper_call
from affinejump.simulate import monte_carlo_calls
from affinejump.transform import closed_form, runge_kutta

DATA = ROOT / "data" / "spx1993"
OUT = ROOT / "results" / "reproduction"
NAMES = ["SV", "SVJ-Y", "SVJJ"]
STARTS = {"SV": 28, "SVJ-Y": 140, "SVJJ": 280}
MC_PATHS = 200_000
MC_STEPS = 1000
MC_BATCHES = 8


def external_prices() -> pd.DataFrame:
    rows = []
    for name, change, strike, years, published in paper.BROADIE_KAYA:
        model = paper.table_model(name).with_(**change)
        price = float(paper_call(model, 100.0, strike, years, paper.RATE)[0])
        rows.append({"model": name, "years": years, "ours": price, "published": published, "gap": price - published})
    return pd.DataFrame(rows)


def ode_check() -> pd.DataFrame:
    v = np.array([0.1, 0.5, 1.0, 5.0, 20.0, 50.0, 100.0, 300.0])
    rows = []
    for name in NAMES:
        model = paper.table_model(name)
        chi = characteristic_double_jump(model, paper.RATE, 0.0)
        for days in (17, 318, 1825):
            for real in (0.0, 0.5, 1.0):
                u = real + 1j * v
                alpha, beta = runge_kutta(chi, np.stack([u, np.zeros_like(u)]), days / 365.0, 6000)
                exact_alpha, exact_beta = closed_form(model, u, days / 365.0, paper.RATE, 0.0)
                gap = np.abs(np.exp(alpha + beta[1] * model.v0) - np.exp(exact_alpha + exact_beta * model.v0)).max()
                rows.append({"model": name, "days": days, "re_u": real, "max_gap": float(gap)})
    return pd.DataFrame(rows)


def monte_carlo_check() -> pd.DataFrame:
    k = np.array([0.9, 1.0, 1.1])
    jobs = [(name, seed) for name in NAMES for seed in range(MC_BATCHES)]

    def one(name, seed):
        return monte_carlo_calls(paper.table_model(name), 0.25, k, MC_PATHS // MC_BATCHES, MC_STEPS, np.random.default_rng(1000 + seed))

    answers = Parallel(n_jobs=-2)(delayed(one)(*job) for job in jobs)
    rows = []
    for name in NAMES:
        batch = [a for (n, _), a in zip(jobs, answers) if n == name]
        mean = np.mean([b[0] for b in batch], axis=0)
        error = np.sqrt(np.sum([b[1] ** 2 for b in batch], axis=0)) / MC_BATCHES
        exact = forward_calls(paper.table_model(name), [0.25], [k], 400)[0]
        rows += [{"model": name, "moneyness": a, "transform": b, "monte_carlo": c, "std_error": d, "z": (c - b) / d}
                 for a, b, c, d in zip(k, exact, mean, error)]
    return pd.DataFrame(rows)


def figure_fit(curves: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for figure, days in ((2, 17), (3, 318)):
        for name in NAMES:
            part = curves[(curves.figure == figure) & (curves.curve == name)]
            for label, model_year, quote_year in (("365 / 365", 365, 365), ("365 / 252", 365, 252), ("252 / 252", 252, 252)):
                price = forward_calls(paper.table_model(name), [days / model_year], [part.x.to_numpy()], 300)[0]
                vol = 100.0 * implied_vol(price, 1.0, part.x.to_numpy(), days / quote_year)
                rows.append({"figure": figure, "curve": name, "clock": label, "rmse": float(np.sqrt(np.mean((vol - part.iv) ** 2)))})

    base = {4: ("0%", paper.table_model("SV")), 5: ("0%", paper.table_model("SVJ-Y"))}
    for figure, (curve, model) in base.items():
        part = curves[(curves.figure == figure) & (curves.curve == curve)]
        for label, model_year, quote_year in (("365 / 365", 365, 365), ("365 / 252", 365, 252), ("252 / 252", 252, 252)):
            price = forward_calls(model, [30 / model_year], [part.x.to_numpy()], 300)[0]
            vol = 100.0 * implied_vol(price, 1.0, part.x.to_numpy(), 30 / quote_year)
            rows.append({"figure": figure, "curve": curve, "clock": label, "rmse": float(np.sqrt(np.mean((vol - part.iv) ** 2)))})
    return pd.DataFrame(rows)


def best_fit(name: str, chain):
    pieces = Parallel(n_jobs=-2)(delayed(fit)(name, chain, starts=4, seed=s) for s in range(STARTS[name] // 4))
    return min(pieces, key=lambda f: f.mse), np.concatenate([p.starts for p in pieces])


def discounting(chain) -> pd.DataFrame:
    other, rows = discount_on_quote_clock(chain, paper.RATE, paper.QUOTE_YEAR, paper.MODEL_YEAR), []
    for name in NAMES:
        best, _ = best_fit(name, other)
        ours = paper.table_row(name, best.model, best.mse)
        rows += [{"model": name, "parameter": p, "ours": ours[p], "paper": value} for p, value in paper.TABLE_1[name].items()]
    return pd.DataFrame(rows)


def within_rounding(chain) -> pd.DataFrame:
    rows = []
    for name in NAMES:
        printed = {p: v for p, v in paper.TABLE_1[name].items() if p != "mse"}
        names, centre = list(printed), np.array(list(printed.values()))
        half = np.array([0.5 * 10.0 ** -(4 if p == "sig_y" and name == "SVJJ" else paper.DECIMALS[p]) for p in names])
        half = np.where(centre == 0.0001, 0.00004, half)

        def gaps(z):
            return errors(paper.table_model(name, dict(zip(names, centre + half * z))), chain, 200)

        result = least_squares(gaps, np.zeros(len(names)), bounds=(-1.0, 1.0))
        rows.append({"model": name, "mse_printed_digits": float(np.mean(gaps(np.zeros(len(names))) ** 2)),
                     "mse_within_rounding": float(np.mean(result.fun ** 2)), "paper_mse": paper.TABLE_1[name]["mse"]})
    return pd.DataFrame(rows)


def index_like_vix(options: pd.DataFrame, quote_year: float) -> float:
    totals = {}
    for days in (17, 45):
        part = options[options.days == days]
        k = (part.strike / part.forward).to_numpy()
        grid = np.linspace(k.min(), k.max(), 4001)
        call = black_call(1.0, grid, np.interp(grid, k, part.iv / 100.0), days / quote_year)
        otm = np.where(grid < 1.0, call - 1.0 + grid, call)
        totals[days] = 2.0 * np.trapezoid(otm / grid ** 2, grid)

    total = totals[17] + (totals[45] - totals[17]) * (30 - 17) / (45 - 17)
    return float(100.0 * np.sqrt(total * 365.0 / 30.0))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    options = pd.read_csv(DATA / "options.csv")
    curves = pd.read_csv(DATA / "figure_curves.csv", dtype={"curve": str})

    external_prices().to_csv(OUT / "external_prices.csv", index=False)
    ode_check().to_csv(OUT / "ode_check.csv", index=False)
    monte_carlo_check().to_csv(OUT / "monte_carlo.csv", index=False)
    figure_fit(curves).to_csv(OUT / "figure_clock.csv", index=False)

    clocks = {"252": chain_from_vols(options, 252.0, 365.0, paper.RATE), "365": chain_from_vols(options, 365.0, 365.0, paper.RATE)}
    pd.DataFrame([{"quote_year": year, "index_like_vix": index_like_vix(options, float(year)), "vix_close": paper.VIX_CLOSE}
                  for year in clocks]).to_csv(OUT / "vix_check.csv", index=False)

    table, params, fits = [], [], {}
    for clock, chain in clocks.items():
        for name in NAMES:
            best, starts = best_fit(name, chain)
            fits[clock, name] = best

            printed = paper.table_model(name)
            at_printed = mse(printed, chain)
            ours = paper.table_row(name, best.model, best.mse)
            params += [{"clock": clock, "model": name, "parameter": p, "ours": ours[p], "paper": value}
                       for p, value in paper.TABLE_1[name].items()]
            table.append({"clock": clock, "model": name, "mse": best.mse, "paper_mse": paper.TABLE_1[name]["mse"],
                          "mse_at_printed": at_printed, "vol_rmse": float(np.sqrt(np.mean(vol_errors(best.model, chain) ** 2))),
                          "feller": best.model.feller, "starts": len(starts),
                          "starts_at_optimum": int(np.sum(starts < 1.005 * starts.min()))})
            print(clock, name, round(best.mse, 5), flush=True)

    pd.DataFrame(table).to_csv(OUT / "fit_summary.csv", index=False)
    pd.DataFrame(params).to_csv(OUT / "table1.csv", index=False)

    chain = clocks["252"]
    discounting(chain).to_csv(OUT / "discounting.csv", index=False)
    within_rounding(chain).to_csv(OUT / "rounding.csv", index=False)

    smiles = []
    for name in NAMES:
        best = fits["252", name].model
        values = forward_calls(best, chain.taus, list(chain.moneyness), 300)
        for days, k, price, market in zip(sorted(options.days.unique()), chain.moneyness, values, chain.prices):
            smiles += [{"model": name, "days": int(days), "x": a, "model_vol": b, "market_vol": c} for a, b, c in zip(
                k, 100.0 * implied_vol(price, 1.0, k, days / 252.0), 100.0 * implied_vol(market, 1.0, k, days / 252.0))]
    pd.DataFrame(smiles).to_csv(OUT / "smiles.csv", index=False)
    pd.DataFrame([{"model": name, **dict(zip(range(10), vector(name, fits["252", name].model)))} for name in NAMES]).to_csv(
        OUT / "optimum.csv", index=False)
