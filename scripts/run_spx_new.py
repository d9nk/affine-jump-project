from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump import paper
from affinejump.calibrate import MODEL_NAMES, chain_from_vols, fit, mse, vol_errors
from affinejump.evaluate import cross_refit, fit_all, nested_starts
from affinejump.pricing import forward_calls, implied_vol

OUT = ROOT / "results" / "spx_new"
STARTS = {"SV": 28, "SVJ-Y": 210, "SVJJ": 280, "SVT": 14}
LIGHT = {"SV": 10, "SVJ-Y": 60, "SVJJ": 80, "SVT": 4}
CHUNK = 7
JOBS = -3


def best_fits(chain) -> dict:
    done = {}
    for name in MODEL_NAMES:
        seeds = range(STARTS[name] // CHUNK)
        pieces = Parallel(n_jobs=JOBS)(delayed(fit)(name, chain, starts=CHUNK, seed=s, warm=nested_starts(name, done, chain.level()))
                                       for s in seeds)
        done[name] = min(pieces, key=lambda f: f.mse)
    return cross_refit(done, chain)


def left_out(chain, group):
    train = chain.groups != group
    test = chain.subset(~train)
    fits = fit_all(chain.subset(train), MODEL_NAMES, LIGHT, seed=int(group))
    return [{"model": name, "group": int(group), "mse_test": mse(fitted.model, test),
             "vol_rmse_test": float(np.sqrt(np.nanmean(vol_errors(fitted.model, test) ** 2)))} for name, fitted in fits.items()]


def load_days() -> dict[str, pd.DataFrame]:
    new = pd.read_csv(ROOT / "data" / "spx_new" / "options.csv")
    old = pd.read_csv(ROOT / "data" / "spx1993" / "options.csv").assign(date="1993-11-02")
    old["iv"] = old.iv * np.sqrt(paper.MODEL_YEAR / paper.QUOTE_YEAR)
    return {"1993-11-02": old, **{date: part for date, part in new.groupby("date")}}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summary, smiles, folds = [], [], []

    for date, table in load_days().items():
        table = table.sort_values(["days", "strike"]).reset_index(drop=True)
        chain = chain_from_vols(table, 365.0, index_units=False)
        fits = best_fits(chain)

        for name, fitted in fits.items():
            prices = forward_calls(fitted.model, chain.taus, list(chain.moneyness), 200)
            vols = np.concatenate([100.0 * implied_vol(p, 1.0, k, t) for p, k, t in zip(prices, chain.moneyness, chain.taus)])
            inside = np.nan if "iv_bid" not in table or table.iv_bid.isna().all() else float(
                np.mean((vols >= table.iv_bid) & (vols <= table.iv_ask)))
            summary.append({"date": date, "model": name, "options": chain.size, "mse": fitted.mse, "rmse_pct_forward": float(np.sqrt(fitted.mse)),
                            "vol_rmse": float(np.sqrt(np.nanmean(vol_errors(fitted.model, chain) ** 2))), "inside_spread": inside,
                            "mubar": getattr(fitted.model, "mubar", np.nan), **fitted.model.as_dict()})
            smiles += [{"date": date, "model": name, "days": int(d), "x": x, "model_vol": a, "market_vol": b}
                       for d, x, a, b in zip(table.days, table.strike / table.forward, vols, table.iv)]

        parts = Parallel(n_jobs=JOBS)(delayed(left_out)(chain, g) for g in range(len(chain.taus)))
        folds += [{"date": date, **row} for rows in parts for row in rows]
        print(date, {n: round(f.mse, 6) for n, f in fits.items()}, flush=True)

    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(smiles).to_csv(OUT / "smiles.csv", index=False, float_format="%.6g")
    pd.DataFrame(folds).to_csv(OUT / "left_out.csv", index=False)
