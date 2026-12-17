from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump.calibrate import MODEL_NAMES, chain_from_vols, mse, vol_errors
from affinejump.evaluate import fit_all, split_errors, update_state

DATA = ROOT / "data" / "moex" / "options.csv"
OUT = ROOT / "results" / "panel"
STARTS = {"SV": 8, "SVJ-Y": 30, "SVJJ": 40, "SVT": 6}
SPLIT_STARTS = {"SV": 4, "SVJ-Y": 12, "SVJJ": 16, "SVT": 2}


def day_chain(table: pd.DataFrame, price: str):
    part = table.rename(columns={f"iv_{price}": "iv"})
    return chain_from_vols(part[part.iv.notna()], 365.0, index_units=False)


def one_month(month: str, first: pd.DataFrame, second: pd.DataFrame, price: str, names: list[str]) -> list[dict]:
    today, tomorrow = day_chain(first, price), day_chain(second, price)
    fits = fit_all(today, names, STARTS)

    position = np.concatenate([np.arange(len(k)) for k in today.moneyness])
    halves = [split_errors(names, today, position % 2 == side, SPLIT_STARTS, seed=1) for side in (0, 1)]

    rows = []
    for name in names:
        model = fits[name].model
        held = np.concatenate([half[name] for half in halves])
        updated = update_state(name, model, tomorrow)

        rows.append({"month": month, "date": first.date.iloc[0], "next_date": second.date.iloc[0], "model": name,
                     "options": today.size, "maturities": len(today.taus), "level": 100.0 * np.sqrt(today.level()),
                     "mse": fits[name].mse, "vol_rmse": float(np.sqrt(np.nanmean(vol_errors(model, today) ** 2))),
                     "mse_held": float(np.mean(held ** 2)), "mse_next": mse(model, tomorrow), "mse_next_state": updated.mse,
                     "mubar": getattr(model, "mubar", np.nan), **model.as_dict()})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--price", choices=["settle", "vwap"], default="settle")
    args = parser.parse_args()

    names = MODEL_NAMES if args.price == "settle" else ["SV", "SVJ-Y", "SVJJ"]
    OUT.mkdir(parents=True, exist_ok=True)
    options = pd.read_csv(DATA)
    legs = {key: part for key, part in options.groupby(["month", "leg"])}
    months = sorted({m for m, _ in legs if (m, "a") in legs and (m, "b") in legs})

    answers = Parallel(n_jobs=-3, verbose=5)(delayed(one_month)(m, legs[m, "a"], legs[m, "b"], args.price, names) for m in months)
    pd.DataFrame([row for rows in answers for row in rows]).to_csv(OUT / f"daily_{args.price}.csv", index=False, float_format="%.8g")
