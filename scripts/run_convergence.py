from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from affinejump.evaluate import fit_all
from run_panel import DATA, OUT, STARTS, day_chain

NAMES = ["SV", "SVJ-Y", "SVJJ"]
EVERY = 9
TIMES = 5


def both(month: str, table: pd.DataFrame) -> list[dict]:
    chain, rows = day_chain(table, "settle"), []
    for times in (1, TIMES):
        fits = fit_all(chain, NAMES, {name: times * STARTS[name] for name in NAMES}, seed=times - 1)
        rows += [{"month": month, "times": times, "model": name, "mse": fits[name].mse} for name in NAMES]
    return rows


if __name__ == "__main__":
    options = pd.read_csv(DATA)
    first = {month: part for (month, leg), part in options.groupby(["month", "leg"]) if leg == "a"}
    months = sorted(first)[::EVERY]

    answers = Parallel(n_jobs=-3)(delayed(both)(m, first[m]) for m in months)
    table = pd.DataFrame([row for rows in answers for row in rows])
    table.to_csv(OUT / "convergence.csv", index=False)

    wide = table.pivot(index=["month", "times"], columns="model", values="mse")
    ratio = (wide["SVJJ"] / wide["SVJ-Y"]).unstack()
    change = np.abs(table.pivot(index=["month", "model"], columns="times", values="mse").pipe(lambda t: t[1] / t[TIMES] - 1))
    print(ratio.median().round(4).to_dict(), "largest change of an MSE", round(float(change.max()), 4))
