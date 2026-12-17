from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump import paper
from affinejump.calibrate import MODEL_NAMES, chain_from_vols, fit, mse, vector, vega_weights, vol_errors
from affinejump.evaluate import fit_all

DATA = ROOT / "data" / "spx1993"
OUT = ROOT / "results" / "identification"
STARTS = {"SV": 24, "SVJ-Y": 60, "SVJJ": 80, "SVT": 16}
LIGHT = {"SV": 4, "SVJ-Y": 15, "SVJJ": 20, "SVT": 2}
PROFILES = {
    ("SVJJ", "rho_j"): np.round(np.arange(-3.0, 1.01, 0.2), 2),
    ("SVJJ", "sigma"): np.array([0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.20, 0.23, 0.27, 0.32, 0.38, 0.45]),
    ("SVJJ", "rho"): np.array([-0.99, -0.95, -0.9, -0.85, -0.8, -0.75, -0.7, -0.65, -0.6, -0.55, -0.5]),
    ("SVJJ", "mu_cv"): np.array([0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15, 0.2]),
    ("SVJJ", "lam_c"): np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3, 1.7]),
    ("SVJ-Y", "sigma"): np.array([0.1, 0.15, 0.2, 0.24, 0.27, 0.30, 0.34, 0.40, 0.48, 0.6]),
    ("SVJ-Y", "lam_y"): np.array([0.03, 0.05, 0.07, 0.09, 0.11, 0.14, 0.18, 0.25, 0.4]),
}
NOISE_REPS = 280
SPLIT_REPS = 140
JOBS = -3


def noise_level(markers: pd.DataFrame) -> float:
    wide = markers[markers.days.isin([17, 318])].copy()
    wide["source"] = np.where(wide.figure == 1, "overview", "detail")
    wide = wide.pivot_table(index=["days", "strike"], columns="source", values="iv")
    return float(np.sqrt(np.mean((wide.overview - wide.detail) ** 2)))


def profile_point(name, parameter, value, chain, best):
    fitted = fit(name, chain, starts=8, seed=3, fixed={parameter: float(value)}, warm=[vector(name, best[name].model)])
    return {"model": name, "parameter": parameter, "value": float(value), "mse": fitted.mse, **fitted.model.as_dict()}


def noise_rep(seed, options, level, warm):
    rng = np.random.default_rng(seed)
    moved = options.assign(iv=options.iv + level * rng.standard_normal(len(options)))
    chain = chain_from_vols(moved, paper.QUOTE_YEAR, paper.MODEL_YEAR, paper.RATE)
    rows = []
    for name in ("SV", "SVJ-Y", "SVJJ"):
        fitted = fit(name, chain, starts=3, seed=seed, warm=[warm[name]])
        rows.append({"rep": seed, "model": name, **paper.table_row(name, fitted.model, fitted.mse)})
    return rows


def held_out(train, chain, tag, label, seed):
    fits = fit_all(chain.subset(train), MODEL_NAMES, LIGHT, seed=seed)
    test = chain.subset(~train)
    return [{"scheme": tag, "fold": label, "model": name, "mse_train": fitted.mse, "mse_test": mse(fitted.model, test),
             "vol_rmse_test": float(np.sqrt(np.nanmean(vol_errors(fitted.model, test) ** 2))), "options": test.size}
            for name, fitted in fits.items()]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    options = pd.read_csv(DATA / "options.csv")
    level = noise_level(pd.read_csv(DATA / "markers.csv"))
    chain = chain_from_vols(options, paper.QUOTE_YEAR, paper.MODEL_YEAR, paper.RATE)

    best = fit_all(chain, MODEL_NAMES, STARTS)
    warm = {name: vector(name, best[name].model) for name in MODEL_NAMES}
    pd.DataFrame([{"model": n, "free_parameters": len(warm[n]), "mse": f.mse, "vol_rmse": float(np.sqrt(np.mean(vol_errors(f.model, chain) ** 2))),
                   **f.model.as_dict()} for n, f in best.items()]).to_csv(OUT / "best.csv", index=False)

    points = [(n, p, v) for (n, p), grid in PROFILES.items() for v in grid]
    pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(profile_point)(*point, chain, best) for point in points)).to_csv(OUT / "profiles.csv", index=False)
    print("profiles", flush=True)

    reps = Parallel(n_jobs=JOBS)(delayed(noise_rep)(s, options, level, warm) for s in range(NOISE_REPS))
    pd.DataFrame([row for rows in reps for row in rows]).assign(noise=level).to_csv(OUT / "noise.csv", index=False)
    print("noise", round(level, 4), flush=True)

    groups, rng = chain.groups, np.random.default_rng(5)
    days = sorted(options.days.unique())
    jobs = [(groups != g, "maturity", int(days[g])) for g in range(len(days))]
    jobs += [(rng.permutation(chain.size) < (chain.size + 1) // 2, "half of the strikes", r) for r in range(SPLIT_REPS)]
    parts = Parallel(n_jobs=JOBS)(delayed(held_out)(t, chain, tag, label, i) for i, (t, tag, label) in enumerate(jobs))
    pd.DataFrame([row for rows in parts for row in rows]).to_csv(OUT / "held_out.csv", index=False)
    print("held out", flush=True)

    weighted = vega_weights(chain)
    rows = []
    for loss, sample in (("price", chain), ("implied volatility", weighted)):
        fits = best if loss == "price" else fit_all(sample, MODEL_NAMES, STARTS)
        rows += [{"loss": loss, "model": n, "mse_price": mse(f.model, chain), "vol_rmse": float(np.sqrt(np.mean(vol_errors(f.model, chain) ** 2))),
                  **f.model.as_dict()} for n, f in fits.items()]
    pd.DataFrame(rows).to_csv(OUT / "loss_functions.csv", index=False)
    print("loss", flush=True)
