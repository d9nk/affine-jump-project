from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump import paper
from affinejump.calibrate import FREE, chain_from_vols, errors, fit, vector
from affinejump.evaluate import nested_starts

DATA = ROOT / "data" / "spx1993"
OUT = ROOT / "results" / "identification"
PAIRS = [("SV", "SVJ-Y"), ("SVJ-Y", "SVJJ"), ("SV", "SVT")]
STARTS = {"SV": 3, "SVJ-Y": 5, "SVJJ": 8, "SVT": 0}
NORMAL_REPS = {"SVJ-Y": 280, "SVJJ": 280, "SVT": 70}
JOBS = -3


def simulated_ratio(null, rival, chain, prices, warm, seed):
    sample = chain.with_prices(prices)
    small = fit(null, sample, starts=STARTS[null], seed=seed, warm=[warm[null]])
    large = fit(rival, sample, starts=STARTS[rival], seed=seed, warm=[warm[rival]] + nested_starts(rival, {null: small}, sample.level()))
    return small.mse, min(large.mse, small.mse)


def bootstrap(null, rival, chain, best, warm) -> list[dict]:
    centre = chain.flat("prices") + errors(best[null].model, chain, 200) / chain.flat("scales")
    residual = chain.flat("prices") - centre
    observed = min(best[rival].mse, best[null].mse) / best[null].mse
    groups = chain.groups

    signs = np.array(list(itertools.product([1.0, -1.0], repeat=len(chain.taus))))
    clustered = [centre + residual * s[groups] for s in signs]

    rng = np.random.default_rng(11)
    spread = np.sqrt(best[null].mse * chain.size / (chain.size - len(warm[null])))
    normal = [centre + spread * rng.standard_normal(chain.size) / chain.flat("scales") for _ in range(NORMAL_REPS[rival])]

    rows = []
    for scheme, samples in (("maturity signs", clustered), ("independent normal", normal)):
        pairs = Parallel(n_jobs=JOBS)(delayed(simulated_ratio)(null, rival, chain, p, warm, i) for i, p in enumerate(samples))
        ratios = np.array([b / a for a, b in pairs])
        hits = int(np.sum(ratios <= observed * (1 + 1e-3)))
        exact = scheme == "maturity signs"
        rows.append({"null": null, "rival": rival, "scheme": scheme, "observed_ratio": observed, "reps": len(ratios),
                     "median_ratio": float(np.median(ratios)), "q05_ratio": float(np.quantile(ratios, 0.05)),
                     "p": hits / len(ratios) if exact else (1 + hits) / (1 + len(ratios))})
    return rows


if __name__ == "__main__":
    options = pd.read_csv(DATA / "options.csv")
    chain = chain_from_vols(options, paper.QUOTE_YEAR, paper.MODEL_YEAR, paper.RATE)
    table = pd.read_csv(OUT / "best.csv").set_index("model")
    best = {name: fit(name, chain, starts=0, warm=[table.loc[name, FREE[name]].to_numpy(float)]) for name in table.index}
    warm = {name: vector(name, fitted.model) for name, fitted in best.items()}

    rows = []
    for null, rival in PAIRS:
        rows += bootstrap(null, rival, chain, best, warm)
        print(null, rival, [round(r["p"], 4) for r in rows[-2:]], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "bootstrap.csv", index=False)
