from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump import paper
from affinejump.inference import break_test, hac_mean_test, holm, sign_test

RESULTS = ROOT / "results"
OUT = RESULTS / "hypotheses"
PAPER_RATIO = paper.TABLE_1["SVJJ"]["mse"] / paper.TABLE_1["SVJ-Y"]["mse"]
BREAK = "2022-03"
ACTIVE = 1e-3
RUNS = 12

FORMULAS = "Formulas (simulation)"
DAY = "2 November 1993, 87 options"
PANEL = "RTS options, 201 months"


def read(*parts: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS.joinpath(*parts))


def row(topic: str, claim: str, null: str, test: str, observed: str, p: float, kind: str = "difference") -> dict:
    return {"topic": topic, "kind": kind, "claim": claim, "null_hypothesis": null, "test": test, "observed": observed, "p": float(p)}


def ratio(table: pd.DataFrame, column: str, top: str, bottom: str) -> np.ndarray:
    wide = table.pivot(index="month", columns="model", values=column)
    return (wide[top] / wide[bottom]).to_numpy()


def formulas() -> list[dict]:
    prices = read("reproduction", "monte_carlo.csv")
    chi2 = float((prices.z ** 2).sum())
    table = read("audit", "autocorrelation.csv").set_index("lag").loc[1.0]

    rows = [row(FORMULAS, "Transform prices agree with simulation", "transform price = simulated price", "chi-square, 9 prices",
                f"largest z = {prices.z.abs().max():.1f}", stats.chi2.sf(chi2, len(prices)), "check")]
    for label, claim, kind in (("printed", "Printed autocorrelation (p. 1368) is wrong", "difference"),
                               ("corrected", "Corrected autocorrelation agrees with simulation", "check")):
        t = (table.monte_carlo - table[label]) / table.std_error
        rows.append(row(FORMULAS, claim, f"{label} formula = simulated value", "t-test, 12 independent runs, lag 1 year",
                        f"formula {table[label]:.3f}, simulation {table.monte_carlo:.3f}", 2.0 * stats.t.sf(abs(t), RUNS - 1), kind))
    return rows


def one_day() -> list[dict]:
    table = read("identification", "bootstrap.csv")
    names = {("SV", "SVJ-Y"): "Price jumps improve the 1993 fit", ("SVJ-Y", "SVJJ"): "Volatility jumps improve the 1993 fit",
             ("SV", "SVT"): "A second volatility factor improves the 1993 fit"}
    rows = []
    for (null, rival), claim in names.items():
        part = table[(table.null == null) & (table.rival == rival)].set_index("scheme")
        main = part.loc["maturity signs"]
        rows.append(row(DAY, claim, f"{null} is the true model", "bootstrap, 64 sign patterns of 6 maturities",
                        f"MSE ratio {main.observed_ratio:.2f}; with independent errors p = {part.p['independent normal']:.3f}", main.p))
    return rows


def panel() -> list[dict]:
    table = read("panel", "daily_settle.csv")
    rows = []

    def mean_test(claim, source, column, top, bottom):
        values = ratio(source, column, top, bottom)
        test = hac_mean_test(np.log(values))
        rows.append(row(PANEL, claim, f"mean log MSE ratio {top} / {bottom} = 0", "t-test, Newey-West errors, 4 lags",
                        f"median ratio {np.median(values):.3f}, geometric mean {np.exp(test['mean']):.3f}" + (" (worse)" if test["mean"] > 0 else ""), test["p"]))

    mean_test("Price jumps improve next-day pricing", table, "mse_next", "SVJ-Y", "SV")
    mean_test("Volatility jumps improve held-out strikes", table, "mse_held", "SVJJ", "SVJ-Y")
    mean_test("Volatility jumps improve next-day pricing", table, "mse_next", "SVJJ", "SVJ-Y")
    mean_test("The same with volatility re-estimated next day", table, "mse_next_state", "SVJJ", "SVJ-Y")
    trades = read("panel", "daily_vwap.csv")
    mean_test("Volatility jumps improve next-day pricing, trade prices", trades, "mse_next", "SVJJ", "SVJ-Y")
    mean_test("Price jumps improve next-day pricing, trade prices", trades, "mse_next", "SVJ-Y", "SV")
    mean_test("A second factor improves SV next day, volatility re-estimated", table, "mse_next_state", "SVT", "SV")
    mean_test("A second factor beats price jumps there", table, "mse_next_state", "SVT", "SVJ-Y")

    share = sign_test(PAPER_RATIO - ratio(table, "mse", "SVJJ", "SVJ-Y"))
    rows.append(row(PANEL, "The paper's 42 % gain is not typical", "a gain of 42 % or more in half of the months", "exact sign test",
                    f"{100 * share['share']:.0f} % of months", share["p"]))

    jumps = table[table.model == "SVJJ"].set_index("month")
    active = jumps.index[jumps.mu_cv > ACTIVE]
    sigma = table.pivot(index="month", columns="model", values="sigma").loc[active]
    share = sign_test(sigma["SVJ-Y"] - sigma["SVJJ"])
    rows.append(row(PANEL, "Volatility jumps lower the diffusive vol of vol", "falls in half of the months", "exact sign test",
                    f"falls in {100 * share['share']:.0f} % of {share['n']} months in which volatility jumps", share["p"]))

    share = sign_test(-jumps.rho_j[active])
    rows.append(row(PANEL, "Price falls when volatility jumps", "jump slope negative in half of the months", "exact sign test",
                    f"negative in {100 * share['share']:.0f} % of {share['n']} months in which volatility jumps", share["p"]))

    months = np.sort(table.month.unique())
    next_day = np.log(ratio(table, "mse_next", "SVJJ", "SVJ-Y"))
    test = break_test(next_day)
    rows.append(row(PANEL, "The next-day gain has a structural break", "no break at an unknown date", "sup-F, 9,999 block permutations",
                    f"largest F = {test['sup_f']:.1f} at {months[test['cut']]}", test["p"]))

    late = months >= BREAK
    test = stats.mannwhitneyu(next_day[late], next_day[~late])
    rows.append(row(PANEL, "The next-day gain changed after February 2022", "same distribution before and after", "Mann-Whitney",
                    f"median ratio {np.exp(np.median(next_day[~late])):.3f} before, {np.exp(np.median(next_day[late])):.3f} after", test.pvalue))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(formulas() + one_day() + panel())
    claims = table.kind == "difference"
    table.loc[claims, "p_holm"] = holm(table.p[claims])
    table.to_csv(OUT / "hypotheses.csv", index=False)
    print(table[["claim", "observed", "p", "p_holm"]].to_string())
