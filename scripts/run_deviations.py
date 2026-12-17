from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump import paper

RESULTS = ROOT / "results"
DATA = ROOT / "data" / "spx1993"
OUT = RESULTS / "deviations"
CLOSE = 0.10


def read(*parts: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS.joinpath(*parts))


def parameter_table() -> pd.DataFrame:
    table = read("reproduction", "table1.csv")
    table = table[table.clock == 252].drop(columns="clock")
    table["relative_gap"] = (table.ours - table.paper) / table.paper.abs()

    profile = read("identification", "profiles.csv")
    point = profile[(profile.parameter == "rho_j") & (profile.value == -0.4)].iloc[0]
    fixed = {"rho": point.rho, "vbar": point.vbar, "kappa": point.kappa, "sigma": point.sigma, "lam": point.lam_c,
             "sig_y": point.sig_cy, "mu_v": point.mu_cv, "rho_j": point.rho_j, "sqrt_v0": 100.0 * np.sqrt(point.v0), "mse": point.mse}
    fixed["mubar"] = float(np.exp(point.mu_cy + 0.5 * point.sig_cy ** 2) / (1.0 - point.rho_j * point.mu_cv) - 1.0)

    table["ours_at_rho_j_fixed"] = [fixed[p] if m == "SVJJ" else np.nan for m, p in zip(table.model, table.parameter)]
    table["same_rounding"] = [round(o, paper.DECIMALS[p] if not (m == "SVJJ" and p == "sig_y") else 4) == round(v, 4)
                              for m, p, o, v in zip(table.model, table.parameter, table.ours, table.paper)]
    table["within_10_percent"] = table.relative_gap.abs() <= CLOSE
    return table


def figure_rows() -> dict[str, float]:
    clock = read("reproduction", "figure_clock.csv").set_index(["figure", "curve", "clock"]).rmse
    six = read("audit", "figure6.csv").set_index("change")
    jump = read("audit", "jumpiness.csv")
    used = jump[(jump.second_moment == 1.0) & (jump.drift_sign == -1.0)]
    right = jump[(jump.second_moment == 2.0) & (jump.drift_sign == -1.0)]

    return {"svjy_365": clock[2, "SVJ-Y", "365 / 365"], "svjy_252": clock[2, "SVJ-Y", "365 / 252"],
            "svjj_252": clock[2, "SVJJ", "365 / 252"], "svjy_318": clock[3, "SVJ-Y", "365 / 252"], "svjj_318": clock[3, "SVJJ", "365 / 252"],
            "sv_17": clock[2, "SV", "365 / 252"], "sv_318": clock[3, "SV", "365 / 252"],
            "fig4": clock[4, "0%", "252 / 252"], "fig5": clock[5, "0%", "252 / 252"], "fig4_365": clock[4, "0%", "365 / 365"], "fig5_365": clock[5, "0%", "365 / 365"], "fig45_jump": used.rmse.max(), "fig45_right": right.rmse.max(),
            "fig6_printed": six.rmse["Table I as printed"], "fig6_027": six.rmse["sigma of the SVJ-Y column"], "fig6_free": six.value["free sigma"]}


def maturity_errors(days: int = 318, figure: int = 3) -> dict[tuple[str, str], float]:
    smiles = read("reproduction", "smiles.csv")
    smiles = smiles[smiles.days == days]
    ours = smiles.assign(square=(smiles.model_vol - smiles.market_vol) ** 2).groupby("model").square.mean() ** 0.5

    options, curves = pd.read_csv(DATA / "options.csv"), pd.read_csv(DATA / "figure_curves.csv", dtype={"curve": str})
    market = options[options.days == days].iv.to_numpy()
    plotted = {name: float(np.sqrt(np.mean((part.iv.to_numpy() - market) ** 2)))
               for name, part in curves[curves.figure == figure].groupby("curve")}
    return {("ours", k): float(v) for k, v in ours.items()} | {("paper", k): v for k, v in plotted.items()}


def register(parameters: pd.DataFrame, figures: dict[str, float]) -> pd.DataFrame:
    rows = []

    def add(where, reproduced, printed, ours, cause, evidence):
        rows.append({"where": where, "reproduced": reproduced, "paper": printed, "ours": ours, "cause": cause, "evidence": evidence})

    markers = pd.read_csv(DATA / "markers.csv")
    noise = read("identification", "noise.csv").noise.iloc[0]
    add("Data, Fig. 1", "87 of 87", "file on a home page", "read from the scan of Figs. 1-3",
        "the file is no longer online", f"strikes on the 5-point grid; two readings of {int((markers.figure > 1).sum())} points differ by {noise:.3f} vol points")

    rounding = read("reproduction", "rounding.csv").set_index("model")
    other = read("reproduction", "discounting.csv")
    other["close"] = ((other.ours - other.paper) / other.paper).abs() <= CLOSE
    for name in ("SV", "SVJ-Y", "SVJJ"):
        part = parameters[parameters.model == name].set_index("parameter")
        count = f"{int(part.within_10_percent.sum())} of {len(part)}"
        worst = part.relative_gap.abs().idxmax()
        reached = f"the printed column, moved only within its rounding, reaches {rounding.mse_within_rounding[name]:.4f}"
        if name == "SVJJ":
            again = other[other.model == name].set_index("parameter")
            add("Table I, SVJJ", count, f"rho_J = {part.paper['rho_j']:.2f}, rho = {part.paper['rho']:.2f}, mu_v = {part.paper['mu_v']:.2f}",
                f"{part.ours['rho_j']:.2f}, {part.ours['rho']:.2f}, {part.ours['mu_v']:.3f}; same MSE", "flat objective along rho_J",
                f"{reached}; with the premium discounted on days/252 we get rho_J = {again.ours['rho_j']:.2f} and {int(again.close.sum())} of {len(again)}")
        else:
            add(f"Table I, {name}", count, f"MSE {part.paper['mse']:.4f}", f"MSE {part.ours['mse']:.4f}", "reading error",
                f"largest gap {100 * abs(part.relative_gap[worst]):.0f} % ({worst}); {reached}")

    vix = read("reproduction", "vix_check.csv").set_index("quote_year").index_like_vix
    add("Figs. 1-3, vol level", "yes, after the clock", "axis: implied volatility", "17 % below the annual vol of Table I",
        "quoted on days/252, model runs on days/365; not disclosed",
        f"SVJ-Y curve: RMSE {figures['svjy_252']:.2f} against {figures['svjy_365']:.2f}; VIX {paper.VIX_CLOSE} against {vix[252]:.1f} and {vix[365]:.1f}")

    curve = read("audit", "sv_curve.csv").set_index("source")
    add("Figs. 2-3, SV curve", "no", "SV of Table I", f"kappa {curve.kappa['plotted']:.1f}, sigma_v {curve.sigma['plotted']:.2f} fit the curve",
        "the curve belongs to other parameters", f"RMSE {curve.curve_rmse['plotted']:.3f} against {curve.curve_rmse['printed']:.2f} points")
    fits = maturity_errors()
    add("Claim on Fig. 3, 318 days", "no", f"price jumps help: {fits['paper', 'SV']:.2f} to {fits['paper', 'SVJ-Y']:.2f} vol points",
        f"almost no gain: {fits['ours', 'SV']:.2f} and {fits['ours', 'SVJ-Y']:.2f}", "follows from the wrong SV curve",
        f"volatility jumps do help there: {fits['ours', 'SVJJ']:.2f}")
    add("Figs. 4-6, clock", "yes, after the clock", "30-day smiles", "30 trading days, about 43 calendar days", "days/252 in the model as well; not disclosed",
        f"0 % curves: RMSE {figures['fig4']:.2f} and {figures['fig5']:.2f}, with 30/365 {figures['fig4_365']:.2f} and {figures['fig5_365']:.2f}")
    add("Figs. 4-5, labels", "6 of 6 curves", "jump share 15 %, 30 %", "26 %, 46 %; variance of V up by 15 %, 30 %",
        "variance of the jump used instead of its second moment",
        f"RMSE at most {figures['fig45_jump']:.2f} with the paper's definition, {figures['fig45_right']:.2f} with the right one")
    add("Fig. 6", "5 of 5 curves", "SVJJ of Table I", f"sigma_v = 0.27 instead of 0.14 (free fit {figures['fig6_free']:.3f})",
        "probably sigma_v of the SVJ-Y column", f"RMSE {figures['fig6_027']:.3f} against {figures['fig6_printed']:.2f} points; no other single parameter fits both sides")

    lag = read("audit", "autocorrelation.csv").set_index("lag").loc[1.0]
    add("Formula, p. 1368", "no", "autocorrelation of V", "a factor kappa/kappa_0 is missing", "misprint or algebra slip",
        f"one year, example: printed {lag.printed:.3f}, exact {lag.lyapunov:.3f}, simulated {lag.monte_carlo:.3f}")
    add("Formulas f^v and d, p. 1362", "yes", "0/0 at u = 0 and u = 1", "a common factor a cancelled", "removable singularity",
        "equals Runge-Kutta to 1e-14; three prices equal Broadie and Kaya (2006)")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    parameters = parameter_table()
    parameters.to_csv(OUT / "table1_numbers.csv", index=False)

    table = register(parameters, figure_rows())
    table.to_csv(OUT / "deviations.csv", index=False)
    print(parameters.round(4).to_string())
    print(table.to_string())
