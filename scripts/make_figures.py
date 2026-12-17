from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affinejump import paper
from affinejump.pricing import forward_calls, implied_vol

DATA = ROOT / "data" / "spx1993"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
GREY, RULE, GRID = "#c3c2b7", "#d03b3b", "#e1e0d9"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
COLOR = {"SV": ORANGE, "SVJ-Y": AQUA, "SVJJ": BLUE, "SVT": VIOLET}
DASH = {"SV": (0, (6, 3)), "SVJ-Y": (0, (6, 2, 1.2, 2)), "SVJJ": "-", "SVT": (0, (2, 1.5))}
MARKER = {17: "D", 45: "o", 80: "v", 136: "+", 227: "x", 318: "*"}
CORRELATIONS = {"1.0": 1.0, "0.5": 0.5, "0": 0.0, "-0.5": -0.5, "-1.0": -1.0}
RAMP = ["#9dc8f7", "#6aabf1", "#2a78d6", "#1757ac", "#0e3d7e"]
T30 = 30.0 / 252.0

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9.5,
    "axes.edgecolor": GREY, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": INK2, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "lines.linewidth": 2.0, "lines.markersize": 6.5,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


def read(*parts: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS.joinpath(*parts))


def curves(figure: int) -> pd.DataFrame:
    table = pd.read_csv(DATA / "figure_curves.csv", dtype={"curve": str})
    return table[table.figure == figure]


def save(fig, name: str) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / name, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"reports/{name}")


def smile(model, x, model_years: float = T30, quote_years: float = T30) -> np.ndarray:
    price = forward_calls(model, [model_years], [np.asarray(x, float)], 300)[0]
    return 100.0 * implied_vol(price, 1.0, x, quote_years)


def figure1() -> None:
    options = pd.read_csv(DATA / "options.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for days, part in options.groupby("days"):
        ax.plot(part.strike / part.forward, part.iv, marker=MARKER[days], color=INK, linewidth=0.9, markersize=6,
                markerfacecolor="none", label=f"{days} days")
    ax.set(xlim=(0.6, 1.2), ylim=(6, 24), xlabel="Moneyness = Strike/Futures", ylabel="Black-Scholes Implied Vol (%)")
    ax.legend(loc="upper right")
    save(fig, "fig1.png")


def figure2_3() -> None:
    table = read("reproduction", "smiles.csv")
    for figure, days, xlim, ylim in ((2, 17, (0.9, 1.04), (6, 20)), (3, 318, (0.6, 1.2), (7, 16))):
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        part = table[table.days == days]
        market = part[part.model == "SV"]
        ax.plot(market.x, market.market_vol, linestyle="", marker=MARKER[days], color=INK, markerfacecolor="white", label="Market", zorder=5)
        for name in ("SV", "SVJ-Y", "SVJJ"):
            line = part[part.model == name]
            ax.plot(line.x, line.model_vol, color=COLOR[name], linestyle=DASH[name], label=name)
        ax.set(xlim=xlim, ylim=ylim, xlabel="Moneyness = Strike/Futures", ylabel="Black-Scholes Implied Vol (%)")
        ax.legend(loc="upper right")
        save(fig, f"fig{figure}.png")


def figure4_5() -> None:
    x = np.round(np.arange(0.90, 1.1001, 0.005), 3)
    for figure, name, intensity, ylim in ((4, "SV", 0.10, (7, 17)), (5, "SVJ-Y", 0.11, (6, 18))):
        base = paper.table_model(name)
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        for share, color, dash in ((0.0, INK, "-"), (0.15, ORANGE, DASH["SV"]), (0.30, BLUE, DASH["SVJ-Y"])):
            model = base if share == 0.0 else paper.add_volatility_jumps(base, intensity, share, 1.0)
            label = f"{share:.0%}"
            ax.plot(x, smile(model, x), color=color, linestyle=dash, label=f"Vol jumpiness = {label}")
            printed = curves(figure)
            printed = printed[printed.curve == label]
            ax.plot(printed.x, printed.iv, linestyle="", marker="o", markersize=4, color=color, markerfacecolor="white")
        ax.plot([], [], linestyle="", marker="o", markersize=4, color=INK2, markerfacecolor="white", label="read from the paper")
        ax.set(xlim=(0.9, 1.15), ylim=ylim, xlabel="Moneyness = Strike/Future", ylabel="Black-Scholes Implied Volatility (%)")
        ax.legend(loc="upper right")
        save(fig, f"fig{figure}.png")


def figure6() -> None:
    x = np.round(np.arange(0.90, 1.1001, 0.005), 3)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    for ax, sigma, title in ((axes[0], 0.14, r"Table I as printed: $\sigma_v$ = 0.14"),
                             (axes[1], 0.27, r"$\sigma_v$ = 0.27, the SVJ-Y column")):
        base = paper.table_model("SVJJ").with_(sigma=sigma)
        gaps = []
        for (label, rho), color in zip(CORRELATIONS.items(), RAMP):
            ax.plot(x, smile(paper.with_jump_correlation(base, rho), x), color=color, linewidth=1.8)
            part = curves(6)
            part = part[part.curve == label]
            ax.plot(part.x, part.iv, linestyle="", marker="o", markersize=4.5, color=color, markerfacecolor="white")
            gaps.append(smile(paper.with_jump_correlation(base, rho), part.x.to_numpy()) - part.iv.to_numpy())
        ax.set_title(f"{title}, RMSE {np.sqrt(np.mean(np.concatenate(gaps) ** 2)):.2f}")
        ax.set(xlim=(0.9, 1.15), ylim=(6, 20), xlabel="Moneyness = Strike/Future")
    for (label, rho), color, level in zip(CORRELATIONS.items(), RAMP, (10.1, 9.35, 8.65, 7.9, 7.15)):
        axes[1].annotate(f"Corr={label}", (1.107, level), fontsize=8.5, color=INK2, va="center")
    axes[0].set_ylabel("Black-Scholes Implied Vol. (%)")
    axes[0].plot([], [], linestyle="", marker="o", markersize=4.5, color=BLUE, markerfacecolor="white", label="read from the paper's Fig. 6")
    axes[0].plot([], [], color=BLUE, label="our transform")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig6.png")


def jump_path() -> None:
    rng, steps = np.random.default_rng(4), 252
    model = paper.table_model("SVJJ")
    h, jump_at = 1.0 / steps, 150
    price, variance = np.zeros(steps + 1), np.full(steps + 1, model.v0)
    for i in range(steps):
        z = rng.standard_normal(2) * np.sqrt(h)
        v = max(variance[i], 0.0)
        price[i + 1] = price[i] + (paper.RATE - 0.5 * v) * h + np.sqrt(v) * z[0]
        variance[i + 1] = v + model.kappa * (model.vbar - v) * h + model.sigma * np.sqrt(v) * (model.rho * z[0] + np.sqrt(1 - model.rho ** 2) * z[1])
        if i + 1 == jump_at:
            variance[i + 1] += model.mu_cv
            price[i + 1] += model.mu_cy + model.rho_j * model.mu_cv

    days = np.arange(steps + 1)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.4), sharex=True)
    for ax, values, color, label in ((axes[0], 100 * np.exp(price), INK, "index level"),
                                     (axes[1], 100 * np.sqrt(np.maximum(variance, 0)), BLUE, r"volatility $\sqrt{V}$, %")):
        ax.plot(days[:jump_at], values[:jump_at], color=color, linewidth=1.5)
        ax.plot(days[jump_at:], values[jump_at:], color=color, linewidth=1.5)
        ax.plot([jump_at - 1, jump_at], values[jump_at - 1:jump_at + 1], color=RULE, linewidth=2.2)
        ax.set_ylabel(label)
    axes[0].set_title("SVJJ, one simulated year with one joint jump")
    axes[1].set_xlabel("trading days")
    axes[0].annotate("price jumps down", (jump_at + 5, 107), fontsize=8.5, color=INK2)
    axes[1].annotate("volatility jumps up,\nthen decays", (jump_at + 28, 19.5), fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, "jump_path.png")


def sv_curve() -> None:
    options = pd.read_csv(DATA / "options.csv")
    plotted = read("audit", "sv_curve.csv").set_index("source").loc["plotted"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
    for ax, figure, days in ((axes[0], 2, 17), (axes[1], 3, 318)):
        part = options[options.days == days]
        x = np.linspace((part.strike / part.forward).min(), (part.strike / part.forward).max(), 60)
        line = curves(figure)
        line = line[line.curve == "SV"]
        other = paper.table_model("SV").with_(kappa=plotted.kappa, vbar=plotted.vbar, sigma=plotted.sigma, rho=plotted.rho, v0=plotted.v0)

        ax.plot(part.strike / part.forward, part.iv, linestyle="", marker="D", markersize=5, color=GREY, label="Market")
        ax.plot(x, smile(paper.table_model("SV"), x, days / 365, days / 252), color=ORANGE, label="SV of Table I")
        ax.plot(x, smile(other, x, days / 365, days / 252), color=BLUE, label=rf"SV, $\kappa$ = {plotted.kappa:.1f}, $\sigma_v$ = {plotted.sigma:.2f}")
        ax.plot(line.x, line.iv, linestyle="", marker="o", color=INK, markerfacecolor="white", markersize=5.5, label=f"SV curve read from Fig. {figure}")
        ax.set_title(f"{days} days")
        ax.set_xlabel("Moneyness = Strike/Futures")
    axes[0].set_ylabel("Implied volatility (%)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "sv_curve.png")


def clock() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), width_ratios=[1.7, 1])
    part = curves(2)
    part = part[part.curve == "SVJ-Y"]
    model = paper.table_model("SVJ-Y")
    x = np.linspace(part.x.min(), part.x.max(), 60)

    ax = axes[0]
    ax.plot(x, smile(model, x, 17 / 365, 17 / 365), color=ORANGE, label="Table I, vol quoted on days/365")
    ax.plot(x, smile(model, x, 17 / 365, 17 / 252), color=BLUE, label="Table I, vol quoted on days/252")
    ax.plot(part.x, part.iv, linestyle="", marker="o", color=INK, markerfacecolor="white", label="SVJ-Y curve read from Fig. 2")
    ax.set_title("SVJ-Y, 17 days: Table I against the paper's own curve")
    ax.set(xlabel="Moneyness = Strike/Futures", ylabel="Implied volatility (%)", ylim=(6, 24))
    ax.legend(loc="upper right")

    check = read("reproduction", "vix_check.csv")
    values = [check.vix_close.iloc[0], check.loc[check.quote_year == 252, "index_like_vix"].iloc[0],
              check.loc[check.quote_year == 365, "index_like_vix"].iloc[0]]
    ax = axes[1]
    bars = ax.barh(["VIX close,\n2 Nov 1993", "Fig. 1 on\ndays/252", "Fig. 1 on\ndays/365"], values, color=[INK2, BLUE, ORANGE], height=0.55)
    ax.bar_label(bars, fmt="%.1f", padding=4, color=INK, fontsize=9.5)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("30-day volatility index from the smiles")
    ax.set(xlim=(0, 14), xlabel="volatility points")
    fig.tight_layout()
    save(fig, "clock.png")


def autocorrelation() -> None:
    table = read("audit", "autocorrelation.csv")
    lags = np.linspace(0, 4, 200)
    shape = {"kappa": 4.0, "kappa0": 0.5, "sigma": 0.3, "sigma0": 0.1}

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.plot(lags, paper.corrected_autocorrelation(lags, **shape), color=BLUE, label=r"with the factor $\kappa/\kappa_0$")
    ax.plot(lags, paper.printed_autocorrelation(lags, **shape), color=ORANGE, linestyle=DASH["SV"], label="printed formula, p. 1368")
    ax.plot(lags, np.exp(-shape["kappa"] * lags), color=GREY, linewidth=1.5, label="one-factor model")
    ax.errorbar(table.lag, table.monte_carlo, yerr=1.96 * table.std_error, fmt="o", color=INK, markersize=5, markerfacecolor="white",
                linewidth=1, label="simulation")
    ax.set(xlabel=r"lag $\Delta$, years", ylabel=r"corr($V_t$, $V_{t+\Delta}$)", xlim=(-0.05, 4.1), ylim=(-0.02, 1.03))
    ax.legend(loc="upper right")
    save(fig, "autocorrelation.png")


def jumpiness() -> None:
    table = read("audit", "jumpiness_smiles.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    part = table[(table.figure == 4) & (table.curve == "30%")]
    for moment, color, label in ((1.0, ORANGE, r"paper: $\lambda\mu_v^2$, true share 46 %"), (2.0, BLUE, r"corrected: $2\lambda\mu_v^2$, true share 30 %")):
        line = part[part.second_moment == moment]
        ax.plot(line.x, line.iv - line.base, color=color, label=label, linestyle=DASH["SV"] if moment == 1.0 else "-")
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set(xlabel="Moneyness = Strike/Future", ylabel="change of implied volatility, points")
    ax.legend(loc="upper left")
    save(fig, "jumpiness.png")


def profiles() -> None:
    table = read("identification", "profiles.csv")
    best = read("identification", "best.csv").set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), sharey=True)
    panels = (("rho_j", r"jump slope $\rho_J$", -0.38), ("sigma", r"diffusive vol of vol $\sigma_v$", 0.14), ("mu_cv", r"mean volatility jump $\mu_{c,v}$", 0.05))
    for ax, (name, label, printed) in zip(axes, panels):
        part = table[(table.model == "SVJJ") & (table.parameter == name)].sort_values("value")
        ax.axhspan(0, 1.1 * best.mse["SVJJ"], color=BLUE, alpha=0.08, linewidth=0)
        ax.axhline(best.mse["SVJ-Y"], color=AQUA, linewidth=1.4, linestyle=DASH["SVJ-Y"])
        ax.plot(part.value, part.mse, color=BLUE, marker="o", markersize=4)
        ax.axvline(printed, color=RULE, linewidth=1.2)
        ax.annotate("Table I", (printed, 0.0093), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2)
        ax.set(xlabel=label, ylim=(0.0035, 0.0098))
    axes[0].annotate("SVJ-Y optimum", (axes[0].get_xlim()[0], best.mse["SVJ-Y"]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK2)
    axes[0].annotate("within 10 % of the SVJJ optimum", (axes[0].get_xlim()[0], 1.1 * best.mse["SVJJ"]), xytext=(4, 3), textcoords="offset points",
                     fontsize=8, color=INK2)
    axes[0].set_ylabel("MSE, other parameters refitted")
    fig.tight_layout()
    save(fig, "profiles.png")


def held_out() -> None:
    table = read("identification", "held_out.csv")
    names = ["SV", "SVT", "SVJ-Y", "SVJJ"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))

    part = table[table.scheme == "maturity"]
    days = sorted(part.fold.unique())
    for j, name in enumerate(names):
        values = part[part.model == name].set_index("fold").mse_test.reindex(days)
        axes[0].plot(range(len(days)), np.sqrt(values), color=COLOR[name], marker="o", markersize=5, linestyle=DASH[name], label=name)
    axes[0].set_xticks(range(len(days)), [f"{d}" for d in days])
    axes[0].set_title("One maturity left out")
    axes[0].set(xlabel="maturity left out, days", ylabel="RMSE on it, index points")
    axes[0].legend(loc="upper left")

    part = table[table.scheme != "maturity"].pivot(index="fold", columns="model", values="mse_test")
    ratio = np.sort((part["SVJJ"] / part["SVJ-Y"]).to_numpy())
    axes[1].hist(ratio, bins=np.arange(0, 2.01, 0.1), color=BLUE, edgecolor="white", linewidth=1.5)
    axes[1].axvline(1.0, color=INK2, linewidth=1.2)
    axes[1].set_title("Half of the strikes left out")
    axes[1].set(xlabel="held-out MSE, SVJJ / SVJ-Y", ylabel="random splits")
    fig.tight_layout()
    save(fig, "held_out.png")


def panel() -> None:
    table = read("panel", "daily_settle.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.0), width_ratios=[1.0, 1.35])

    ax, steps = axes[0], [("mse", "same day"), ("mse_held", "held-out\nstrikes"), ("mse_next_state", "next day,\nvol updated"), ("mse_next", "next day")]
    for pair, color, offset in ((("SVJ-Y", "SV"), AQUA, -0.13), (("SVJJ", "SVJ-Y"), BLUE, 0.13)):
        for i, (column, _) in enumerate(steps):
            wide = table.pivot(index="month", columns="model", values=column)
            low, middle, high = np.quantile(wide[pair[0]] / wide[pair[1]], [0.25, 0.5, 0.75])
            ax.plot([i + offset] * 2, [low, high], color=color, linewidth=5, alpha=0.35, solid_capstyle="round")
            ax.plot(i + offset, middle, "o", color=color, markersize=8, markeredgecolor="white", label=f"{pair[0]} / {pair[1]}" if i == 0 else None)
            ax.annotate(f"{middle:.2f}", (i + offset, middle), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK)
    ax.axhline(1.0, color=INK2, linewidth=1)
    ax.axhline(0.0041 / 0.0071, color=RULE, linewidth=1.2, zorder=1)
    ax.annotate("paper, one day, SVJJ / SVJ-Y: 0.58", (3.55, 0.555), fontsize=8.5, color=INK2, va="top", ha="right")
    ax.set_xticks(range(len(steps)), [label for _, label in steps])
    ax.set(ylabel="ratio of MSE, median and quartiles", ylim=(0.2, 1.25), xlim=(-0.5, 3.6))
    ax.set_title("What each jump adds, 201 months of RTS options")
    ax.legend(loc="lower right")

    ax = axes[1]
    wide = {c: table.pivot(index="month", columns="model", values=c) for c in ("mse", "mse_next")}
    dates = pd.to_datetime(wide["mse"].index)
    ax.plot(dates, wide["mse"]["SVJJ"] / wide["mse"]["SVJ-Y"], linestyle="", marker="o", markersize=4, color=BLUE, alpha=0.75, label="same day")
    ax.plot(dates, wide["mse_next"]["SVJJ"] / wide["mse_next"]["SVJ-Y"], linestyle="", marker="o", markersize=4, color=ORANGE, alpha=0.75, label="next day")
    ax.axhline(1.0, color=INK2, linewidth=1)
    ax.axhline(0.0041 / 0.0071, color=RULE, linewidth=1.2)
    for day, label in (("2014-03-01", "Crimea"), ("2020-03-01", "Covid"), ("2022-02-24", "Feb 2022")):
        ax.axvline(pd.Timestamp(day), color=GREY, linewidth=1, linestyle=(0, (3, 2)))
        ax.annotate(label, (pd.Timestamp(day), 1.56), xytext=(3, 0), textcoords="offset points", fontsize=8, color=INK2, va="top")
    ax.set(ylabel="MSE ratio, SVJJ / SVJ-Y", ylim=(0, 1.6))
    ax.set_title("The gain from volatility jumps, month by month")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save(fig, "panel.png")


def volatility_of_volatility() -> None:
    table = read("panel", "daily_settle.csv")
    wide = table.pivot(index="month", columns="model", values="sigma")
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    limits = (0.02, 9.0)
    ax.plot(limits, limits, color=GREY, linewidth=1)
    ax.plot(wide["SVJ-Y"], wide["SVJJ"], linestyle="", marker="o", markersize=5, color=BLUE, alpha=0.6, label="RTS options, 201 months")
    ax.plot(0.27, 0.14, linestyle="", marker="D", markersize=8, color=RULE, label="Table I, 2 Nov 1993")
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits, xlabel=r"$\sigma_v$ without volatility jumps (SVJ-Y)", ylabel=r"$\sigma_v$ with volatility jumps (SVJJ)")
    ax.legend(loc="upper left")
    save(fig, "sigma_v.png")


def spx_days() -> None:
    table, folds = read("spx_new", "summary.csv"), read("spx_new", "left_out.csv")
    names, dates = ["SV", "SVT", "SVJ-Y", "SVJJ"], sorted(table.date.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), sharey=True)
    for ax, frame, column, title in ((axes[0], table, "vol_rmse", "Fitted to all options"), (axes[1], folds, "vol_rmse_test", "One maturity left out, mean of six")):
        for j, name in enumerate(names):
            values = [frame[(frame.date == d) & (frame.model == name)][column].mean() for d in dates]
            bars = ax.bar(np.arange(len(dates)) + (j - 1.5) * 0.2, values, width=0.18, color=COLOR[name], label=name)
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, color=INK2, padding=2)
        ax.set_xticks(range(len(dates)), [pd.Timestamp(d).strftime("%-d %b %Y") for d in dates])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("RMSE, implied volatility points")
    axes[0].legend(loc="upper right", ncol=2)
    fig.tight_layout()
    save(fig, "spx_days.png")


if __name__ == "__main__":
    figure1()
    figure2_3()
    figure4_5()
    figure6()
    jump_path()
    sv_curve()
    clock()
    autocorrelation()
    jumpiness()
    profiles()
    held_out()
    panel()
    volatility_of_volatility()
    spx_days()
