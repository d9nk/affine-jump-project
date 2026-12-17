from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/d9nk/affine-jump-project"
TARGET = ROOT / "Affine.ipynb"

CELLS = [
    ("md", f"""# Affine jump-diffusions: reproduction and extensions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/d9nk/affine-jump-project/blob/main/Affine.ipynb)

Research seminar, HSE University. Paper: Duffie, Pan, Singleton, *Transform Analysis and Asset Pricing for Affine Jump-Diffusions*, Econometrica 68(6), 1343-1376 (2000).

Kurbatov Daniil, Kuznetsov Georgiy, Gusev Dmitriy

The notebook imports our package `affinejump` from the [repository]({REPO}), recomputes Table I and the figures, shows where the paper disagrees with itself, and reruns the extensions at a reduced scale. Full-scale output is in `results/`."""),
    ("code", f"""import inspect, os, subprocess, sys

REPO = '{REPO}.git'
if not os.path.exists('src/affinejump'):
    if not os.path.exists('affine-jump-project'):
        subprocess.run(['git', 'clone', '-q', REPO], check=True)
    os.chdir('affine-jump-project')
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from affinejump import paper
from affinejump.calibrate import chain_from_vols, mse, vol_errors
from affinejump.evaluate import fit_all, split_errors
from affinejump.models import characteristic_double_jump
from affinejump.pricing import forward_calls, implied_vol, paper_call
from affinejump.simulate import monte_carlo_calls, stationary_autocorrelation
from affinejump.transform import closed_form, runge_kutta

pd.set_option('display.width', 200, 'display.max_columns', 30, 'display.float_format', '{{:.4f}}'.format)
plt.rcParams.update({{'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False}})
COLOR = {{'SV': '#eb6834', 'SVJ-Y': '#1baf7a', 'SVJJ': '#2a78d6', 'SVT': '#4a3aa7'}}
NAMES = ['SV', 'SVJ-Y', 'SVJJ']"""),
    ("md", """## 1. The transform

For an affine state the discounted transform of the log price is exponential-affine, and its two coefficients solve the ordinary differential equations (2.5)-(2.6). The double-jump model has the closed form (4.2)-(4.5)."""),
    ("code", "print(inspect.getsource(closed_form))"),
    ("md", "Four checks of the pricer: Runge-Kutta, the prices published by Broadie and Kaya (2006) for the parameters of Table I, the second inversion formula, and simulation."),
    ("code", """u = 0.5 + 1j * np.array([0.1, 1.0, 10.0, 50.0, 200.0])
rows = []
for name in NAMES:
    model = paper.table_model(name)
    alpha, beta = runge_kutta(characteristic_double_jump(model, paper.RATE, 0.0), np.stack([u, 0 * u]), 318 / 365, 4000)
    exact_alpha, exact_beta = closed_form(model, u, 318 / 365, paper.RATE)
    ode = np.abs(np.exp(alpha + beta[1] * model.v0) - np.exp(exact_alpha + exact_beta * model.v0)).max()

    k = np.array([0.95, 1.0, 1.05])
    simulated, error = monte_carlo_calls(model, 0.25, k, 200_000, 400, np.random.default_rng(1))
    z = (simulated - forward_calls(model, [0.25], [k])[0]) / error
    rows.append({'model': name, 'ODE gap': f'{ode:.1e}', 'largest simulation z': np.abs(z).max()})

display(pd.DataFrame(rows))
pd.DataFrame([{'model': n, 'ours': paper_call(paper.table_model(n).with_(**c), 100.0, k, t, paper.RATE)[0], 'Broadie-Kaya': p}
              for n, c, k, t, p in paper.BROADIE_KAYA])"""),
    ("md", "## 2. The data of 2 November 1993\n\nThe authors' file is no longer online, so the options are read from the scan of Figures 1-3. Strikes lie on the 5-point grid of the S&P 500, which fixes the forward of every maturity."),
    ("code", """options = pd.read_csv('data/spx1993/options.csv')
markers = pd.read_csv('data/spx1993/markers.csv')

twice = markers[markers.days.isin([17, 318])].assign(source=lambda t: np.where(t.figure == 1, 'figure 1', 'figures 2-3'))
twice = twice.pivot_table(index=['days', 'strike'], columns='source', values='iv')
print(len(options), 'options, reading error', round(float(np.sqrt((twice.diff(axis=1).iloc[:, 1] ** 2).mean())), 4), 'volatility points')

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for days, part in options.groupby('days'):
    ax.plot(part.strike / part.forward, part.iv, marker='o', markersize=3.5, linewidth=1, label=f'{days} days')
ax.set(xlabel='Moneyness = Strike/Futures', ylabel='Implied volatility, %', title='Figure 1')
ax.legend()
plt.show()"""),
    ("md", "## 3. Table I"),
    ("code", """chain = chain_from_vols(options, paper.QUOTE_YEAR, paper.MODEL_YEAR, paper.RATE)
best = fit_all(chain, NAMES, {'SV': 6, 'SVJ-Y': 20, 'SVJJ': 30})

columns = {}
for name in NAMES:
    columns[f'{name} ours'] = paper.table_row(name, best[name].model, best[name].mse)
    columns[f'{name} paper'] = paper.TABLE_1[name]
pd.DataFrame(columns).reindex(list(paper.DECIMALS)).map(lambda v: '' if pd.isna(v) else f'{v:.4g}')"""),
    ("md", "The printed digits are rounded. Moved only within their rounding, the columns of the paper reach the same MSE as our optimum."),
    ("code", """rounding = pd.read_csv('results/reproduction/rounding.csv').set_index('model')
rounding.assign(our_optimum=pd.Series({n: best[n].mse for n in NAMES}))"""),
    ("code", """fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, days in zip(axes, (17, 318)):
    part = options[options.days == days]
    k = (part.strike / part.forward).to_numpy()
    ax.plot(k, part.iv, 'D', color='black', markerfacecolor='white', label='Market')
    for name in NAMES:
        price = forward_calls(best[name].model, [days / 365], [k], 200)[0]
        ax.plot(k, 100 * implied_vol(price, 1.0, k, days / 252), color=COLOR[name], label=name)
    ax.set(title=f'{days} days', xlabel='Moneyness = Strike/Futures', ylabel='Implied volatility, %')
axes[0].legend()
plt.show()"""),
    ("md", "## 4. Where the paper disagrees with itself\n\n**The clock.** The printed parameters reproduce the plotted SVJ-Y curve only if the model runs on days/365 and the volatility is quoted on days/252."),
    ("code", """curves = pd.read_csv('data/spx1993/figure_curves.csv', dtype={'curve': str})

def curve(figure, name):
    part = curves[(curves.figure == figure) & (curves.curve == name)]
    return part.x.to_numpy(), part.iv.to_numpy()

def smile(model, x, model_years=30 / 252, quote_years=30 / 252):
    return 100 * implied_vol(forward_calls(model, [model_years], [x], 300)[0], 1.0, x, quote_years)

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

x, iv = curve(2, 'SVJ-Y')
pd.DataFrame([{'model clock': f'days/{m}', 'quoting clock': f'days/{q}', 'RMSE to the plotted curve': rmse(smile(paper.table_model('SVJ-Y'), x, 17 / m, 17 / q), iv)}
              for m, q in ((365, 365), (252, 252), (365, 252))])"""),
    ("md", "**Figure 6.** With the printed SVJJ column the five curves are off by 0.8 points. With the volatility of volatility of the SVJ-Y column they match."),
    ("code", """rows = []
for sigma in (0.14, 0.27):
    base = paper.table_model('SVJJ').with_(sigma=sigma)
    gaps = [rmse(smile(paper.with_jump_correlation(base, float(c)), curve(6, c)[0]), curve(6, c)[1]) for c in ('1.0', '0.5', '0', '-0.5', '-1.0')]
    rows.append({'sigma_v': sigma, **dict(zip(('corr 1', '0.5', '0', '-0.5', '-1'), gaps))})
pd.DataFrame(rows)"""),
    ("md", "**Volatility jumpiness.** An exponential jump with mean $\\mu_v$ has second moment $2\\mu_v^2$; the paper uses $\\mu_v^2$. The plotted curves follow the paper's definition, so the labels understate the share of jumps."),
    ("code", """rows = []
for figure, name, intensity in ((4, 'SV', 0.10), (5, 'SVJ-Y', 0.11)):
    for label, share in (('15%', 0.15), ('30%', 0.30)):
        x, iv = curve(figure, label)
        used = paper.add_volatility_jumps(paper.table_model(name), intensity, share, 1.0)
        right = paper.add_volatility_jumps(paper.table_model(name), intensity, share, 2.0)
        jump = 2 * intensity * used.mu_v ** 2
        rows.append({'figure': figure, 'label': label, 'RMSE, paper definition': rmse(smile(used, x), iv), 'RMSE, second moment': rmse(smile(right, x), iv),
                     'true share of jumps': jump / (jump + used.sigma ** 2 * used.v0)})
pd.DataFrame(rows)"""),
    ("md", "**Autocorrelation of $V$ in model (4.6), p. 1368.** The exact value comes from the stationary covariance of the two variance factors."),
    ("code", """lags = np.array([0.1, 0.5, 1.0, 2.0])
shape = dict(kappa=4.0, kappa0=0.5, sigma=0.3, sigma0=0.1)
pd.DataFrame({'lag': lags, 'printed': paper.printed_autocorrelation(lags, **shape), 'with the factor kappa/kappa0': paper.corrected_autocorrelation(lags, **shape),
              'exact': stationary_autocorrelation(lags, vbar=0.02, **shape)})"""),
    ("md", "## 5. Is the gain of volatility jumps real?\n\nHalf of the 1993 strikes are held out, 20 random splits (140 in `results/`)."),
    ("code", """STARTS = {'SV': 3, 'SVJ-Y': 8, 'SVJJ': 10}

def split(seed):
    train = np.random.default_rng(seed).permutation(chain.size) < (chain.size + 1) // 2
    return {n: np.mean(gaps ** 2) for n, gaps in split_errors(NAMES, chain, train, STARTS, seed).items()}

held = pd.DataFrame(Parallel(n_jobs=-1)(delayed(split)(s) for s in range(20)))
pd.DataFrame({'median held-out MSE': held.median(), 'implied-volatility RMSE, all options': {n: np.sqrt(np.mean(vol_errors(best[n].model, chain) ** 2)) for n in NAMES}})"""),
    ("md", "The same question on options on RTS index futures: calibrate on the first Wednesday of a month, price the next trading day. Twelve months here, all 201 in `results/panel/`."),
    ("code", """panel = pd.read_csv('data/moex/options.csv').rename(columns={'iv_settle': 'iv'})
legs = {key: part for key, part in panel.groupby(['month', 'leg'])}

def month_ratio(month):
    today, tomorrow = (chain_from_vols(legs[month, leg], 365.0, index_units=False) for leg in 'ab')
    fits = fit_all(today, NAMES, {'SV': 4, 'SVJ-Y': 12, 'SVJJ': 16})
    return {'month': month, 'price jumps, same day': fits['SVJ-Y'].mse / fits['SV'].mse, 'volatility jumps, same day': fits['SVJJ'].mse / fits['SVJ-Y'].mse,
            'price jumps, next day': mse(fits['SVJ-Y'].model, tomorrow) / mse(fits['SV'].model, tomorrow),
            'volatility jumps, next day': mse(fits['SVJJ'].model, tomorrow) / mse(fits['SVJ-Y'].model, tomorrow)}

complete = sorted({m for m, leg in legs if (m, 'a') in legs and (m, 'b') in legs})
sample = pd.DataFrame(Parallel(n_jobs=-1)(delayed(month_ratio)(m) for m in complete[8::17])).set_index('month')
display(sample)

full = pd.read_csv('results/panel/daily_settle.csv')
wide = {c: full.pivot(index='month', columns='model', values=c) for c in ('mse', 'mse_held', 'mse_next_state', 'mse_next')}
pd.DataFrame({'price jumps: SVJ-Y / SV': {c: (w['SVJ-Y'] / w['SV']).median() for c, w in wide.items()},
              'volatility jumps: SVJJ / SVJ-Y': {c: (w['SVJJ'] / w['SVJ-Y']).median() for c, w in wide.items()}}).rename(
    index={'mse': 'same day', 'mse_held': 'held-out strikes', 'mse_next_state': 'next day, volatility updated', 'mse_next': 'next day'})"""),
    ("md", "## 6. Full-scale tables\n\nEvery deviation from the paper and every claim of ours with its test."),
    ("code", """pd.set_option('display.max_colwidth', None)
display(pd.read_csv('results/deviations/deviations.csv'))
pd.read_csv('results/hypotheses/hypotheses.csv')"""),
]


if __name__ == "__main__":
    notebook = new_notebook(cells=[new_markdown_cell(text) if kind == "md" else new_code_cell(text) for kind, text in CELLS])
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    for number, cell in enumerate(notebook.cells):
        cell.id = f"cell-{number:02d}"

    NotebookClient(notebook, timeout=1800, kernel_name="python3", record_timing=False, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(notebook, TARGET)
    print(TARGET.name, len(notebook.cells), "cells")
