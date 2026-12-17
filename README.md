# Affine jump-diffusions: reproduction and extensions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/d9nk/affine-jump-project/blob/main/Affine.ipynb)

Research seminar, HSE University. We re-implement and test Duffie, Pan, Singleton, [*Transform Analysis and Asset Pricing for Affine Jump-Diffusions*](https://doi.org/10.1111/1468-0262.00164), Econometrica 68(6), 2000: one transform that prices options in every affine model, and an example with jumps in both the price and the volatility of the S&P 500.

Kurbatov Daniil, Kuznetsov Georgiy, Gusev Dmitriy

## What we found

**Reproduction**

- The authors' option file is no longer online. We read all 87 options of 2 November 1993 from the scan of Figures 1-3. 22 points appear in two figures, and their two readings differ by 0.017 volatility points.
- Table I comes back from these points: MSE 0.0126 / 0.0072 / 0.0042 against 0.0124 / 0.0071 / 0.0041, and 23 of 26 printed numbers within 10 %. The other three belong to SVJJ (rho, the mean variance jump and the jump slope); the objective is flat along the jump slope.
- Every printed column is our optimum up to rounding: moved only within the rounding of their digits, the parameters of the paper reach MSE 0.0126 / 0.0072 / 0.0042.
- The pricer is checked four ways: Runge-Kutta, simulation, two different inversion formulas, and the three prices that Broadie and Kaya (2006) publish for the same parameters.

**Problems in the paper**

- The smiles of Figures 1-3 are quoted on days/252 while the model of Table I runs on days/365, so the plotted volatilities are 17 % below the annual volatilities of Table I. The paper does not say so. The VIX close of that day supports this reading. Figures 4-6 use 30/252 for both.
- The SV curve in Figures 2 and 3 does not come from the SV parameters of Table I. With the refitted Table I, SV and SVJ-Y fit the 318-day smile equally well in volatility points (0.16 and 0.16), so the improvement that the paper reports there for price jumps almost disappears.
- Figure 6 matches only with the volatility of volatility of the neighbouring column of Table I: 0.27 instead of 0.14.
- "Volatility jumpiness" uses the variance of the jump instead of its second moment. The levels labelled 15 % and 30 % are 26 % and 46 %, and the variance of V is not held fixed: it grows by 15 % and 30 %.
- The autocorrelation formula on p. 1368 lacks a factor kappa/kappa_0.

**Extensions**

- On 2 November 1993 the gain from volatility jumps survives on held-out strikes. It is smaller when the models are fitted to implied volatilities instead of prices.
- The stochastic-trend model (4.6), which the authors propose and leave for later work, collapses to the one-factor model on their own data. On RTS options it does help to price the next day, about as much as price jumps do.
- On 201 months of options on RTS index futures (2010-2026) price jumps do most of the work. Volatility jumps lower the in-sample MSE of a typical month by 8 %, against 42 % on the day of the paper, and the next-day MSE by 0.7 % (not significant after the correction for multiple testing) or by 1.0 % if the volatility is re-estimated (significant, but small). On average trade prices, which are noisier, neither kind of jump helps on the next day.

## Every deviation from the paper

<!-- deviations -->
| Where | Reproduced | Paper | Ours | Cause | Evidence |
|---|---|---|---|---|---|
| Data, Fig. 1 | 87 of 87 | file on a home page | read from the scan of Figs. 1-3 | the file is no longer online | strikes on the 5-point grid; two readings of 22 points differ by 0.017 vol points |
| Table I, SV | 6 of 6 | MSE 0.0124 | MSE 0.0126 | reading error | largest gap 2 % (kappa); the printed column, moved only within its rounding, reaches 0.0126 |
| Table I, SVJ-Y | 9 of 9 | MSE 0.0071 | MSE 0.0072 | reading error | largest gap 5 % (lam); the printed column, moved only within its rounding, reaches 0.0072 |
| Table I, SVJJ | 8 of 11 | rho_J = -0.38, rho = -0.82, mu_v = 0.05 | -0.63, -0.73, 0.042; same MSE | flat objective along rho_J | the printed column, moved only within its rounding, reaches 0.0042; with the premium discounted on days/252 we get rho_J = -0.38 and 11 of 11 |
| Figs. 1-3, vol level | yes, after the clock | axis: implied volatility | 17 % below the annual vol of Table I | quoted on days/252, model runs on days/365; not disclosed | SVJ-Y curve: RMSE 0.02 against 2.37; VIX 11.74 against 11.3 and 9.1 |
| Figs. 2-3, SV curve | no | SV of Table I | kappa 19.7, sigma_v 1.52 fit the curve | the curve belongs to other parameters | RMSE 0.006 against 1.15 points |
| Claim on Fig. 3, 318 days | no | price jumps help: 0.42 to 0.17 vol points | almost no gain: 0.16 and 0.16 | follows from the wrong SV curve | volatility jumps do help there: 0.07 |
| Figs. 4-6, clock | yes, after the clock | 30-day smiles | 30 trading days, about 43 calendar days | days/252 in the model as well; not disclosed | 0 % curves: RMSE 0.06 and 0.02, with 30/365 0.20 and 0.86 |
| Figs. 4-5, labels | 6 of 6 curves | jump share 15 %, 30 % | 26 %, 46 %; variance of V up by 15 %, 30 % | variance of the jump used instead of its second moment | RMSE at most 0.04 with the paper's definition, 0.32 with the right one |
| Fig. 6 | 5 of 5 curves | SVJJ of Table I | sigma_v = 0.27 instead of 0.14 (free fit 0.269) | probably sigma_v of the SVJ-Y column | RMSE 0.017 against 0.79 points; no other single parameter fits both sides |
| Formula, p. 1368 | no | autocorrelation of V | a factor kappa/kappa_0 is missing | misprint or algebra slip | one year, example: printed 0.055, exact 0.315, simulated 0.315 |
| Formulas f^v and d, p. 1362 | yes | 0/0 at u = 0 and u = 1 | a common factor a cancelled | removable singularity | equals Runge-Kutta to 1e-14; three prices equal Broadie and Kaya (2006) |
<!-- /deviations -->

## Our claims as null hypotheses

<!-- hypotheses -->
| Data | Claim | Null hypothesis | Test | Observed | p-value | p, Holm |
|---|---|---|---|---|---|---|
| Formulas (simulation) | Transform prices agree with simulation | transform price = simulated price | chi-square, 9 prices | largest z = 1.5 | 0.4077 | check |
| Formulas (simulation) | Printed autocorrelation (p. 1368) is wrong | printed formula = simulated value | t-test, 12 independent runs, lag 1 year | formula 0.055, simulation 0.315 | < 0.0001 | < 0.0001 |
| Formulas (simulation) | Corrected autocorrelation agrees with simulation | corrected formula = simulated value | t-test, 12 independent runs, lag 1 year | formula 0.315, simulation 0.315 | 0.8794 | check |
| 2 November 1993, 87 options | Price jumps improve the 1993 fit | SV is the true model | bootstrap, 64 sign patterns of 6 maturities | MSE ratio 0.57; with independent errors p = 0.004 | 0.0938 | 0.5625 |
| 2 November 1993, 87 options | Volatility jumps improve the 1993 fit | SVJ-Y is the true model | bootstrap, 64 sign patterns of 6 maturities | MSE ratio 0.58; with independent errors p = 0.004 | 0.0625 | 0.4375 |
| 2 November 1993, 87 options | A second volatility factor improves the 1993 fit | SV is the true model | bootstrap, 64 sign patterns of 6 maturities | MSE ratio 0.99; with independent errors p = 0.817 | 0.9219 | 1.0000 |
| RTS options, 201 months | Price jumps improve next-day pricing | mean log MSE ratio SVJ-Y / SV = 0 | t-test, Newey-West errors, 4 lags | median ratio 0.892, geometric mean 0.844 | < 0.0001 | < 0.0001 |
| RTS options, 201 months | Volatility jumps improve held-out strikes | mean log MSE ratio SVJJ / SVJ-Y = 0 | t-test, Newey-West errors, 4 lags | median ratio 0.931, geometric mean 0.874 | < 0.0001 | < 0.0001 |
| RTS options, 201 months | Volatility jumps improve next-day pricing | mean log MSE ratio SVJJ / SVJ-Y = 0 | t-test, Newey-West errors, 4 lags | median ratio 0.993, geometric mean 0.981 | 0.0076 | 0.0683 |
| RTS options, 201 months | The same with volatility re-estimated next day | mean log MSE ratio SVJJ / SVJ-Y = 0 | t-test, Newey-West errors, 4 lags | median ratio 0.990, geometric mean 0.963 | 0.0009 | 0.0090 |
| RTS options, 201 months | Volatility jumps improve next-day pricing, trade prices | mean log MSE ratio SVJJ / SVJ-Y = 0 | t-test, Newey-West errors, 4 lags | median ratio 1.000, geometric mean 1.013 (worse) | 0.0406 | 0.3248 |
| RTS options, 201 months | Price jumps improve next-day pricing, trade prices | mean log MSE ratio SVJ-Y / SV = 0 | t-test, Newey-West errors, 4 lags | median ratio 0.988, geometric mean 1.002 (worse) | 0.9001 | 1.0000 |
| RTS options, 201 months | A second factor improves SV next day, volatility re-estimated | mean log MSE ratio SVT / SV = 0 | t-test, Newey-West errors, 4 lags | median ratio 0.737, geometric mean 0.771 | < 0.0001 | < 0.0001 |
| RTS options, 201 months | A second factor beats price jumps there | mean log MSE ratio SVT / SVJ-Y = 0 | t-test, Newey-West errors, 4 lags | median ratio 0.969, geometric mean 1.014 (worse) | 0.7839 | 1.0000 |
| RTS options, 201 months | The paper's 42 % gain is not typical | a gain of 42 % or more in half of the months | exact sign test | 6 % of months | < 0.0001 | < 0.0001 |
| RTS options, 201 months | Volatility jumps lower the diffusive vol of vol | falls in half of the months | exact sign test | falls in 80 % of 172 months in which volatility jumps | < 0.0001 | < 0.0001 |
| RTS options, 201 months | Price falls when volatility jumps | jump slope negative in half of the months | exact sign test | negative in 91 % of 172 months in which volatility jumps | < 0.0001 | < 0.0001 |
| RTS options, 201 months | The next-day gain has a structural break | no break at an unknown date | sup-F, 9,999 block permutations | largest F = 1.2 at 2023-03 | 0.8778 | 1.0000 |
| RTS options, 201 months | The next-day gain changed after February 2022 | same distribution before and after | Mann-Whitney | median ratio 0.991 before, 1.000 after | 0.1777 | 0.8886 |
<!-- /hypotheses -->

"p, Holm" corrects for testing all claims together; rows marked "check" test agreement, where a large p-value is the expected result and proves nothing by itself. The fits of nested models on the same data are not tested, because the larger model cannot lose there. The 1993 bootstrap has only six maturities, so its p-values cannot fall below 1/64 and are indicative. All tables: [reports/tables.md](reports/tables.md).

## Run it

Python 3.12, no GPU.

```bash
pip install -r requirements.txt
python -m pytest -q

python scripts/run_reproduction.py
python scripts/run_audit.py
python scripts/run_identification.py
python scripts/run_bootstrap.py
python scripts/run_panel.py --price settle
python scripts/run_panel.py --price vwap
python scripts/run_convergence.py
python scripts/run_spx_new.py
python scripts/run_deviations.py
python scripts/run_hypotheses.py

python scripts/make_figures.py
python scripts/make_tables.py
python scripts/make_notebook.py
```

The whole pipeline takes about an hour on 14 cores. `Affine.ipynb` reruns the reproduction and the audit in a few minutes and a reduced version of the extensions.

All inputs of the scripts are in `data/`. They can be rebuilt:

```bash
python scripts/digitise_figures.py paper.pdf
python scripts/download_moex.py && python scripts/prepare_moex.py
python scripts/prepare_spx_new.py FOLDER_2023 FOLDER_2026
```

## Files

| Path | Content |
|---|---|
| `src/affinejump/transform.py` | closed-form transform (4.2)-(4.5), Runge-Kutta solver of (2.5)-(2.6) for any affine model, model (4.6) |
| `src/affinejump/pricing.py` | inversion (2.12), fast single-integral pricer, implied volatility |
| `src/affinejump/calibrate.py` | least squares with many starts, price and volatility losses |
| `src/affinejump/simulate.py` | simulation and exact stationary moments |
| `src/affinejump/digitise.py` | reading points and curves from a scan |
| `src/affinejump/moex.py` | client of the MOEX ISS history |
| `src/affinejump/inference.py` | Newey-West, sign, Holm and break tests |
| `data/spx1993/` | the 87 options and the curves of Figures 2-6 |
| `data/moex/options.csv` | 21,634 traded RTS options, first Wednesday of each month and the next trading day |
| `data/spx_new/options.csv` | S&P 500 options of 3 July 2023 and 24 November 2026 with bid and ask |
| `results/`, `reports/` | output of the scripts |

## Data

- S&P 500, 2 November 1993: read from Figures 1-3 of the paper.
- RTS index futures options: [MOEX ISS](https://iss.moex.com/iss/reference/), settlement prices, trade averages, open interest. The options are margined, so prices are not discounted, and the forward follows from put-call parity. Settlement prices come from the exchange's own volatility curve; the panel is therefore repeated on average trade prices.
- S&P 500, 3 July 2023: [FirstRateData sample](https://www.kaggle.com/datasets/gohzhihwee/spx-options-chain-sample-from-firstratedata) (CC0). 24 November 2026: [Yahoo Finance snapshot](https://www.kaggle.com/datasets/rhojha/s-and-p-500-index-spx-options-data-24-november-2026) (MIT).
- VIX close of 2 November 1993: [FRED](https://fred.stlouisfed.org/series/VIXCLS).

## Limits

- The 1993 prices carry a reading error of about 0.017 volatility points. It moves the jump slope of SVJJ between -0.90 and -0.38, so this parameter is not identified by one day.
- The paper does not say how the premium is discounted. We discount on days/365; with days/252 the SVJJ column of Table I is matched in full (jump slope -0.38) and the SVJ-Y column worse (5 of 9 numbers within 10 %).
- The causes we give for the differences between the paper's tables and figures are inferred from the printed numbers; we have not seen the authors' code.
- The panel covers one index and one pair of days per month.
