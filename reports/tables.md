# Tables

## 1. Every deviation from the paper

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

## 2. Our claims as null hypotheses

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

## 3. Table I

| parameter | SV, ours | SV, paper | SVJ-Y, ours | SVJ-Y, paper | SVJJ, ours | SVJJ, paper |
|---|---|---|---|---|---|---|
| rho | -0.692 | -0.7 | -0.7728 | -0.79 | -0.7314 | -0.82 |
| vbar | 0.01875 | 0.019 | 0.01448 | 0.014 | 0.008524 | 0.008 |
| kappa | 6.09 | 6.21 | 3.971 | 3.99 | 3.17 | 3.46 |
| sigma | 0.6063 | 0.61 | 0.2809 | 0.27 | 0.1491 | 0.14 |
| lam |  |  | 0.1044 | 0.11 | 0.4811 | 0.47 |
| mubar |  |  | -0.1221 | -0.12 | -0.0938 | -0.1 |
| sig_y |  |  | 0.1508 | 0.15 | 0.0001 | 0.0001 |
| mu_v |  |  |  |  | 0.04233 | 0.05 |
| rho_j |  |  |  |  | -0.6271 | -0.38 |
| sqrt_v0 | 10.08 | 10.1 | 9.396 | 9.4 | 8.608 | 8.7 |
| mse | 0.01263 | 0.0124 | 0.007231 | 0.0071 | 0.004207 | 0.0041 |

## 4. Table I and the rounding of its digits

| model | paper, printed MSE | MSE at the printed digits | best MSE within their rounding | our optimum |
|---|---|---|---|---|
| SV | 0.0124 | 0.01607 | 0.01265 | 0.01263 |
| SVJ-Y | 0.0071 | 0.0085 | 0.00724 | 0.00723 |
| SVJJ | 0.0041 | 0.02134 | 0.00423 | 0.00421 |

## 5. Table I under two discounting conventions

| model | parameter | paper | premium discounted on days/365 | on days/252 |
|---|---|---|---|---|
| SV | rho | -0.7 | -0.692 | -0.6803 |
| SV | vbar | 0.019 | 0.0188 | 0.0184 |
| SV | kappa | 6.21 | 6.0903 | 6.3179 |
| SV | sigma | 0.61 | 0.6063 | 0.6298 |
| SV | sqrt_v0 | 10.1 | 10.0829 | 10.1515 |
| SV | mse | 0.0124 | 0.0126 | 0.012 |
| SVJ-Y | rho | -0.79 | -0.7728 | -0.7472 |
| SVJ-Y | vbar | 0.014 | 0.0145 | 0.0142 |
| SVJ-Y | kappa | 3.99 | 3.9707 | 4.5713 |
| SVJ-Y | sigma | 0.27 | 0.2809 | 0.312 |
| SVJ-Y | lam | 0.11 | 0.1044 | 0.0878 |
| SVJ-Y | mubar | -0.12 | -0.1221 | -0.1339 |
| SVJ-Y | sig_y | 0.15 | 0.1508 | 0.1562 |
| SVJ-Y | sqrt_v0 | 9.4 | 9.396 | 9.4853 |
| SVJ-Y | mse | 0.0071 | 0.0072 | 0.007 |
| SVJJ | rho | -0.82 | -0.7314 | -0.7781 |
| SVJJ | vbar | 0.008 | 0.0085 | 0.0078 |
| SVJJ | kappa | 3.46 | 3.1702 | 3.7625 |
| SVJJ | sigma | 0.14 | 0.1491 | 0.1408 |
| SVJJ | lam | 0.47 | 0.4811 | 0.4774 |
| SVJJ | mubar | -0.1 | -0.0938 | -0.0933 |
| SVJJ | sig_y | 0.0001 | 0.0001 | 0.0001 |
| SVJJ | mu_v | 0.05 | 0.0423 | 0.0523 |
| SVJJ | rho_j | -0.38 | -0.6271 | -0.3799 |
| SVJJ | sqrt_v0 | 8.7 | 8.6077 | 8.6746 |
| SVJJ | mse | 0.0041 | 0.0042 | 0.0042 |

## 6. RTS panel: median ratio of MSE, in brackets the share of months below one

| prices | ratio of MSE | same day | held-out strikes | next day, vol updated | next day |
|---|---|---|---|---|---|
| settlement | SVJ-Y / SV | 0.455 (100%) | 0.498 (97%) | 0.763 (79%) | 0.892 (85%) |
| settlement | SVJJ / SVJ-Y | 0.923 (87%) | 0.931 (75%) | 0.990 (62%) | 0.993 (69%) |
| settlement | SVT / SV | 0.784 (100%) | 0.808 (90%) | 0.737 (77%) | 0.981 (56%) |
| settlement | SVT / SVJ-Y | 1.460 (29%) | 1.405 (34%) | 0.969 (54%) | 1.112 (25%) |
| trades | SVJ-Y / SV | 0.784 (100%) | 0.905 (73%) | 0.970 (56%) | 0.988 (53%) |
| trades | SVJJ / SVJ-Y | 0.995 (78%) | 1.000 (48%) | 1.000 (55%) | 1.000 (50%) |

## 7. 2 November 1993, held-out options

| scheme | model | MSE, fitted part | MSE, held-out, mean | MSE, held-out, median | held-out vol RMSE, points |
|---|---|---|---|---|---|
| half of the strikes | SV | 0.0115 | 0.0169 | 0.0157 | 1.059 |
| half of the strikes | SVJ-Y | 0.0064 | 0.0127 | 0.0108 | 0.4276 |
| half of the strikes | SVJJ | 0.0038 | 0.0069 | 0.0061 | 0.4019 |
| half of the strikes | SVT | 0.0109 | 0.0219 | 0.0166 | 1.0615 |
| maturity | SV | 0.0117 | 0.0366 | 0.0225 | 0.9395 |
| maturity | SVJ-Y | 0.0064 | 0.0311 | 0.0131 | 0.431 |
| maturity | SVJJ | 0.0036 | 0.0226 | 0.0077 | 0.4586 |
| maturity | SVT | 0.0111 | 0.0635 | 0.0283 | 0.9601 |

## 8. Two loss functions, 2 November 1993

| loss | model | mse_price | vol_rmse | kappa | vbar | sigma | rho |
|---|---|---|---|---|---|---|---|
| price | SV | 0.0126 | 1.067 | 6.0903 | 0.0188 | 0.6063 | -0.692 |
| price | SVJ-Y | 0.0072 | 0.3761 | 3.9708 | 0.0145 | 0.2809 | -0.7728 |
| price | SVJJ | 0.0042 | 0.3876 | 3.1703 | 0.0085 | 0.1491 | -0.7314 |
| price | SVT | 0.0126 | 1.0475 | 6.2304 | 0.091 | 0.612 | -0.6944 |
| implied volatility | SV | 0.0355 | 0.4472 | 15.5576 | 0.017 | 1.3767 | -0.5995 |
| implied volatility | SVJ-Y | 0.0143 | 0.3445 | 6.7696 | 0.0144 | 0.4908 | -0.6881 |
| implied volatility | SVJJ | 0.0095 | 0.2953 | 6.3105 | 0.0108 | 0.338 | -0.6391 |
| implied volatility | SVT | 0.033 | 0.4445 | 15.6182 | 0.0173 | 1.3716 | -0.6027 |

## 9. Bootstrap of the nested comparisons

| null | rival | scheme | observed_ratio | reps | median_ratio | q05_ratio | p |
|---|---|---|---|---|---|---|---|
| SV | SVJ-Y | maturity signs | 0.5724 | 64 | 0.8969 | 0.5534 | 0.0938 |
| SV | SVJ-Y | independent normal | 0.5724 | 280 | 0.9689 | 0.904 | 0.0036 |
| SVJ-Y | SVJJ | maturity signs | 0.5818 | 64 | 0.9758 | 0.5826 | 0.0625 |
| SVJ-Y | SVJJ | independent normal | 0.5818 | 280 | 0.9934 | 0.9482 | 0.0036 |
| SV | SVT | maturity signs | 0.9941 | 64 | 0.954 | 0.7963 | 0.9219 |
| SV | SVT | independent normal | 0.9941 | 70 | 0.9881 | 0.941 | 0.8169 |

## 10. S&P 500 options, three days

| date | model | options | price RMSE, % of forward | vol RMSE, points | inside bid-ask | vol RMSE, maturity left out | sigma_v |
|---|---|---|---|---|---|---|---|
| 1993-11-02 | SV | 87 | 0.0242 | 1.071 |  | 0.942 | 0.604 |
| 1993-11-02 | SVJ-Y | 87 | 0.0183 | 0.376 |  | 0.43 | 0.281 |
| 1993-11-02 | SVJJ | 87 | 0.014 | 0.388 |  | 0.46 | 0.149 |
| 1993-11-02 | SVT | 87 | 0.0241 | 1.051 |  | 0.962 | 0.61 |
| 2023-07-03 | SV | 146 | 0.0399 | 2.867 | 16% | 1.81 | 0.975 |
| 2023-07-03 | SVJ-Y | 146 | 0.0259 | 2.101 | 14% | 1.485 | 1.003 |
| 2023-07-03 | SVJJ | 146 | 0.0258 | 2.202 | 14% | 1.486 | 1.004 |
| 2023-07-03 | SVT | 146 | 0.0353 | 3.255 | 12% | 2.062 | 0.909 |
| 2026-11-24 | SV | 150 | 0.0421 | 1.846 | 29% | 1.213 | 1.522 |
| 2026-11-24 | SVJ-Y | 150 | 0.035 | 0.685 | 27% | 0.512 | 1.164 |
| 2026-11-24 | SVJJ | 150 | 0.0328 | 0.668 | 33% | 0.596 | 1.078 |
| 2026-11-24 | SVT | 150 | 0.0396 | 1.765 | 23% | 1.157 | 1.606 |
