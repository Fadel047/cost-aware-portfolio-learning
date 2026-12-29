# Findings

## Research question

Does training a model for portfolio decisions improve allocation after
transaction costs compared with predicting returns first and optimizing
the portfolio afterward?

This project compares a Ridge predict-then-optimize (PTO) model with a
linear decision-focused learning (DFL) prototype and simple allocation
benchmarks on seven ETFs.

## Portfolio results

The exploratory comparison covers January 3, 2022 to November 6, 2026.
All strategies include transaction costs of 10 basis points per unit of
traded notional.

| Strategy | Annualized return | Sharpe, rf = 0 | Maximum drawdown | Annual traded notional |
|---|---:|---:|---:|---:|
| Equal weight | 8.82% | 0.669 | -23.96% | 0.500 |
| Inverse volatility | 7.85% | 0.716 | -21.11% | 0.525 |
| Minimum variance | 1.67% | 0.260 | -18.77% | 0.552 |
| Ridge PTO | 2.37% | 0.311 | -20.78% | 0.261 |
| Linear DFL | 1.33% | 0.202 | -20.10% | 0.259 |

Inverse volatility achieved the highest Sharpe, while equal weight achieved
the highest annualized return. Neither learned strategy outperformed these
benchmarks.

DFL produced a slightly smaller maximum drawdown than Ridge, but its return
and Sharpe were lower. Their traded notional is similar and, as shown below,
almost entirely due to the initial purchase.

## Forecasting and learning diagnostics

Ridge forecasts showed weak predictive performance:

- Pooled Pearson correlation: -0.1331.
- Mean monthly cross-sectional rank correlation: -0.0320.
- Forecast MSE divided by zero-forecast MSE: 1.0617.

DFL changed the training objective from prediction accuracy to portfolio
utility after costs, with a variance penalty and regularization toward
the initial Ridge coefficients.

In the reported run, 36 of 59 rolling fits met the solver's convergence
criteria; the other 23 reached the 30-iteration limit and were accepted
because they satisfied the training-loss acceptance criterion.

Increasing the limit to 100 iterations on three selected windows improved
the objective, but the improvement was small in two cases. All three
terminated because objective changes became small, rather than because
the gradient met the stopping threshold.

One fit is numerically fragile: it was accepted in the reported run but
stopped during a line search in a later rerun. Any solution that lowers the
training loss is now kept. Reruns give a DFL Sharpe of 0.2021 instead of
0.2023.

## Historical block validation

Four non-overlapping validation blocks ended before 2022. Each used
35 training months, a one-month label gap and 12 validation months.
Model coefficients remained fixed during validation.

Utility is mean net holding-period return minus the estimated variance
penalty. Differences below are DFL minus Ridge, in basis points per period.

| Validation block | Training utility gain | Validation utility gain |
|---|---:|---:|
| December 2017–December 2018 | +21.061 | +6.501 |
| December 2018–December 2019 | +5.294 | -10.359 |
| December 2019–December 2020 | +5.303 | +4.308 |
| December 2020–December 2021 | +33.403 | -57.356 |

DFL improved training utility in every block, but validation utility in
only two. The mean validation difference was -14.226 bps and the median
was -3.025 bps.

In the weakest block, DFL reduced mean net return by approximately
25.3 bps and increased the variance penalty by approximately 32.1 bps.
The deterioration therefore involved both return and estimated risk.

## Why the learned portfolios fail in 2022–2026

These checks were run after the main results were known, on the same
2022–2026 period. They explain the outcome; they are not new
out-of-sample evidence.

**The portfolios barely trade.** After the initial purchase, DFL traded only
0.25 times the portfolio value in almost five years, against 1.41 for equal
weight. The trading penalty selected on 2018–2021 (0.03) is 30 times the
actual cost rate (0.001), so the optimizer mostly holds what it already owns.

**The starting date matters.** With this penalty, changing only the first
purchase date moves the average IEF weight of the Ridge portfolio between
22% and 68% after August 2023. DFL entered 2022 with 82% in IEF, just before
bonds fell.

**Letting the models trade does not help enough.**

| Setting | Ridge Sharpe | DFL Sharpe | DFL fits converged |
|---|---:|---:|---:|
| Reported run | 0.311 | 0.202 | 36 of 59 |
| Up to 200 iterations | 0.311 | 0.204 | 58 of 59 |
| Penalty equal to the actual cost, up to 60 iterations | 0.355 | 0.112 | 49 of 59 |

Incomplete convergence therefore does not explain the DFL result. When DFL is
free to trade, it trades about 20 times the portfolio value and does worse.

**Other forecasting models do not solve the problem.** Each model below uses
the same features, training windows and optimizer, with fixed settings.

| Forecast | MSE / zero-forecast MSE | Rank IC | Sharpe, selected penalty | Sharpe, actual-cost penalty |
|---|---:|---:|---:|---:|
| Historical mean per ETF | 0.997 | 0.069 | 0.443 | 0.775 |
| OLS | 1.126 | -0.054 | 0.269 | 0.140 |
| Ridge | 1.062 | -0.032 | 0.311 | 0.355 |
| Lasso (cross-validated) | 1.009 | -0.133 | 0.339 | 0.088 |
| Random forest | 1.160 | -0.037 | 0.275 | 0.430 |
| Gradient boosting | 1.330 | 0.017 | 0.176 | 0.643 |
| Support vector regression | 1.077 | 0.048 | 0.380 | 0.626 |

Every trained model forecasts worse than predicting zero, and none beats
equal weight (0.669). The only forecast that does, in one of its two settings,
is the historical mean, which uses no predictive signal. It is the best of 14
results on a known period, so it is not evidence of an edge.

**Validation did not identify good settings.** All 1,260 Ridge configurations
were rerun on 2022–2026. The rank correlation between their validation and
later Sharpe ratios is 0.10, and 2.6% of them beat equal weight.

**Differences are uncertain.** In a block bootstrap, the 95% interval for the
Sharpe gap between DFL and Ridge is -0.23 to 0.01. Between inverse volatility
and Ridge it is 0.01 to 0.81.

## Earlier-period test, 2012–2017

The seven ETFs all exist since November 2004, which leaves years on which
neither DFL nor the selected settings had ever been evaluated. The rules were
fixed before the run: same code and settings, one run, result reported
whatever it is. The test covers January 3, 2012 to November 30, 2017.

| Strategy | Annualized return | Sharpe, rf = 0 | Maximum drawdown |
|---|---:|---:|---:|
| Equal weight | 8.97% | 0.917 | -14.63% |
| Inverse volatility | 7.49% | 0.979 | -11.36% |
| Minimum variance | 5.09% | 1.212 | -5.83% |
| Ridge PTO | 5.55% | 1.204 | -6.00% |
| Linear DFL | 10.04% | 1.471 | -6.57% |

**The ranking reverses.** DFL has the highest Sharpe and return. Its Sharpe
gap with equal weight is 0.55, with a 95% interval of 0.11 to 1.03.

**It is not evidence that DFL beats Ridge.** That gap is 0.27, with an interval
of -0.24 to 0.77. When the first purchase is delayed by up to 30 months and all
versions are compared from July 2014, DFL beats Ridge for 5 of 11 dates. Both
beat equal weight for all 11.

**The portfolio explains more than the learning objective.** DFL traded only
0.42 times the portfolio value after entry. It bought about 40% QQQ and 60% IEF
in January 2012 and mostly held them. Technology stocks then rose strongly,
while bonds cushioned equity losses. In 2022 bonds fell with equities, and the
same kind of portfolio became a weakness.

This test has limits. The settings were selected on later data, the benchmarks
had already been run from 2013 and an untuned Ridge prototype from 2016, and
the start-date check was added after seeing the result.

## Interpretation

This implementation demonstrates that the model can improve its historical
decision objective. It does not demonstrate that those improvements
generalize reliably.

The two periods show that the learned portfolios depend mainly on the market
regime: they are concentrated in bonds and rarely rebalanced, which helped in
2012–2017 and hurt in 2022–2026.

In 2022–2026, the checks point to weak input signals: monthly returns of these
ETFs were hard to predict from past prices, whatever the model. A
decision-focused objective cannot create information that the features lack.
Numerical convergence and the trading penalty affect the portfolios but do not
explain the 2022–2026 gap with simple benchmarks. Regularization, features and the
return–variance objective were not tested separately.

## Limitations

- The study uses seven ETFs and a limited set of historical features.
- The 2022–2026 period was inspected during development and is not an
  untouched final test.
- PTO hyperparameters were selected using data overlapping the historical
  block diagnostics; these are not independent validation results.
- Block diagnostics use shorter training windows, fixed coefficients and
  a cash restart, unlike the monthly-refitted full backtest.
- Training uses smoothed transaction costs; the daily backtest charges
  absolute traded notional. Market impact and taxes are excluded.
- The learning objective is a return–variance trade-off, not Sharpe.
- Four validation blocks are insufficient for strong statistical claims.
- The robustness checks reuse the 2022–2026 period. With the earlier test, the
  study still covers only two market regimes.

## Conclusion

The current linear DFL prototype does not establish a reliable advantage over
Ridge PTO in either period. Against simple benchmarks, the answer depends on
the regime: it leads in 2012–2017 and trails in 2022–2026.

Its historical training improvements are not consistently retained in
validation. The experiment is reported as it stands rather than followed by
further parameter searches aimed at improving already observed outcomes.

This conclusion applies to this implementation, asset universe and
evaluation protocol. It does not establish that decision-focused learning
is ineffective in general.

## Reproduce

Run from the repository root, in this order:

```bash
pip install -r requirements.txt
python src/download_data.py
python src/analyze_data.py
python src/tune_pto.py
python src/diagnose_pto.py
python src/decision_focused.py
python src/validate_dfl.py
python src/diagnose_dfl.py
python src/robustness.py
python src/dfl_variants.py
python src/holdout.py
```

The reported results use prices downloaded through November 6, 2026. A new
download extends the sample and may include revised adjusted prices, so
figures will not match exactly.

## Reference

Jensen, T. I., Kelly, B., Malamud, S., and Pedersen, L. H. (2026),
[Machine Learning and the Implementable Efficient Frontier](https://doi.org/10.1093/rfs/hhag022),
The Review of Financial Studies.

This project is inspired by the paper's focus on portfolio learning after
trading costs. It is a simplified independent experiment, not a replication
of its methodology or empirical results.