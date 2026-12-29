"""Earlier-period test of the frozen models, on years never used to evaluate them.

Rules fixed before the first run:
- same code, features and settings as the reported 2022-2026 comparison;
- trades start as soon as the required history exists and end on 2017-11-30,
  the day before the first DFL validation block;
- the main comparison is the net Sharpe ratio of DFL, Ridge and equal weight;
- the result is reported whatever it is, and no setting is changed afterwards.

The start-date check was added after seeing the result, to interpret it.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yfinance as yf

from backtest_baselines import compute_metrics, compute_weights
from dfl_variants import DFL, PTO, ROOT, fit, inputs
from download_data import TICKERS
from portfolio import DATA, LOOKBACK, optimize, ridge_forecasts, run_backtest
from robustness import bootstrap_sharpe_gaps, sharpe


HOLDOUT = DATA / "holdout"
FIRST_PRICE = "2004-11-18"
END = "2017-11-30"
LATE_STARTS = pd.date_range("2012-01-01", "2014-07-01", freq="3MS")
COMMON_START = "2014-07-05"
BENCHMARKS = ["equal_weight", "inverse_volatility", "minimum_variance"]


def download():
    path = HOLDOUT / "daily_returns.csv"
    if path.exists():
        return
    prices = yf.download(
        TICKERS, start=FIRST_PRICE, end="2017-12-01",
        auto_adjust=True, progress=False,
    )["Close"][TICKERS]
    returns = prices.pct_change(fill_method=None).iloc[1:]
    if returns.empty or returns.isna().any().any() or str(returns.index[-1].date()) != END:
        raise ValueError("Incomplete holdout data.")
    HOLDOUT.mkdir(parents=True, exist_ok=True)
    returns.rename_axis("Date").to_csv(path)


def first_trade_date():
    # The first Ridge window needs a full covariance history before it starts.
    dates = pd.read_csv(HOLDOUT / "daily_returns.csv", index_col="Date", parse_dates=True).index
    month_ends = pd.Series(dates, index=dates).groupby(dates.to_period("M")).last()
    enough = [k for k, d in enumerate(month_ends) if dates.get_loc(d) + 1 >= LOOKBACK]
    signal = month_ends.iloc[enough[0] + PTO["window"] + 1]
    return str(dates[dates.get_loc(signal) + 1].date())


def main():
    download()
    period = (HOLDOUT, first_trade_date())
    data, valid, covariance, *_ = inputs(*period)
    returns, features, targets, signal_pos, exec_pos, signals, _ = data
    settings = {"penalty": PTO["penalty"], "max_iterations": DFL["max_iterations"]}

    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        fits = list(pool.map(fit, [(settings, i, period) for i in valid]))

    forecasts = {
        "ridge": ridge_forecasts(features, targets, valid, PTO["alpha"], PTO["window"]),
        "dfl": {i: prediction for i, prediction, _ in fits},
    }

    def target(i, previous, strategy):
        if strategy in forecasts:
            return optimize(
                forecasts[strategy][i], covariance[i],
                PTO["gamma"], PTO["penalty"], previous,
            )
        history = returns.iloc[signal_pos[i] - LOOKBACK + 1:signal_pos[i] + 1]
        return compute_weights(history, strategy)

    def backtest(strategy, start):
        return run_backtest(
            returns, signal_pos, exec_pos, signals,
            lambda i, previous: target(i, previous, strategy), strategy, start,
        )

    metrics, daily = {}, {}
    for strategy in BENCHMARKS + list(forecasts):
        performance, weights = backtest(strategy, period[1])
        metrics[strategy] = compute_metrics(performance)
        metrics[strategy]["traded_after_entry"] = performance["turnover"].sum() - 1
        metrics[strategy]["mean_ief_weight"] = weights["IEF"].mean()
        daily[strategy] = performance["net_return"]

    summary = pd.DataFrame(metrics).T.rename_axis("strategy")
    gaps = bootstrap_sharpe_gaps(pd.DataFrame(daily), [
        ("dfl", "ridge"), ("dfl", "equal_weight"), ("ridge", "equal_weight"),
    ])
    summary.to_csv(ROOT / "results/holdout_summary.csv")
    gaps.to_csv(ROOT / "results/holdout_bootstrap.csv", index=False)

    starts = pd.DataFrame([{
        "start": start.date(),
        **{
            strategy: sharpe(backtest(strategy, start)[0]["net_return"][COMMON_START:])
            for strategy in ["equal_weight", "minimum_variance", "ridge", "dfl"]
        },
    } for start in LATE_STARTS])
    starts.to_csv(ROOT / "results/holdout_start_dates.csv", index=False)

    print(f"Holdout: {period[1]} to {returns.index[-1].date()}, {len(valid)} rebalances, "
          f"{sum(f[2] for f in fits)} converged fits")
    print(summary[[
        "annual_return", "sharpe_rf0", "max_drawdown",
        "traded_after_entry", "mean_ief_weight",
    ]].round(4).to_string())
    print(gaps.round(3).to_string(index=False))
    print(f"\nSharpe from {COMMON_START}, by first purchase date")
    print(starts.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
