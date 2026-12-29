"""Why the learned portfolios fail: activity, penalty, start date, model, selection, noise."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from backtest_baselines import compute_metrics
from portfolio import (
    COST_RATE, load_data, optimize, ridge_forecasts, run_backtest, training_window,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TEST_START = pd.Timestamp("2022-01-01")
COMMON_START = pd.Timestamp("2023-08-01")
PENALTIES = [0, 0.001, 0.003, 0.01, 0.03]
START_DATES = pd.date_range("2018-01-01", "2023-07-01", freq="6MS")
N_BOOTSTRAP = 3000
BLOCK_DAYS = 21
SEED = 0


class AssetMean:
    """Historical mean return of each ETF: no signal at all."""

    def fit(self, x, y):
        self.means = np.array([y[x[:, 5 + j] == 1].mean() for j in range(x.shape[1] - 5)])
        return self

    def predict(self, x):
        return x[:, 5:] @ self.means


# Fixed settings, not tuned here. Ridge keeps the alpha selected on 2018-2021.
MODELS = {
    "historical_mean": AssetMean(),
    "ols": make_pipeline(StandardScaler(with_std=False), LinearRegression()),
    "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
    "lasso_cv": make_pipeline(StandardScaler(), LassoCV(cv=5)),
    "random_forest": RandomForestRegressor(200, min_samples_leaf=10, random_state=0),
    "gradient_boosting": HistGradientBoostingRegressor(random_state=0),
    "svr": make_pipeline(StandardScaler(), SVR(C=0.01, epsilon=0.01)),
}


def backtest(data, forecasts, gamma, penalty, start):
    returns, _, _, signal_pos, exec_pos, signals, covariance = data
    return run_backtest(
        returns, signal_pos, exec_pos, signals,
        lambda i, previous: optimize(
            forecasts[i], covariance[i], gamma, penalty, previous
        ),
        "ridge", start,
    )


def signals_from(data, start):
    returns, _, _, _, exec_pos, signals, _ = data
    return [i for i in signals if returns.index[exec_pos[i]] >= start]


def penalty_sensitivity(data, forecasts, gamma):
    rows = []
    for penalty in PENALTIES:
        performance, weights = backtest(data, forecasts, gamma, penalty, TEST_START)
        rows.append({
            "penalty": penalty,
            "sharpe": compute_metrics(performance)["sharpe_rf0"],
            "traded_after_entry": performance["turnover"].sum() - 1,
            "mean_ief_weight": weights["IEF"].mean(),
        })
    return pd.DataFrame(rows)


def start_date_sensitivity(data, forecasts, gamma, penalty):
    # Same model and settings; only the first purchase date changes.
    rows = []
    for start in START_DATES:
        _, weights = backtest(data, forecasts, gamma, penalty, start)
        common = weights[weights["Date"] >= COMMON_START]
        rows.append({"start": start.date(), "mean_ief_weight": common["IEF"].mean()})
    return pd.DataFrame(rows)


def evaluate_model(name, window, gamma, penalty):
    data = load_data()
    returns, features, targets, *_ = data
    model, forecasts = MODELS[name], {}
    signals = signals_from(data, TEST_START)
    for i in signals:
        x, y = training_window(features, targets, i, window)
        model.fit(x.reshape(-1, x.shape[-1]), y.ravel())
        forecasts[i] = model.predict(features[i])

    scored = [i for i in signals if np.isfinite(targets[i]).all()]
    predicted = pd.DataFrame([forecasts[i] for i in scored])
    realized = pd.DataFrame(targets[scored])
    row = {
        "model": name,
        "mse_vs_zero": ((predicted - realized) ** 2).to_numpy().mean()
        / (realized ** 2).to_numpy().mean(),
        "rank_ic": predicted.corrwith(realized, axis=1, method="spearman").mean(),
    }
    for label, value in (("selected", penalty), ("true_cost", COST_RATE)):
        performance, _ = backtest(data, forecasts, gamma, value, TEST_START)
        row[f"sharpe_{label}_penalty"] = compute_metrics(performance)["sharpe_rf0"]
    return row


def evaluate_group(group):
    # One worker handles every configuration sharing the same Ridge forecasts.
    data = load_data()
    alpha, window = group[0]["alpha"], int(group[0]["window"])
    forecasts = ridge_forecasts(
        data[1], data[2], signals_from(data, TEST_START), alpha, window
    )
    rows = []
    for config in group:
        performance, _ = backtest(
            data, forecasts, config["gamma"], config["lambda"], TEST_START
        )
        rows.append({
            **{key: config[key] for key in ("alpha", "window", "gamma", "lambda")},
            "validation_sharpe": config["sharpe_rf0"],
            "test_sharpe": compute_metrics(performance)["sharpe_rf0"],
        })
    return rows


def selection_value(pool):
    tuning = pd.read_csv(RESULTS / "pto_tuning_validation.csv")
    groups = [g.to_dict("records") for _, g in tuning.groupby(["alpha", "window"])]
    return pd.DataFrame([row for rows in pool.map(evaluate_group, groups) for row in rows])


def sharpe(values):
    return values.mean(axis=0) / values.std(axis=0) * np.sqrt(252)


def bootstrap_sharpe_gaps(daily, pairs):
    # Circular block bootstrap; the same days are drawn for every strategy.
    rng = np.random.default_rng(SEED)
    values, n = daily.to_numpy(), len(daily)
    draws = []
    for _ in range(N_BOOTSTRAP):
        starts = rng.integers(0, n, n // BLOCK_DAYS + 1)
        index = ((starts[:, None] + np.arange(BLOCK_DAYS)) % n).ravel()[:n]
        draws.append(sharpe(values[index]))
    draws = pd.DataFrame(draws, columns=daily.columns)
    observed = pd.Series(sharpe(values), index=daily.columns)
    return pd.DataFrame([{
        "gap": f"{a} - {b}",
        "observed": observed[a] - observed[b],
        "low_2.5%": (draws[a] - draws[b]).quantile(0.025),
        "high_97.5%": (draws[a] - draws[b]).quantile(0.975),
    } for a, b in pairs])


def main():
    config = json.loads((ROOT / "config/pto_selected.json").read_text())
    gamma, penalty = config["gamma"], config["penalty"]
    summary = pd.read_csv(RESULTS / "dfl_summary.csv", index_col=0)
    daily = pd.read_csv(RESULTS / "dfl_returns.csv", index_col=0, parse_dates=True)

    data = load_data()
    forecasts = ridge_forecasts(
        data[1], data[2], signals_from(data, START_DATES[0]),
        config["alpha"], config["window"],
    )

    activity = (summary["total_cost_rate_sum"] / COST_RATE - 1).rename("traded_after_entry")
    tables = {
        "activity": activity.rename_axis("strategy").reset_index(),
        "penalty": penalty_sensitivity(data, forecasts, gamma),
        "start_date": start_date_sensitivity(data, forecasts, gamma, penalty),
        "bootstrap": bootstrap_sharpe_gaps(daily, [
            ("dfl", "ridge_tuned"),
            ("inverse_volatility", "ridge_tuned"),
            ("inverse_volatility", "equal_weight"),
        ]),
    }
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [
            pool.submit(evaluate_model, name, config["window"], gamma, penalty)
            for name in MODELS
        ]
        selection = selection_value(pool)
        tables["models"] = pd.DataFrame([job.result() for job in jobs])

    for name, table in tables.items():
        table.to_csv(RESULTS / f"robustness_{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")

    selection.to_csv(RESULTS / "robustness_selection.csv", index=False)
    benchmark = summary.loc["equal_weight", "sharpe_rf0"]
    rank = selection["validation_sharpe"].corr(selection["test_sharpe"], method="spearman")
    print(f"\nselection\nConfigurations: {len(selection)}")
    print(f"Validation/test Sharpe rank correlation: {rank:.3f}")
    print(f"Share beating equal weight: {(selection['test_sharpe'] > benchmark).mean():.1%}")


if __name__ == "__main__":
    main()
