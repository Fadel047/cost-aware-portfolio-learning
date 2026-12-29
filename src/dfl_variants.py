"""Does DFL improve with more iterations, or with a penalty equal to the real cost?"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from backtest_baselines import compute_metrics
from decision_focused import fit_forecast
from portfolio import (
    COST_RATE, DATA, LOOKBACK, load_data, optimize, ridge_forecasts, run_backtest,
)


ROOT = Path(__file__).resolve().parents[1]
PTO = json.loads((ROOT / "config/pto_selected.json").read_text())
DFL = json.loads((ROOT / "config/dfl.json").read_text())
VARIANTS = {
    "more_iterations": {"penalty": PTO["penalty"], "max_iterations": 200},
    "true_cost_penalty": {"penalty": COST_RATE, "max_iterations": 60},
}


@lru_cache(maxsize=1)
def inputs(data_dir=DATA, start=DFL["start_date"]):
    data = load_data(data_dir, start)
    returns, features, targets, signal_pos, exec_pos, signals, _ = data
    start = pd.Timestamp(start)
    valid = [i for i in signals if returns.index[exec_pos[i]] >= start]

    covariance = np.full((len(features), returns.shape[1], returns.shape[1]), np.nan)
    for i in range(valid[0] - PTO["window"] - 1, valid[-1] + 1):
        history = returns.iloc[signal_pos[i] - LOOKBACK + 1:signal_pos[i] + 1]
        covariance[i] = LedoitWolf().fit(history.to_numpy()).covariance_ * 21

    growth = (1 + returns).cumprod().to_numpy()
    signal_growth, execution_growth = np.ones_like(targets), np.ones_like(targets)
    for i in range(1, len(features) - 1):
        signal_growth[i] = growth[signal_pos[i]] / growth[exec_pos[i - 1]]
        execution_growth[i] = growth[exec_pos[i]] / growth[exec_pos[i - 1]]

    return data, valid, covariance, signal_growth, execution_growth


def fit(job):
    settings, i, period = job
    data, _, covariance, signal_growth, execution_growth = inputs(*period)
    prediction, diagnostics, _ = fit_forecast(
        data[1], data[2], i, PTO["window"], PTO["alpha"], covariance,
        signal_growth, execution_growth, PTO["gamma"], settings["penalty"],
        DFL["regularization"], settings["max_iterations"],
    )
    return i, prediction, diagnostics["converged"]


def main():
    data, valid, covariance, *_ = inputs()
    returns, features, targets, signal_pos, exec_pos, signals, _ = data
    ridge = ridge_forecasts(features, targets, valid, PTO["alpha"], PTO["window"])

    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        fits = {
            name: list(pool.map(fit, [(settings, i, ()) for i in valid]))
            for name, settings in VARIANTS.items()
        }

    rows = []
    for name, settings in VARIANTS.items():
        selected = fits[name]
        dfl = {i: prediction for i, prediction, _ in selected}
        for model, forecasts in (("ridge", ridge), ("dfl", dfl)):
            performance, _ = run_backtest(
                returns, signal_pos, exec_pos, signals,
                lambda i, previous: optimize(
                    forecasts[i], covariance[i], PTO["gamma"],
                    settings["penalty"], previous,
                ),
                model, DFL["start_date"],
            )
            metrics = compute_metrics(performance)
            rows.append({
                "variant": name,
                "model": model,
                "annual_return": metrics["annual_return"],
                "sharpe": metrics["sharpe_rf0"],
                "traded_after_entry": performance["turnover"].sum() - 1,
                "converged_fits": sum(f[2] for f in selected) if model == "dfl" else np.nan,
                "fits": len(selected) if model == "dfl" else np.nan,
            })

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results/dfl_variants.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
