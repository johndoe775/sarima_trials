from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import optuna
import yfinance as yf

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TICKERS = [
    "NIFTYBEES.NS",
    "JUNIORBEES.NS",
    "MID150BEES.NS",
    "HDFCSML250.NS",
    "GOLDBEES.NS",
]


def fetch_growth_multiple(ticker: str, start: date, end: date) -> float:
    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
    )
    if df is None or df.empty:
        raise ValueError(f"No data for {ticker}")
    close = df["Close"].iloc[:, 0].dropna()
    if close.empty:
        raise ValueError(f"No valid closes for {ticker}")
    return float(close.iloc[-1]) / float(close.iloc[0])


GOLD_IDX = 4


def objective(trial: optuna.Trial, years: int, end_date: date) -> float:
    start = end_date - timedelta(days=years * 365)

    min_weight = 0.15
    gold_max = 0.15

    remaining = 1.0 - min_weight * 4 - gold_max
    if remaining < 0:
        raise ValueError("Constraints infeasible: 4*15% + 15% > 100%")

    w0 = trial.suggest_float("w_0", min_weight, min_weight + remaining)
    w1 = trial.suggest_float("w_1", min_weight, min_weight + remaining)
    w2 = trial.suggest_float("w_2", min_weight, min_weight + remaining)
    w3 = trial.suggest_float("w_3", min_weight, min_weight + remaining)

    sum_four = w0 + w1 + w2 + w3
    w4 = 1.0 - sum_four

    if w4 < 0 or w4 > gold_max:
        return 0.0

    weights = [w0, w1, w2, w3, w4]

    portfolio_growth = 0.0
    for ticker, weight in zip(TICKERS, weights):
        try:
            growth = fetch_growth_multiple(ticker, start, end_date)
            portfolio_growth += growth * weight
        except Exception:
            return 0.0

    return portfolio_growth


def run_optimization(
    years: int,
    end_date: date,
    n_trials: int,
    study_name: str,
    storage: str | None,
) -> optuna.Study:
    sampler = optuna.samplers.TPESampler(seed=42, multivariate=True)
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        load_if_exists=True,
    )

    def obj(trial: optuna.Trial) -> float:
        return objective(trial, years, end_date)

    study.optimize(obj, n_trials=n_trials, show_progress_bar=True)
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description="Bayesian optimization for index mix ratios")
    parser.add_argument("-y", "--years", type=int, default=10, help="Lookback years")
    parser.add_argument("-e", "--end-date", type=date.fromisoformat, default=date.today(), help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("-n", "--trials", type=int, default=200, help="Number of Optuna trials")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL (e.g. sqlite:///study.db)")
    parser.add_argument("--study-name", type=str, default="index-mix-optimization")
    parser.add_argument("--output", type=Path, default=Path("best_ratios.json"))
    args = parser.parse_args()

    end_date = args.end_date
    print(f"Optimizing for {len(TICKERS)} tickers over {args.years} years ending {end_date}")
    print(f"Constraints: Gold (GOLDBEES.NS) ≤ 15%, others ≥ 15% each")
    print(f"Tickers: {TICKERS}")

    study = run_optimization(
        years=args.years,
        end_date=end_date,
        n_trials=args.trials,
        study_name=args.study_name,
        storage=args.storage,
    )

    best_params = study.best_params
    weights = [best_params[f"w_{i}"] for i in range(4)]
    weights.append(1.0 - sum(weights))

    result = {
        "years": args.years,
        "end_date": end_date.isoformat(),
        "tickers": TICKERS,
        "best_value": study.best_value,
        "constraints": {
            "gold_max": 0.15,
            "others_min": 0.15,
        },
        "optimal_ratios": {TICKERS[i]: weights[i] for i in range(len(TICKERS))},
        "optimal_ratios_list": weights,
    }

    args.output.write_text(json.dumps(result, indent=2))
    print(f"\nBest portfolio growth (sum y*w): {study.best_value:.4f}")
    print(f"Results saved to {args.output}")
    print("\nOptimal ratios (constrained):")
    for ticker, ratio in zip(TICKERS, weights):
        print(f"  {ticker}: {ratio:.4f} ({ratio*100:.2f}%)")

    print("\nBest trial details:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()