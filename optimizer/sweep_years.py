from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import optuna
import yfinance as yf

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


def optimize_for_years(years: int, end_date: date, n_trials: int = 100) -> dict:
    start = end_date - timedelta(days=years * 365)

    def objective(trial: optuna.Trial) -> float:
        min_weight = 0.15
        gold_max = 0.15
        remaining = 1.0 - min_weight * 4 - gold_max
        if remaining < 0:
            return 0.0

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

    sampler = optuna.samplers.TPESampler(seed=42, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    weights = [best_params[f"w_{i}"] for i in range(4)]
    weights.append(1.0 - sum(weights))

    growth_mults = [fetch_growth_multiple(t, start, end_date) for t in TICKERS]

    return {
        "years": years,
        "weights": weights,
        "growth": study.best_value,
        "growth_multiples": growth_mults,
    }


def main():
    end_date = date.today()
    results = []

    for years in range(10, 21):
        print(f"Optimizing for {years} years...", end=" ", flush=True)
        try:
            result = optimize_for_years(years, end_date, n_trials=100)
            results.append(result)
            print(f"growth={result['growth']:.4f}")
        except Exception as e:
            print(f"FAILED: {e}")
            results.append({"years": years, "error": str(e)})

    output = {
        "end_date": end_date.isoformat(),
        "constraints": {"gold_max": 0.15, "others_min": 0.15},
        "results": results,
    }

    Path("sweep_results.json").write_text(json.dumps(output, indent=2))
    print("\nResults saved to sweep_results.json")

    print("\n" + "=" * 100)
    print("OPTIMAL WEIGHTS TABLE (10-20 years lookback)")
    print("=" * 100)
    header = f"{'Years':>5} | {'NIFTYBEES':>10} | {'JUNIORBEES':>10} | {'MID150BEES':>10} | {'HDFCSML250':>10} | {'GOLDBEES':>8} | {'Growth':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        if "error" in r:
            print(f"{r['years']:>5} | ERROR: {r['error']}")
        else:
            w = r["weights"]
            print(f"{r['years']:>5} | {w[0]*100:>9.2f}% | {w[1]*100:>9.2f}% | {w[2]*100:>9.2f}% | {w[3]*100:>9.2f}% | {w[4]*100:>7.2f}% | {r['growth']:>7.4f}x")


if __name__ == "__main__":
    main()