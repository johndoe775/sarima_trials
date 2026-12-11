from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Annotated

import yfinance as yf
from fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP("index-mix-mcp")


@dataclass
class TickerResult:
    ticker: str
    x: float
    y: float
    ratio: float
    normalized_ratio: float
    y_times_ratio: float
    start_date: str
    end_date: str


@mcp.tool
def calculate_index_mix(
    years: Annotated[int, Field(ge=1, le=50, description="Years to look behind from end_date")],
    tickers: Annotated[list[str], Field(min_length=1, description="List of yfinance tickers")],
    ratios: Annotated[list[float], Field(min_length=1, description="Ratio/weight for each ticker")],
    end_date: Annotated[str | None, Field(description="End date YYYY-MM-DD (default: today)")] = None,
) -> str:
    """
    Calculate growth multiples for a basket of tickers over a lookback period.
    
    For each ticker:
    - x = 1 (normalized)
    - y = current_price / price_at_start (growth multiple)
    - y * ratio = weighted growth
    
    Returns JSON with per-ticker results and sum of y*ratio.
    """
    if len(tickers) != len(ratios):
        raise ValueError(f"tickers ({len(tickers)}) and ratios ({len(ratios)}) must have same length")

    total_ratio = sum(ratios)
    if total_ratio <= 0:
        raise ValueError("sum of ratios must be positive")
    normalized_ratios = [r / total_ratio for r in ratios]

    end = date.fromisoformat(end_date) if end_date else date.today()
    start = end - timedelta(days=years * 365)

    results: list[TickerResult] = []
    total_y_times_ratio = 0.0

    for ticker, ratio, norm_ratio in zip(tickers, ratios, normalized_ratios):
        df = yf.download(
            ticker,
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=True,
            progress=False,
        )
        if df is None or df.empty:
            raise ValueError(f"No price data for {ticker!r} in {start}..{end}")

        close = df["Close"].iloc[:, 0].dropna()
        if close.empty:
            raise ValueError(f"No valid closes for {ticker!r} in {start}..{end}")

        price_start = float(close.iloc[0])
        price_end = float(close.iloc[-1])
        y = price_end / price_start
        y_times_ratio = y * norm_ratio

        results.append(
            TickerResult(
                ticker=ticker,
                x=1.0,
                y=round(y, 4),
                ratio=ratio,
                normalized_ratio=round(norm_ratio, 4),
                y_times_ratio=round(y_times_ratio, 4),
                start_date=start.isoformat(),
                end_date=end.isoformat(),
            )
        )
        total_y_times_ratio += y_times_ratio

    output = {
        "lookback_years": years,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "original_ratios": ratios,
        "normalized_ratios": [round(r, 4) for r in normalized_ratios],
        "tickers": [
            {
                "ticker": r.ticker,
                "x": r.x,
                "y": r.y,
                "ratio": r.ratio,
                "normalized_ratio": r.normalized_ratio,
                "y_times_ratio": r.y_times_ratio,
            }
            for r in results
        ],
        "sum_y_times_ratio": round(total_y_times_ratio, 4),
    }

    return json.dumps(output, indent=2)


if __name__ == "__main__":
    mcp.run()