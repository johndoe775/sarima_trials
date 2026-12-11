from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Annotated

import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

AVERAGE_DAYS_IN_MONTH = 30.4375

app = FastAPI(title="ind-mix-track", description="Index mix return tracker (yfinance)")


class IndexSpec(BaseModel):
    ticker: str = Field(..., description="yfinance ticker, e.g. ^GSPC")
    ratio: float = Field(1.0, description="weight (n) of this index in the mix")


class MixRequest(BaseModel):
    start: date
    end: date
    indices: Annotated[list[IndexSpec], Field(min_length=1)]


class IndexResult(BaseModel):
    ticker: str
    x: float = Field(..., description="close at start")
    y: float = Field(..., description="close at end")
    t_months: float
    r_inc: float = Field(..., description="monthly growth rate: (y/x)^(1/t) - 1")
    contribution: float = Field(..., description="r_inc * ratio")


class MixResult(BaseModel):
    start: date
    end: date
    t_months: float
    indices: list[IndexResult]
    end_price: float = Field(..., description="sum of contributions")


@dataclass
class _Row:
    ticker: str
    ratio: float
    x: float
    y: float


def months_between(start: date, end: date) -> float:
    return (end - start).days / AVERAGE_DAYS_IN_MONTH


def fetch_close(ticker: str, start: date, end: date) -> tuple[float, float]:
    """Return (first close on/after start, last close on/before end) for ticker."""
    data = yf.download(
        ticker,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
    )
    if data is None or data.empty:
        raise ValueError(f"no price data for {ticker!r} in {start}..{end}")

    close: pd.Series = data["Close"].iloc[:, 0]
    close = close.dropna()
    if close.empty:
        raise ValueError(f"no valid closes for {ticker!r} in {start}..{end}")
    return float(close.iloc[0]), float(close.iloc[-1])


def compute_mix(start: date, end: date, specs: list[IndexSpec]) -> MixResult:
    t = months_between(start, end)
    if t <= 0:
        raise ValueError("end must be after start")

    rows: list[IndexResult] = []
    for spec in specs:
        x, y = fetch_close(spec.ticker, start, end)
        if x <= 0 or y <= 0:
            raise ValueError(f"non-positive close for {spec.ticker!r}")
        r_inc = (y / x) ** (1 / t) - 1
        rows.append(
            IndexResult(
                ticker=spec.ticker,
                x=x,
                y=y,
                t_months=round(t, 4),
                r_inc=r_inc,
                contribution=r_inc * spec.ratio,
            )
        )

    return MixResult(
        start=start,
        end=end,
        t_months=round(t, 4),
        indices=rows,
        end_price=sum(r.contribution for r in rows),
    )


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/mix", response_model=MixResult)
def mix(req: MixRequest) -> MixResult:
    try:
        return compute_mix(req.start, req.end, req.indices)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/index/{ticker}", response_model=MixResult)
def index(
    ticker: str,
    start: Annotated[date, Query(description="start date, e.g. 2024-01-01")],
    end: Annotated[date, Query(description="end date, e.g. 2026-12-01")],
    ratio: float = Query(1.0, description="weight (n)"),
) -> MixResult:
    try:
        return compute_mix(start, end, [IndexSpec(ticker=ticker, ratio=ratio)])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def parse_ticker_ratio(arg: str) -> IndexSpec:
    if ":" in arg:
        ticker, ratio = arg.rsplit(":", 1)
        try:
            return IndexSpec(ticker=ticker, ratio=float(ratio))
        except ValueError as exc:
            raise SystemExit(f"invalid ratio in {arg!r}: {exc}") from exc
    return IndexSpec(ticker=arg, ratio=1.0)


def run_cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Compute index mix growth from yfinance closes."
    )
    parser.add_argument(
        "indices",
        nargs="+",
        help="tickers, optionally TICKER:RATIO, e.g. '^GSPC:0.5' '^DJI:0.5'",
    )
    parser.add_argument("-s", "--start", required=True, type=date.fromisoformat)
    parser.add_argument("-e", "--end", required=True, type=date.fromisoformat)
    args = parser.parse_args(argv)

    try:
        result = compute_mix(args.start, args.end, [parse_ticker_ratio(a) for a in args.indices])
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_cli(sys.argv[1:])
    else:
        import uvicorn

        uvicorn.run(app, host="127.0.0.1", port=8000)
