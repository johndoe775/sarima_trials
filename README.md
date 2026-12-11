# Index Mix Tracker & Optimizer

Tools for tracking and optimizing Indian ETF portfolio allocations using yfinance data.

## Components

### 1. FastAPI Server (`main.py`)
REST API for calculating index mix growth.

**Endpoints:**
- `GET /` - Health check
- `GET /index/{ticker}` - Single ticker growth
- `POST /mix` - Portfolio mix growth

**Run:**
```bash
uv run python main.py
```

**CLI:**
```bash
uv run python main.py -s 2020-01-01 -e 2024-01-01 "^GSPC:0.5" "^DJI:0.5"
```

### 2. FastMCP Server (`mcp_server.py`)
MCP tool for AI assistants.

**Tool:** `calculate_index_mix(years, tickers, ratios, end_date?)`

**Run:**
```bash
uv run python mcp_server.py
```

**Claude Desktop config:**
```json
{
  "mcpServers": {
    "index-mix-track": {
      "command": "uv",
      "args": ["run", "python", "mcp_server.py"],
      "cwd": "/path/to/ind_mix_track"
    }
  }
}
```

### 3. Bayesian Optimizer (`optimizer/bayesian_optimize.py`)
Find optimal portfolio weights with constraints.

**Constraints:** Gold ≤ 15%, all others ≥ 15%

**Run:**
```bash
cd optimizer
uv run python bayesian_optimize.py -y 10 -n 200
```

### 4. Sweep Analysis (`optimizer/sweep_years.py`)
Compare optimal weights across lookback periods (10-20 years).

**Run:**
```bash
cd optimizer
uv run python sweep_years.py
```

## Example Results (10-year lookback)

| Ticker | Optimal Weight |
|--------|---------------|
| NIFTYBEES.NS | 34.28% |
| JUNIORBEES.NS | 21.08% |
| MID150BEES.NS | 15.08% |
| HDFCSML250.NS | 15.04% |
| GOLDBEES.NS | 14.52% |

**Portfolio Growth:** 3.00x

## Requirements
- Python 3.12+
- Dependencies: `fastapi`, `uvicorn`, `yfinance`, `pandas`, `optuna`, `pydantic`

Install with:
```bash
uv sync
```