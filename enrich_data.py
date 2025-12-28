import os
import time
from pathlib import Path
from typing import Dict, Any

import pandas as pd
from dotenv import load_dotenv
from alpha_vantage.fundamentaldata import FundamentalData


ALPHA_SLEEP_SECONDS = 12  # Alpha Vantage free tier: 5 calls/minute; be conservative
BASE_DIR = Path(__file__).resolve().parent


# Simple mapping from unicorn industry labels to representative public tickers
INDUSTRY_TICKER_MAP: Dict[str, str] = {
    # You can extend/tune this mapping based on your dataset
    "Fintech": "SQ",  # Block (formerly Square)
    "Financial Services": "PYPL",  # PayPal
    "E-commerce": "AMZN",
    "Retail": "AMZN",
    "Artificial Intelligence": "GOOGL",
    "Data": "SNOW",
    "Logistics": "FDX",
    "Transportation": "UBER",
    "Health": "UNH",
    "Healthcare": "UNH",
    "Edtech": "DUOL",
}


def load_alpha_client() -> FundamentalData:
    load_dotenv()
    api_key = os.getenv("ALPHA_VANTAGE_KEY")
    if not api_key:
        raise RuntimeError("ALPHA_VANTAGE_KEY not found in environment/.env")
    return FundamentalData(key=api_key, output_format="pandas")


def get_overview_for_ticker(
    fd: FundamentalData,
    ticker: str,
    cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Fetch and cache Alpha Vantage OVERVIEW for a given ticker.

    Returns a plain dict of key metrics; missing or failed calls return {}.
    """
    ticker = ticker.upper()
    if ticker in cache:
        return cache[ticker]

    try:
        df, _ = fd.get_company_overview(symbol=ticker)
        if df.empty:
            cache[ticker] = {}
        else:
            # df is 1-row DataFrame with overview fields as columns
            row = df.iloc[0].to_dict()
            cache[ticker] = row
    except Exception:
        cache[ticker] = {}

    # Respect rate limits
    time.sleep(ALPHA_SLEEP_SECONDS)
    return cache[ticker]


def compute_market_multiple(overview: Dict[str, Any]) -> float:
    """Compute a simple market multiple, e.g., MarketCap / RevenueTTM.

    Returns NaN if required fields are missing or invalid.
    """
    import numpy as np

    try:
        market_cap = float(overview.get("MarketCapitalization", "nan"))
        revenue_ttm = float(overview.get("RevenueTTM", "nan"))
    except ValueError:
        return float("nan")

    if revenue_ttm and revenue_ttm != 0:
        return market_cap / revenue_ttm
    return float("nan")


def enrich_unicorns(
    input_csv: str | None = None,
    output_csv: str | None = None,
) -> None:
    """Enrich unicorn dataset with sector metrics from Alpha Vantage.

    Smart CSV discovery:
      - If input_csv is provided, use it (relative to BASE_DIR if needed).
      - Else search BASE_DIR for any .csv file whose name contains
        'unicorn' or 'company' (case-insensitive).
      - If multiple candidates, pick the largest by size.
    """
    # Resolve output path (always Enriched_Unicorns.csv by default)
    output_path = Path(output_csv) if output_csv is not None else BASE_DIR / "Enriched_Unicorns.csv"

    # Debug: show what files Python sees in BASE_DIR
    print(f"DEBUG: Files seen by script: {[p.name for p in BASE_DIR.iterdir()]}")

    # Smart search for input CSV
    if input_csv is not None:
        input_path = Path(input_csv)
        if not input_path.is_absolute():
            input_path = BASE_DIR / input_path
        if not input_path.exists():
            raise FileNotFoundError(f"Specified input CSV not found: {input_path}")
    else:
        # Look for any .csv whose name contains 'unicorn' or 'company' (case-insensitive)
        candidates = []
        for p in BASE_DIR.glob("*.csv"):
            name_lower = p.name.lower()
            if "unicorn" in name_lower or "company" in name_lower:
                candidates.append(p)

        if not candidates:
            raise FileNotFoundError(
                f"STOP: No CSV with 'Unicorn' or 'Company' in the name was found in {BASE_DIR}."
            )

        # Pick the largest matching CSV as the most likely dataset
        candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
        input_path = candidates[0]

    print(f"Targeting dataset: {input_path.name}")

    # Load base unicorn dataset
    df = pd.read_csv(input_path)

    if "Industry" not in df.columns:
        raise ValueError("Expected an 'Industry' column in Unicorn_Companies.csv")

    fd = load_alpha_client()
    cache: Dict[str, Dict[str, Any]] = {}

    # Containers for new features
    sector_tickers = []
    sector_revenues = []
    sector_ebitdas = []
    sector_multiples = []

    for _, row in df.iterrows():
        industry = str(row.get("Industry", "")).strip()
        ticker = INDUSTRY_TICKER_MAP.get(industry)

        if not ticker:
            # Fallback: try a generic large-cap benchmark
            ticker = "SPY"  # S&P 500 ETF as a very rough proxy

        overview = get_overview_for_ticker(fd, ticker, cache)

        revenue = overview.get("RevenueTTM")
        ebitda = overview.get("EBITDA")
        multiple = compute_market_multiple(overview) if overview else float("nan")

        sector_tickers.append(ticker)
        sector_revenues.append(revenue)
        sector_ebitdas.append(ebitda)
        sector_multiples.append(multiple)

    df["Sector_Proxy_Ticker"] = sector_tickers
    df["Sector_Revenue_TTM"] = sector_revenues
    df["Sector_EBITDA"] = sector_ebitdas
    df["Sector_Market_Multiple"] = sector_multiples

    df.to_csv(output_path, index=False)
    abs_path = output_path.resolve()
    print(f"Saved enriched dataset to {abs_path}")
    print(f"File successfully saved at: {abs_path}")


if __name__ == "__main__":
    enrich_unicorns()
