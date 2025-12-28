import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from alpha_vantage.fundamentaldata import FundamentalData
from dotenv import load_dotenv
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import json


BASE_DIR = Path(__file__).resolve().parent
ALPHA_SLEEP_SECONDS = 12  # be conservative with rate limits


def find_dataset() -> Path:
    """Find a dataset file to use for training.

    Preference order:
      1. Unicorn_Companies.(csv/xlsx/xls) in BASE_DIR or BASE_DIR / 'Dataset'
      2. Any file whose name contains 'Unicorn' (any extension) in those folders
      3. First CSV/Excel file found (sorted by name)
    """
    # DEBUG: show what Python actually sees
    print("DEBUG - CWD:", os.getcwd())
    print("DEBUG - Files found (CWD):", os.listdir("."))
    search_dirs = [BASE_DIR, BASE_DIR / "Dataset"]
    for d in search_dirs:
        if d.exists():
            print(f"DEBUG - Files in {d}:", [p.name for p in d.iterdir()])

    # Collect candidate dataset files (csv/xlsx/xls) from both dirs
    candidates: list[Path] = []
    for d in search_dirs:
        if not d.exists():
            continue
        for p in d.iterdir():
            if not p.is_file():
                continue
            if p.suffix.lower() in {".csv", ".xlsx", ".xls"}:
                candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"No dataset file (.csv/.xlsx/.xls) found in {[str(d) for d in search_dirs]}."
        )

    # 1) Prefer Unicorn_Companies.*
    for p in candidates:
        if p.stem.lower() == "unicorn_companies":
            print(f"Using dataset file: {p}")
            return p

    # 2) Any file whose name contains 'unicorn'
    for p in sorted(candidates, key=lambda x: x.name.lower()):
        if "unicorn" in p.name.lower():
            print(f"Using dataset file (name contains 'Unicorn'): {p}")
            return p

    # 3) Fallback: first candidate
    chosen = sorted(candidates, key=lambda x: x.name.lower())[0]
    print(f"Using dataset file (fallback): {chosen}")
    return chosen


def load_alpha_client() -> FundamentalData:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("ALPHA_VANTAGE_KEY", "W51LOT3Q7JUXFAF9")
    if not api_key:
        raise RuntimeError("ALPHA_VANTAGE_KEY not found in environment or .env")
    return FundamentalData(key=api_key, output_format="pandas")


INDUSTRY_TICKER_MAP: Dict[str, str] = {
    "Fintech": "SQ",
    "Financial Services": "PYPL",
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


def get_overview_for_ticker(
    fd: FundamentalData,
    ticker: str,
    cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    ticker = ticker.upper()
    if ticker in cache:
        return cache[ticker]

    try:
        df, _ = fd.get_company_overview(symbol=ticker)
        if df.empty:
            cache[ticker] = {}
        else:
            cache[ticker] = df.iloc[0].to_dict()
    except Exception:
        cache[ticker] = {}

    # respect rate limits
    time.sleep(ALPHA_SLEEP_SECONDS)
    return cache[ticker]


def compute_market_multiple(overview: Dict[str, Any]) -> float:
    try:
        market_cap = float(overview.get("MarketCapitalization", "nan"))
        revenue_ttm = float(overview.get("RevenueTTM", "nan"))
    except ValueError:
        return float("nan")

    if revenue_ttm and revenue_ttm != 0:
        return market_cap / revenue_ttm
    return float("nan")


def enrich_with_alpha(df: pd.DataFrame) -> pd.DataFrame:
    """Add sector proxy features using Alpha Vantage.

    Uses sector-average imputation if individual calls fail.
    """
    if "Industry" not in df.columns:
        print("No 'Industry' column found; skipping API enrichment.")
        return df

    fd = load_alpha_client()
    cache: Dict[str, Dict[str, Any]] = {}

    sector_tickers = []
    sector_multiples = []

    for _, row in df.iterrows():
        industry = str(row.get("Industry", "")).strip()
        ticker = INDUSTRY_TICKER_MAP.get(industry, "SPY")
        overview = get_overview_for_ticker(fd, ticker, cache)
        multiple = compute_market_multiple(overview) if overview else float("nan")
        sector_tickers.append(ticker)
        sector_multiples.append(multiple)

    df["Sector_Proxy_Ticker"] = sector_tickers
    df["Sector_Market_Multiple"] = sector_multiples

    # Sector-average imputation
    if "Industry" in df.columns:
        df["Sector_Market_Multiple"] = df.groupby("Industry")[
            "Sector_Market_Multiple"
        ].transform(lambda s: s.fillna(s.mean()))

    # Global fallback
    if df["Sector_Market_Multiple"].isna().any():
        global_mean = df["Sector_Market_Multiple"].mean()
        df["Sector_Market_Multiple"] = df["Sector_Market_Multiple"].fillna(global_mean)

    return df


def _parse_currency_to_float(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", "")
    if s.startswith("$"):
        s = s[1:]
    multiplier = 1.0
    if s.endswith("B"):
        multiplier = 1.0
        s = s[:-1]
    elif s.endswith("M"):
        multiplier = 1e-3
        s = s[:-1]
    try:
        return float(s) * multiplier
    except ValueError:
        return np.nan


def prepare_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    target_col = "Valuation ($B)"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Fix typo on investors if present
    if "Select Inverstors" in df.columns and "Investors" not in df.columns:
        df = df.rename(columns={"Select Inverstors": "Investors"})

    # Currency columns
    df[target_col] = df[target_col].apply(_parse_currency_to_float)
    if "Total Raised" in df.columns:
        df["Total Raised"] = df["Total Raised"].apply(_parse_currency_to_float)

    y = df[target_col].astype(float)
    if y.isna().any():
        y = y.fillna(y.median())

    # Feature engineering: Years_to_Unicorn
    if "Date Joined" in df.columns and "Founded Year" in df.columns:
        joined_year = pd.to_datetime(df["Date Joined"], errors="coerce").dt.year
        df["Years_to_Unicorn"] = joined_year - df["Founded Year"]

    # Investor count
    if "Investors" in df.columns:
        df["Investor_Count"] = (
            df["Investors"].fillna("")
            .astype(str)
            .apply(lambda s: len({p.strip() for p in s.split(",") if p.strip()}))
        )

    # Drop target from features
    X = df.drop(columns=[target_col])

    # Drop obvious identifiers
    id_cols = ["Company", "Date Joined", "City", "Investors", "Select Inverstors"]
    existing_id = [c for c in id_cols if c in X.columns]
    if existing_id:
        X = X.drop(columns=existing_id)

    # One-hot encode Industry and Country if present
    cat_cols = [c for c in ["Industry", "Country"] if c in X.columns]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # Keep only numeric features
    X = X.select_dtypes(include=[np.number])

    # Fill remaining NaNs
    if X.isna().any().any():
        X = X.fillna(X.median(numeric_only=True))

    print("Final feature columns (train_1):", X.columns.tolist())
    print("X shape:", X.shape)

    return X, y


def train_model(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    base_params = dict(
        objective="reg:squarederror",
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        n_estimators=200,
        n_jobs=-1,
    )

    num_epochs = 25
    summary_interval = 2
    epoch_history: Dict[int, Dict[str, float]] = {}

    best_r2 = -np.inf
    best_model: XGBRegressor | None = None
    last_summary_epoch: int | None = None

    feature_names = list(X.columns)

    for epoch in range(1, num_epochs + 1):
        model = XGBRegressor(random_state=42 + epoch, **base_params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        mse = float(mean_squared_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))
        epoch_history[epoch] = {"MSE": mse, "R2": r2}

        if epoch % summary_interval == 0:
            print(f"\nEpoch {epoch} summary (XGBRegressor):")
            if last_summary_epoch is not None and last_summary_epoch in epoch_history:
                prev = epoch_history[last_summary_epoch]
                print(
                    f"  Epoch {last_summary_epoch}: MSE={prev['MSE']:.4f}, R2={prev['R2']:.4f}"
                )
            print(f"  Epoch {epoch}:  MSE={mse:.4f}, R2={r2:.4f}")

            if last_summary_epoch is not None and last_summary_epoch in epoch_history:
                prev_r2 = epoch_history[last_summary_epoch]["R2"]
                if prev_r2 != 0:
                    improvement = (r2 - prev_r2) / abs(prev_r2) * 100.0
                    print(f"  Improvement vs previous summary: {improvement:.2f}%")

            last_summary_epoch = epoch

        # Save best model checkpoint if R2 improves
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_json_path = BASE_DIR / "best_valuation_model.json"
            best_model.save_model(str(best_json_path))
            print(
                f"Saved improved model checkpoint to {best_json_path.name} (epoch={epoch}, R2={r2:.4f})"
            )

    # Persist metadata (feature names + epoch history) in a JSON file
    final_model = best_model if best_model is not None else model
    metadata = {
        "feature_names": feature_names,
        "epoch_history": epoch_history,
        "best_r2": best_r2,
        "best_model_name": "XGBRegressor",
    }
    meta_path = BASE_DIR / "model_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"\nSaved model metadata to {meta_path}")

    return {
        "epoch_history": epoch_history,
        "best_r2": best_r2,
        "metadata_path": meta_path,
    }


def main() -> None:
    data_path = find_dataset()
    # Load CSV or Excel depending on extension
    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
    else:
        df = pd.read_excel(data_path)
    print(f"Loaded dataset from {data_path} with shape: {df.shape}")

    # Persist category mappings for UI (Industries and Countries before encoding)
    mappings = {}
    if "Industry" in df.columns:
        mappings["industries"] = sorted(
            {str(v).strip() for v in df["Industry"].dropna().unique() if str(v).strip()}
        )
    if "Country" in df.columns:
        mappings["countries"] = sorted(
            {str(v).strip() for v in df["Country"].dropna().unique() if str(v).strip()}
        )
    if mappings:
        mapping_path = BASE_DIR / "category_mappings.json"
        with mapping_path.open("w", encoding="utf-8") as f:
            json.dump(mappings, f, ensure_ascii=False, indent=2)
        print(f"Saved category mappings to {mapping_path}")

    # Enrich with Alpha Vantage (robust to failures via sector-average)
    try:
        df = enrich_with_alpha(df)
    except Exception as exc:
        print(f"WARNING: API enrichment failed ({exc}); continuing without extra features.")

    X, y = prepare_data(df)
    train_model(X, y)


if __name__ == "__main__":
    main()
