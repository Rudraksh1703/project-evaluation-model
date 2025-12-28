import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from xgboost import Booster, DMatrix


BASE_DIR = Path(__file__).resolve().parent
BEST_MODEL_JSON = BASE_DIR / "best_valuation_model.json"
METADATA_PATH = BASE_DIR / "model_metadata.json"
CATEGORY_MAPPING_PATH = BASE_DIR / "category_mappings.json"
ENRICHED_PATH = BASE_DIR / "Enriched_Unicorns.csv"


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


def build_feature_frame(
    records: List[Dict[str, Any]],
    feature_names: List[str],
    enriched_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = pd.DataFrame(records)

    # Currency parsing
    if "Valuation ($B)" in df.columns:
        df["Valuation ($B)"] = df["Valuation ($B)"].apply(_parse_currency_to_float)
    if "Total Raised" in df.columns:
        df["Total Raised"] = df["Total Raised"].apply(_parse_currency_to_float)

    # Feature engineering: Years_to_Unicorn (may already be provided)
    if "Years_to_Unicorn" not in df.columns and {"Date Joined", "Founded Year"}.issubset(df.columns):
        joined_year = pd.to_datetime(df["Date Joined"], errors="coerce").dt.year
        df["Years_to_Unicorn"] = joined_year - df["Founded Year"]

    # Investor count (optional)
    if "Investors" in df.columns:
        df["Investor_Count"] = (
            df["Investors"].fillna("")
            .astype(str)
            .apply(lambda s: len({p.strip() for p in s.split(",") if p.strip()}))
        )

    # If we have an enriched dataset with numeric columns, use industry medians
    # to pre-fill any enriched numeric features the model expects.
    if (
        enriched_df is not None
        and "Industry" in df.columns
        and "Industry" in enriched_df.columns
    ):
        # Compute per-industry medians for numeric columns once
        numeric_cols = enriched_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            industry_medians = enriched_df.groupby("Industry")[numeric_cols].median(
                numeric_only=True
            )
            global_medians = enriched_df[numeric_cols].median(numeric_only=True)

            # For single-row prediction this loop is tiny, so keep it simple
            for idx, row in df.iterrows():
                ind = str(row["Industry"])
                if ind in industry_medians.index:
                    med_row = industry_medians.loc[ind]
                else:
                    med_row = global_medians

                for col in numeric_cols:
                    if col in feature_names and col not in df.columns:
                        df.loc[idx, col] = med_row[col]

    # Drop identifiers
    id_cols = ["Company", "Date Joined", "City", "Investors", "Select Inverstors"]
    existing = [c for c in id_cols if c in df.columns]
    if existing:
        df = df.drop(columns=existing)

    # One-hot encode Industry and Country if present
    cat_cols = [c for c in ["Industry", "Country"] if c in df.columns]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    X = df.select_dtypes(include=[np.number])

    if X.isna().any().any():
        X = X.fillna(X.median(numeric_only=True))

    # Align to training features
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0.0
    X = X[feature_names]

    return X


@st.cache_resource
def load_artifact() -> Dict[str, Any]:
    """Load the XGBoost model from JSON plus its metadata.

    Returns an empty dict if either JSON or metadata is missing.
    """
    if not (BEST_MODEL_JSON.exists() and METADATA_PATH.exists()):
        return {}

    booster = Booster()
    booster.load_model(str(BEST_MODEL_JSON))

    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    artifact: Dict[str, Any] = {
        "booster": booster,
        "feature_names": metadata.get("feature_names", []),
        "metrics": metadata.get("epoch_history", {}),
        "best_r2": metadata.get("best_r2"),
        "_path": str(BEST_MODEL_JSON),
    }
    return artifact


@st.cache_data
def load_enriched_data() -> pd.DataFrame | None:
    if not ENRICHED_PATH.exists():
        return None
    try:
        df = pd.read_csv(ENRICHED_PATH)
        return df
    except Exception:
        return None


def main() -> None:
    st.set_page_config(page_title="Unicorn Valuation Predictor v2", layout="centered")
    st.title("🦄 Unicorn Valuation Predictor")
    st.write("Estimate unicorn company valuations in billions using an XGBoost model.")

    artifact = load_artifact()
    if not artifact:
        st.error("Model not found! Please run train_1.py first.")
        return

    booster: Booster | None = artifact.get("booster")
    feature_names = artifact.get("feature_names") or []

    if booster is None or not feature_names:
        st.error("Model artifact is incomplete. Please rerun train_1.py.")
        return

    # Load category mappings for dropdowns, if available
    industries: List[str] = []
    countries: List[str] = []
    if CATEGORY_MAPPING_PATH.exists():
        try:
            with CATEGORY_MAPPING_PATH.open("r", encoding="utf-8") as f:
                mappings = json.load(f)
            industries = mappings.get("industries", [])
            countries = mappings.get("countries", [])
        except Exception:
            industries, countries = [], []

    enriched_df = load_enriched_data()

    with st.sidebar:
        st.header("Company Details")
        company = st.text_input("Company Name", "ExampleCo")

        if industries:
            industry = st.selectbox("Industry", options=industries, index=0)
        else:
            industry = st.text_input("Industry", "Fintech")

        if countries:
            country = st.selectbox("Country", options=countries, index=0)
        else:
            country = st.text_input("Country", "United States")

        total_raised = st.number_input(
            "Total Raised ($B)", min_value=0.0, value=0.3, step=0.1
        )
        years_to_unicorn = st.number_input(
            "Years to Unicorn", min_value=0, max_value=50, value=5, step=1
        )

        debug_mode = st.checkbox("Debug mode (show feature vector)")
        predict_btn = st.button("Predict Valuation")

    st.subheader("Valuation Estimate")

    if predict_btn:
        # Ensure numeric types
        total_raised_val = float(total_raised)
        years_to_unicorn_val = float(years_to_unicorn)

        record = {
            "Company": company,
            "Industry": industry,
            "Country": country,
            "Total Raised": total_raised_val,
            "Years_to_Unicorn": years_to_unicorn_val,
        }

        try:
            # Build aligned feature frame, pre-filled with industry medians
            X_df = build_feature_frame([record], feature_names, enriched_df=enriched_df)
            if debug_mode:
                st.write("Feature columns:", list(X_df.columns))
                st.write("Feature row:", X_df.iloc[0].to_dict())

            # Cast to float64 numpy array and wrap in DMatrix
            try:
                X_np = X_df.to_numpy(dtype=np.float64, copy=True)
            except Exception as exc_cast:
                st.error(f"Failed to cast features to float64: {exc_cast}")
                return

            dmatrix = DMatrix(X_np, feature_names=feature_names)
            preds = booster.predict(dmatrix)
            pred_val = float(preds[0])

            st.balloons()

            col_metric, col_plot = st.columns([1, 2])
            with col_metric:
                st.success("Prediction Success")
                st.metric("Estimated Valuation", f"${pred_val:,.2f} Billion")

            # Plot position vs peers in same industry, if enriched data is available
            with col_plot:
                if enriched_df is not None and "Industry" in enriched_df.columns:
                    df_plot = enriched_df.copy()
                    if "Valuation ($B)" in df_plot.columns:
                        df_plot["ValuationFloat"] = df_plot["Valuation ($B)"].apply(
                            _parse_currency_to_float
                        )
                        df_plot = df_plot[df_plot["Industry"] == industry]
                        df_plot = df_plot.dropna(subset=["ValuationFloat"])

                        if not df_plot.empty:
                            fig = px.histogram(
                                df_plot,
                                x="ValuationFloat",
                                nbins=20,
                                title=f"Valuations in {industry}",
                                labels={"ValuationFloat": "Valuation ($B)"},
                            )
                            fig.add_vline(
                                x=pred_val,
                                line_color="red",
                                annotation_text="Prediction",
                                annotation_position="top left",
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info(
                                "Not enough valuation data for this industry to plot comparison."
                            )
                else:
                    st.info("Enriched industry data not available for comparison plot.")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
