import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from pathlib import Path
from typing import Any, Dict

from app import build_feature_frame


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "valuation_model.pkl"
BEST_MODEL_PATH = BASE_DIR / "best_valuation_model.pt"
ENRICHED_PATH = BASE_DIR / "Enriched_Unicorns.csv"


@st.cache_resource
def load_artifacts() -> Dict[str, Any]:
    main_artifact = joblib.load(str(MODEL_PATH))
    try:
        best_artifact = joblib.load(str(BEST_MODEL_PATH))
    except Exception:
        best_artifact = None
    return {"main": main_artifact, "best": best_artifact}


@st.cache_data
def load_enriched_data(path: Path | None = None) -> pd.DataFrame:
    csv_path = path or ENRICHED_PATH
    return pd.read_csv(csv_path)


def main() -> None:
    st.set_page_config(page_title="Unicorn Valuation Dashboard", layout="wide")
    st.title("🦄 Unicorn Valuation Dashboard")

    artifacts = load_artifacts()
    main_artifact = artifacts["main"]
    best_artifact = artifacts["best"]

    model = (best_artifact or main_artifact)["model"]
    feature_names = (best_artifact or main_artifact).get("feature_names") or []
    metrics = main_artifact.get("metrics", {})

    if not feature_names:
        st.error("Model artifact missing feature_names. Please retrain the model.")
        return

    # Layout: sidebar + tabs
    with st.sidebar:
        st.header("Input Features")
        company = st.text_input("Company Name", "ExampleCo")
        industry = st.text_input("Industry", "Fintech")
        total_raised_input = st.text_input("Total Raised (e.g., $300M)", "300M")
        years_to_unicorn = st.number_input("Years to Unicorn", min_value=0, max_value=50, value=5)

        predict_btn = st.button("Predict Valuation")

    tab_overview, tab_insights = st.tabs(["Data & Prediction", "Model Insights"])

    # Data & Prediction tab
    with tab_overview:
        try:
            df_enriched = load_enriched_data()
        except Exception as e:
            st.warning(f"Could not load Enriched_Unicorns.csv: {e}")
            df_enriched = None

        if df_enriched is not None:
            st.subheader("Valuation vs Total Raised")
            if "Valuation ($B)" in df_enriched.columns and "Total Raised" in df_enriched.columns:
                fig = px.scatter(
                    df_enriched,
                    x="Total Raised",
                    y="Valuation ($B)",
                    color="Industry" if "Industry" in df_enriched.columns else None,
                    hover_data=["Company"] if "Company" in df_enriched.columns else None,
                    title="Valuation vs Total Raised",
                )
                st.plotly_chart(fig, use_container_width=True)

            if "Industry" in df_enriched.columns:
                st.subheader("Sector Distribution (Count by Industry)")
                sector_counts = df_enriched["Industry"].value_counts().reset_index()
                sector_counts.columns = ["Industry", "Count"]
                fig_sectors = px.bar(sector_counts, x="Industry", y="Count", title="Company Count by Industry")
                st.plotly_chart(fig_sectors, use_container_width=True)

        st.subheader("Prediction")
        if predict_btn:
            record = {
                "Company": company,
                "Total Raised": total_raised_input,
                "Industry": industry,
                # Approximate Founded Year from Years_to_Unicorn if needed
                # (Date Joined is not mandatory in this simplified UI)
                "Years_to_Unicorn": years_to_unicorn,
            }

            try:
                X = build_feature_frame([record], feature_names)
                preds = model.predict(X)
                pred_val = float(preds[0])
                st.success("Prediction Success")
                st.metric("Estimated Valuation ($B)", f"{pred_val:,.3f}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # Model Insights tab
    with tab_insights:
        st.subheader("10-Epoch Training Summary")
        if isinstance(metrics, dict) and metrics:
            # metrics should be epoch_history: {epoch: {MSE, MAE, R2}}
            hist_df = pd.DataFrame.from_dict(metrics, orient="index").sort_index()
            hist_df.index.name = "Epoch"
            st.dataframe(hist_df.style.format({"MSE": "{:.4f}", "MAE": "{:.4f}", "R2": "{:.4f}"}))

            fig_r2 = px.line(hist_df, y="R2", title="R-squared over Epochs")
            st.plotly_chart(fig_r2, use_container_width=True)

            fig_mse = px.line(hist_df, y="MSE", title="MSE over Epochs")
            st.plotly_chart(fig_mse, use_container_width=True)
        else:
            st.info("No epoch history found in metrics. Ensure train.py has been run with the 10-epoch logic.")


if __name__ == "__main__":
    main()
