# Unicorn Valuation Pipeline

This project builds an end-to-end ML pipeline to estimate unicorn company valuations using enriched financial and sector data, with a Streamlit web UI for interactive predictions.

## 1. Project Overview

The pipeline does three main things:

- **Data discovery & enrichment**
  - Automatically finds your unicorn dataset (CSV or Excel) in the project directory or `Dataset/` subfolder.
  - Enriches it with sector-level financial features from **Alpha Vantage** (e.g., sector market multiples) using `ALPHA_VANTAGE_KEY` from `.env`.
  - Saves an enriched dataset as `Enriched_Unicorns.csv`.

- **Model training**
  - Trains an **XGBoost Regressor** on the enriched data for multiple epochs.
  - Tracks performance (MSE, R²) every 2 epochs and keeps the best-performing model.
  - Saves the model in stable JSON format and writes metadata for feature alignment.

- **Interactive Streamlit app**
  - Loads the JSON model and metadata.
  - Lets you input company details in a sidebar.
  - Produces an estimated valuation in billions.
  - Visualizes how the prediction compares to historical unicorns in the same industry.

Core files:

- `train_1.py` – data discovery, enrichment, training, and model export.
- `main_app_1.py` – Streamlit web app for inference and visualization.
- `requirements.txt` – Python package dependencies.
- `.env` – stores the Alpha Vantage API key.

---

## 2. Setup Instructions

### 2.1. Python environment

1. Open a terminal / PowerShell in the project root:

   ```bash
   cd "D:\project evaluation model"
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   Key libraries:

   - `pandas`, `numpy`, `scikit-learn`
   - `xgboost>=2.0.0`
   - `alpha_vantage`, `python-dotenv`
   - `streamlit`, `plotly`

### 2.2. .env and data files

1. Create a `.env` file in the project root (already present in this project) with:

   ```env
   ALPHA_VANTAGE_KEY=W51LOT3Q7JUXFAF9
   ```

   You can replace this value with your own key.

2. Place your raw unicorn dataset in one of these locations:

   - `D:\project evaluation model\Unicorn_Companies.csv` **or**
   - Any `.csv` / `.xlsx` / `.xls` file in:
     - `D:\project evaluation model\`
     - `D:\project evaluation model\Dataset\`

   The script will:

   - Prefer a file named `Unicorn_Companies.*`.
   - Otherwise use the first dataset file it finds (or any file with `Unicorn` in the name).

---

## 3. Training Pipeline (train_1.py)

Run the training script from the project root:

```bash
python train_1.py
```

### 3.1. What train_1.py does

1. **Smart dataset discovery** (`find_dataset`)  
   - Prints debug info about files it sees.  
   - Searches both `BASE_DIR` and `BASE_DIR / "Dataset"` for `.csv` / `.xlsx` / `.xls`.  
   - Preference order:
     - `Unicorn_Companies.*` if present.
     - Any file whose name contains `Unicorn`.
     - Otherwise, the first dataset file it finds.

2. **Alpha Vantage enrichment** (`enrich_with_alpha`)

   - Loads your dataset into a DataFrame.
   - Uses `ALPHA_VANTAGE_KEY` from `.env` to call the Alpha Vantage **FundamentalData** API.
   - Maps industries to proxy tickers (e.g., Fintech → SQ, E-commerce → AMZN).
   - Pulls company overview data, computes **market multiples** (MarketCap / RevenueTTM).
   - Creates sector-level proxy features such as `Sector_Proxy_Ticker` and `Sector_Market_Multiple`.
   - Uses **sector-average** and **global-average** imputation so that training is robust to API failures and missing values.

3. **Category mappings for UI**  
   Before enrichment, `train_1.py` records unique `Industry` and `Country` categories and saves them to:

   - `category_mappings.json`

   This is used by `main_app_1.py` to build consistent dropdowns.

4. **Feature engineering & preprocessing** (`prepare_data`)

   - Target: `Valuation ($B)`
   - Parses currency-like strings (`$1.2B`, `300M`) into numeric values.
   - Engineers:
     - `Years_to_Unicorn` (Joined Year − Founded Year)
     - `Investor_Count` (count of unique investors separated by commas)
   - Drops identifier columns (e.g., `Company`, `Date Joined`, `Investors`).
   - One-hot encodes `Industry` and `Country`.
   - Keeps only numeric columns and fills missing values using column medians.
   - Prints the final feature list and shape.

5. **Model training** (`train_model`)

   - Splits data into train/test with `train_test_split` (20% test, `random_state=42`).
   - Uses **XGBoost Regressor** (`xgboost.XGBRegressor`) with CPU-friendly settings.
   - Trains for a fixed number of epochs (e.g., 10 or 25 epochs, depending on your configuration).  
     For each epoch:
     - Fits a fresh model with slightly different random seed.
     - Evaluates on the test set, recording **MSE** and **R²**.
   - Every 2 epochs, prints a summary comparing the current epoch vs the previous summary epoch.
   - Tracks the best R² seen so far and, when improved, saves the model as:

     - `best_valuation_model.json` – XGBoost model in JSON format (version-stable).

   - After training, saves metadata to:

     - `model_metadata.json` – includes:
       - `feature_names` (exact training columns)
       - `epoch_history` (MSE/R² per epoch)
       - `best_r2`

6. **Outputs**

After running `train_1.py`, you should have:

- `Enriched_Unicorns.csv` – enriched training data.
- `best_valuation_model.json` – best XGBoost model (JSON format).
- `model_metadata.json` – feature names and training metrics.
- `category_mappings.json` – industries and countries for UI dropdowns.

---

## 4. Streamlit Web App (main_app_1.py)

Start the app from the project root:

```bash
streamlit run main_app_1.py
```

### 4.1. What the app loads

- **Model and metadata** via `load_artifact()`:
  - `best_valuation_model.json` → loaded into an XGBoost `Booster`.
  - `model_metadata.json` → loads `feature_names` and `epoch_history`.
- **Category mappings** from `category_mappings.json` for dropdowns:
  - `industries` list
  - `countries` list
- **Enriched data** from `Enriched_Unicorns.csv` for visual comparisons.

If required files are missing, the app shows a clear error like:

- `Model not found! Please run train_1.py first.`

### 4.2. UI layout and inputs

- **Sidebar (Inputs)**
  - Company Name
  - Industry (dropdown if mappings are available; otherwise, free text)
  - Country (dropdown if mappings available; otherwise, free text)
  - Total Raised ($B) – numeric input
  - Years to Unicorn – integer input
  - "Debug mode" checkbox – shows internal feature vector for inspection.
  - "Predict Valuation" button.

- **Main panel**
  - Displays the estimated valuation in a large `st.metric` widget.
  - Shows a Plotly histogram of valuations for other unicorns in the same industry and highlights your prediction with a vertical line.

### 4.3. Inference and feature alignment

When you click **Predict Valuation**:

1. A record is constructed from your inputs.
2. `build_feature_frame()`:
   - Reapplies currency parsing and feature engineering.
   - Uses **industry-level medians** from `Enriched_Unicorns.csv` to fill in enriched numeric features that the model expects but the user does not directly input.
   - One-hot encodes `Industry` and `Country` in the same way as training.
   - Drops identifiers.
   - Aligns the DataFrame columns exactly to `feature_names` from training, filling any missing columns with zeros.
3. Input matrix is converted to `float64` and wrapped in an XGBoost `DMatrix`:

   ```python
   X_np = X_df.to_numpy(dtype=np.float64, copy=True)
   dmatrix = xgboost.DMatrix(X_np, feature_names=feature_names)
   preds = booster.predict(dmatrix)
   ```

4. The app:
   - Fires `st.balloons()`.
   - Shows `"Prediction Success"` and a metric:
     - `Estimated Valuation: $X.XX Billion`.
   - Plots a histogram showing where the prediction sits relative to peers in the same industry.

If anything goes wrong during casting or prediction, the app shows a clear `st.error` message with the underlying exception.

---

## 5. Libraries and Algorithms Used

- **Core libraries**
  - `pandas`, `numpy` – data manipulation & numerics.
  - `scikit-learn` – train/test split and metrics (`mean_squared_error`, `r2_score`).
  - `xgboost>=2.0.0` – gradient boosted trees for regression.
  - `alpha_vantage` – financial data API client.
  - `python-dotenv` – load API keys from `.env`.
  - `streamlit` – web UI.
  - `plotly` – interactive charts in the UI.

- **ML algorithm**
  - **XGBoost Regressor** for predicting unicorn valuation in billions.
  - Trained over multiple epochs with evaluation on a hold-out test set.
  - Best model checkpoint selected by highest R².

---

## 6. Typical Workflow

1. **Prepare environment and data**
   - Ensure Python dependencies are installed.
   - Place your dataset in the project root or `Dataset/`.
   - Configure `.env` with your Alpha Vantage key.

2. **Train the model**

   ```bash
   python train_1.py
   ```

   - Wait for enrichment + training to finish.
   - Confirm `best_valuation_model.json` and `model_metadata.json` are created.

3. **Launch the web app**

   ```bash
   streamlit run main_app_1.py
   ```

   - Use the sidebar to input company details.
   - View predicted valuation and industry comparison chart.

4. **Iterate**
   - Adjust training parameters (epochs, learning rate, etc.) in `train_1.py`.
   - Retrain and refresh the Streamlit app as needed.

---

## 7. Troubleshooting

- **Model not found**:  
  Run `python train_1.py` again to regenerate `best_valuation_model.json` and `model_metadata.json`.

- **Data not found**:  
  Check that a dataset file with extension `.csv` / `.xlsx` / `.xls` exists in the project root or `Dataset/`.

- **XGBoost warnings about versions**:  
  JSON model format and `xgboost>=2.0.0` in `requirements.txt` are intended to minimize these. If you upgrade xgboost later, retrain with `train_1.py`.
