# Unicorn Valuation Project – Technical Report

## 1. Objective

The goal of this project is to build a robust, end-to-end ML system that estimates startup/unicorn valuations using historical unicorn data enriched with public-market financial information. The system should:

- Automatically discover and load the dataset from the project directory.
- Enrich the dataset with sector-level financial features via Alpha Vantage.
- Train an XGBoost regression model with a clear multi-epoch training loop and model selection logic.
- Expose predictions through a modern Streamlit interface with visual insights.
- Handle Windows pathing issues, version mismatches, and feature alignment robustly.

---

## 2. Data Sources and Discovery Logic

### 2.1. Raw data

Raw unicorn-related datasets (e.g., `Unicorn_Companies.xlsx`, `ai_startup_funding`, `global_startup_success_dataset`) are stored under:

- `D:\project evaluation model\Dataset\`

The training script `train_1.py` is responsible for locating these files using a flexible discovery strategy.

### 2.2. Dataset discovery in train_1.py

Function: `find_dataset()`

- Uses `BASE_DIR = Path(__file__).resolve().parent` for robust absolute paths.
- Searches both:
  - `BASE_DIR` (`D:\project evaluation model`)
  - `BASE_DIR / "Dataset"` (`D:\project evaluation model\Dataset`)
- Accepts file extensions: `.csv`, `.xlsx`, `.xls`.
- Preference order:
  1. Any file named `Unicorn_Companies.*`.
  2. Any file whose name contains `"unicorn"` (case-insensitive).
  3. If neither exists, the first dataset file found (sorted by name).

The function prints debug information containing:

- Current working directory.
- Files seen in `BASE_DIR` and `Dataset/`.
- The chosen dataset path.

This logic resolves earlier FileNotFoundError issues and avoids brittle hardcoding of a single filename.

---

## 3. Data Enrichment via Alpha Vantage

### 3.1. API configuration

- `.env` file in the project root contains:

  ```env
  ALPHA_VANTAGE_KEY=W51LOT3Q7JUXFAF9
  ```

- `train_1.py` uses `python-dotenv` to load this key and constructs a client:

  ```python
  from alpha_vantage.fundamentaldata import FundamentalData
  fd = FundamentalData(key=ALPHA_VANTAGE_KEY, output_format="pandas")
  ```

### 3.2. Industry-to-ticker mapping

To approximate private-sector unicorn sectors via public proxies, a mapping is defined, for example:

- `Fintech` → `SQ`
- `E-commerce` / `Retail` → `AMZN`
- `Artificial Intelligence` / `Data` → `GOOGL`, `SNOW`
- `Logistics` / `Transportation` → `FDX`, `UBER`
- `Health` / `Healthcare` → `UNH`

For each unicorn row, a proxy ticker is chosen based on its `Industry`.

### 3.3. Overview retrieval & market multiple calculation

Function: `get_overview_for_ticker`:

- Uses the Alpha Vantage `OVERVIEW` endpoint via `fd.get_company_overview(symbol=ticker)`.
- Caches responses in-memory to avoid repeated calls for the same ticker.
- Includes conservative `time.sleep` delays to respect free tier rate limits.

Function: `compute_market_multiple`:

- Extracts `MarketCapitalization` and `RevenueTTM` from the overview.
- Computes `Sector_Market_Multiple = MarketCap / RevenueTTM`.

### 3.4. Robust imputation strategy

Since API responses can be incomplete or rate-limited:

- For each unicorn row:
  - If the overview or its numeric fields are missing, initial `Sector_Market_Multiple` is `NaN`.
- After iterating through all rows:
  - **Sector-level imputation**: group by `Industry` and fill NaNs using per-industry means.
  - **Global fallback**: if NaNs remain, fill them with the overall mean of `Sector_Market_Multiple`.

This design guarantees that the enriched feature exists and is numeric for all rows, even under partial API failures.

### 3.5. Enriched dataset

After enrichment and feature engineering, the dataset is saved as:

- `Enriched_Unicorns.csv` in the project root.

This file is used by the training script and also later by the Streamlit app for visual comparisons.

---

## 4. Feature Engineering and Preprocessing

### 4.1. Target and currency parsing

- Target column: `Valuation ($B)`.
- Utility function `_parse_currency_to_float` handles strings like:
  - `$1.5B` → `1.5`
  - `$300M` → `0.3`

This logic is applied to:

- `Valuation ($B)` – converted to numeric target `y`.
- `Total Raised` – converted to numeric feature (in billions).

### 4.2. Derived features

- `Years_to_Unicorn` – if `Date Joined` (the date when the company became a unicorn) and `Founded Year` exist:

  ```python
  Years_to_Unicorn = year(Date Joined) - Founded Year
  ```

- `Investor_Count` – computed from the investors string:

  - Split on commas.
  - Strip whitespace and count unique investor names.

These features capture growth speed and investor breadth, both relevant for valuation.

### 4.3. Categorical encoding and identifier removal

- Identifier and textual columns such as `Company`, `Date Joined`, `City`, `Investors`, `Select Inverstors` are dropped from the feature set.
- Categorical columns `Industry` and `Country` are converted via one-hot encoding using `pandas.get_dummies` with `drop_first=True` to avoid collinearity.

### 4.4. Numeric-only feature matrix

- The feature matrix `X` is restricted to numeric types.
- Remaining missing values in `X` are filled with column-wise medians.
- Final feature names and shape (e.g., `(1037, 8)`) are printed for transparency.

This same logic is mirrored in the Streamlit app’s `build_feature_frame` to ensure consistent preprocessing at inference time.

---

## 5. Model Training: XGBoost Regressor

### 5.1. Model and parameters

The project uses `xgboost.XGBRegressor` with CPU-based parameters compatible with XGBoost 2.x:

- Objective: `reg:squarederror`
- Learning rate (eta): `0.05`
- Max depth: `5`
- Subsample: `0.8`
- Column sample by tree: `0.8`
- Number of trees (`n_estimators`): `200`
- `n_jobs=-1` for parallelism.

Hardware-specific options like `gpu_id` or old `tree_method` values are not used to avoid version-specific AttributeErrors (e.g., `'XGBModel' object has no attribute 'gpu_id'`).

### 5.2. Training loop and evaluation

- Data is split via `train_test_split(X, y, test_size=0.2, random_state=42)`.
- Training runs for a fixed number of epochs (e.g., 10 or 25):

  ```python
  for epoch in range(1, num_epochs + 1):
      model = XGBRegressor(random_state=42 + epoch, **base_params)
      model.fit(X_train, y_train)
      y_pred = model.predict(X_test)
      mse = mean_squared_error(y_test, y_pred)
      r2 = r2_score(y_test, y_pred)
      epoch_history[epoch] = {"MSE": mse, "R2": r2}
  ```

- Every 2 epochs, a summary is printed comparing the current epoch to the previous summary epoch:

  - MSE and R² for both epochs.
  - Percentage improvement in R².

### 5.3. Best model selection & export format

- The highest R² across epochs is tracked; whenever it improves, the corresponding model is saved as:

  - `best_valuation_model.json` via `model.save_model(...)`.

- This JSON format is robust across xgboost versions and avoids pickling Python objects that may change internal attributes.
- Additional metadata is written to `model_metadata.json`, including:

  - `feature_names`
  - `epoch_history`
  - `best_r2`

This design directly addresses the original `gpu_id` AttributeError problem caused by loading old pickled `XGBModel` objects in a newer environment.

---

## 6. Inference and Streamlit Application

### 6.1. Model loading in main_app_1.py

- Uses `Path(__file__).resolve().parent` for robust absolute paths.
- Loads:

  - `best_valuation_model.json` into an `xgboost.Booster`.
  - `model_metadata.json` to reconstruct the `feature_names` and metrics.

- The app fails gracefully if these files are missing, instructing the user to run `train_1.py` first.

### 6.2. Category mappings and user input

- `category_mappings.json` provides curated lists of:
  - `industries`
  - `countries`

These are used to populate dropdowns in the sidebar. This ensures that the chosen categories align with those seen during training and reduces the risk of unseen-category issues.

### 6.3. Feature alignment and enriched defaults

At prediction time:

1. A single-row DataFrame is built from sidebar inputs: company, industry, country, total raised, years to unicorn.
2. If `Enriched_Unicorns.csv` is available, per-industry median values for numeric columns (e.g., `Sector_Market_Multiple`) are computed and used to fill features the user does not directly enter but which the model expects.
3. The app re-applies one-hot encoding and alignment to `feature_names`, adding missing columns as zeros.
4. Features are cast to `float64` and fed into an `xgboost.DMatrix` with the appropriate feature names.
5. The `Booster.predict` method outputs a valuation prediction, which is rendered as `Estimated Valuation: $X.XX Billion` with visual flourishes (balloons, metrics, and histograms).

### 6.4. Visual analytics

The app uses `plotly.express` to show where the predicted company sits relative to other unicorns in the same industry:

- Loads `Enriched_Unicorns.csv`.
- Filters rows by selected industry.
- Converts `Valuation ($B)` to numeric.
- Draws a histogram of historical valuations with a vertical line at the predicted value.

This gives the user immediate context for the prediction.

---

## 7. Versioning and Compatibility

To keep the project stable across environments:

- `requirements.txt` explicitly sets:

  ```text
  xgboost>=2.0.0
  ```

- The model format is JSON (`save_model` / `load_model`), which is the recommended interchange format for XGBoost >= 2.0.
- Python code uses `pathlib.Path` for all filesystem paths to avoid Windows-specific quoting problems (e.g., spaces in directory names).

---

## 8. Project Evolution and Cleanup

During development, several legacy scripts were refactored or removed:

- Old training (`train.py`), preprocessing (`data_processor.py`), and Flask/early-Streamlit apps (`app.py`, `streamlit_app.py`) were superseded by:
  - `train_1.py` – unified, more robust pipeline.
  - `main_app_1.py` – final Streamlit dashboard aligned with the latest model.

The project now centers around a clear, minimal set of files:

- `train_1.py`, `main_app_1.py`, `.env`, `requirements.txt`.
- Data: `Dataset/`, `Enriched_Unicorns.csv`.
- Artifacts: `best_valuation_model.json`, `model_metadata.json`, `category_mappings.json`.

---

## 9. Summary

This project implements a full ML workflow for unicorn valuation prediction, from data discovery through enrichment, model training, and interactive inference. Key design decisions include:

- **Resilient data loading** and folder scanning instead of brittle fixed filenames.
- **API-based enrichment** with sector proxies and robust imputation to guard against missing data.
- **Transparent XGBoost training** with multi-epoch summaries and best-model checkpointing.
- **Version-stable model serialization** using JSON instead of Python pickles.
- **Strict feature alignment** between training and inference, enabled by metadata and shared preprocessing logic.
- **User-friendly UI** built with Streamlit and Plotly to make model outputs interpretable.

The result is a modern, maintainable valuation pipeline suitable as a starting point for deeper experimentation, productionization, or integration with other systems.
