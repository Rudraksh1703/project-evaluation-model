import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import Booster, DMatrix

BASE_DIR = Path(__file__).resolve().parent
ENRICHED_PATH = BASE_DIR / 'Enriched_Unicorns.csv'
MODEL_JSON = BASE_DIR / 'best_valuation_model.json'
METADATA_PATH = BASE_DIR / 'model_metadata.json'

print('BASE_DIR:', BASE_DIR)
print('Enriched data exists:', ENRICHED_PATH.exists())
print('Model JSON exists:', MODEL_JSON.exists())
print('Metadata exists:', METADATA_PATH.exists())

# Load enriched data
if not ENRICHED_PATH.exists():
    raise FileNotFoundError(f'Enriched_Unicorns.csv not found at {ENRICHED_PATH}. Run train_1.py first.')

df = pd.read_csv(ENRICHED_PATH)
print(df.shape)
df.head()

# Basic numeric correlation heatmap (including target if present)
numeric_df = df.select_dtypes(include=[np.number]).copy()
print('Numeric columns:', numeric_df.columns.tolist())
plt.figure(figsize=(10, 8))
corr = numeric_df.corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', linewidths=0.2)
plt.title('Correlation Heatmap (Numeric Features)')
plt.tight_layout()
plt.show()

# Scatter plots: Valuation vs Total Raised, colored by Industry if available
target_col = 'Valuation ($B)'
if target_col in df.columns:
    plt.figure(figsize=(8, 6))
    if 'Total Raised' in df.columns:
        # Try to parse Total Raised into numeric if needed
        def _parse_currency_to_float(value):
            if pd.isna(value):
                return np.nan
            if isinstance(value, (int, float)):
                return float(value)
            s = str(value).strip().replace(',', '')
            if s.startswith('$'):
                s = s[1:]
            mult = 1.0
            if s.endswith('B'):
                mult = 1.0
                s = s[:-1]
            elif s.endswith('M'):
                mult = 1e-3
                s = s[:-1]
            try:
                return float(s) * mult
            except ValueError:
                return np.nan

        x_series = df['Total Raised'].apply(_parse_currency_to_float)
        y_series = df[target_col].apply(_parse_currency_to_float)
        if 'Industry' in df.columns:
            sns.scatterplot(x=x_series, y=y_series, hue=df['Industry'], alpha=0.7)
        else:
            plt.scatter(x_series, y_series, alpha=0.7)
        plt.xlabel('Total Raised ($B, parsed)')
        plt.ylabel('Valuation ($B, parsed)')
        plt.title('Valuation vs Total Raised')
        plt.tight_layout()
        plt.show()
else:
    print(f'Target column {target_col!r} not found in dataframe.')

# Histogram of valuations (parsed to numeric)
if 'Valuation ($B)' in df.columns:
    def _parse_currency_to_float(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float)):
            return float(value)
        s = str(value).strip().replace(',', '')
        if s.startswith('$'):
            s = s[1:]
        mult = 1.0
        if s.endswith('B'):
            mult = 1.0
            s = s[:-1]
        elif s.endswith('M'):
            mult = 1e-3
            s = s[:-1]
        try:
            return float(s) * mult
        except ValueError:
            return np.nan

    val_series = df['Valuation ($B)'].apply(_parse_currency_to_float).dropna()
    plt.figure(figsize=(8, 5))
    plt.hist(val_series, bins=30, color='steelblue', edgecolor='black', alpha=0.8)
    plt.xlabel('Valuation ($B)')
    plt.ylabel('Count')
    plt.title('Distribution of Unicorn Valuations')
    plt.tight_layout()
    plt.show()

# Feature importance using the trained XGBoost model (if available)
if MODEL_JSON.exists() and METADATA_PATH.exists():
    booster = Booster()
    booster.load_model(str(MODEL_JSON))
    with METADATA_PATH.open('r', encoding='utf-8') as f:
        meta = json.load(f)
    feature_names = meta.get('feature_names', [])
    print('Loaded feature_names (len=%d)' % len(feature_names))

    # get_score returns a dict {feature_name: importance}
    score = booster.get_score(importance_type='weight')
    if score:
        # If model used auto-generated feature names, map indices if possible
        imp_df = pd.DataFrame(
            sorted(score.items(), key=lambda x: x[1], reverse=True),
            columns=['Feature', 'Importance']
        )
        plt.figure(figsize=(8, max(4, 0.3 * len(imp_df))))
        sns.barplot(data=imp_df, x='Importance', y='Feature', orient='h')
        plt.title('XGBoost Feature Importance (by weight)')
        plt.tight_layout()
        plt.show()
    else:
        print('No feature importance found in Booster (score dict empty).')
else:
    print('Model JSON or metadata not found. Run train_1.py first.')

