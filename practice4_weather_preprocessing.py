"""
Practice No.: 4
Title: Apply Preprocessing for training dataset related to Weather data
Subject: Data Mining (241AI003)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# GENERATE SAMPLE WEATHER DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
n = 100

data = {
    'Pressure'         : np.random.uniform(0.01, 0.99, n),
    'global_radiation' : np.random.uniform(0.0, 1.0, n),
    'temp_mean_c'      : np.random.uniform(0.1, 0.9, n),
    'temp_min_c'       : np.random.uniform(0.05, 0.8, n),
    'temp_max_c'       : np.random.uniform(0.2, 1.0, n),
    'Wind_Speed'       : np.random.choice([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], n),
    'Wind_Bearing'     : np.random.choice([0.0, 0.1, 0.2, 0.3], n),
    'normalized_label' : np.random.choice([0.0, 0.33, 0.67, 1.0], n),
}

df = pd.DataFrame(data)

# Inject missing values
for col in ['Pressure', 'temp_mean_c', 'Wind_Speed']:
    idx = np.random.choice(n, 5, replace=False)
    df.loc[idx, col] = np.nan

# Inject duplicates
df = pd.concat([df, df.iloc[:5]], ignore_index=True)

print("=" * 60)
print("STEP 1: ORIGINAL WEATHER DATASET")
print("=" * 60)
print(f"Shape     : {df.shape}")
print(f"Attributes: {list(df.columns)}")
print(df.head(5).to_string())
print(f"\nMissing values:\n{df.isnull().sum().to_string()}")

# ─────────────────────────────────────────────
# STEP 2: REMOVE UNNECESSARY ATTRIBUTES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: REMOVE FILTER (Unnecessary Attributes)")
print("=" * 60)

drop_cols = ['Wind_Bearing']  # example: remove Wind_Bearing
df = df.drop(columns=drop_cols)
print(f"Dropped columns : {drop_cols}")
print(f"Remaining columns: {list(df.columns)}")

# ─────────────────────────────────────────────
# STEP 3: REPLACE MISSING VALUES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: REPLACE MISSING VALUES")
print("=" * 60)

before_missing = df.isnull().sum().sum()
for col in df.columns:
    if df[col].isnull().any():
        fill_val = df[col].mean()
        df[col] = df[col].fillna(fill_val)
        print(f"  '{col}' – filled with mean: {fill_val:.4f}")
print(f"Total missing values fixed: {before_missing}")

# ─────────────────────────────────────────────
# STEP 4: REMOVE DUPLICATES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: REMOVE DUPLICATES")
print("=" * 60)

before = len(df)
df = df.drop_duplicates()
print(f"Duplicates removed: {before - len(df)}")
print(f"Dataset size after: {df.shape}")

# ─────────────────────────────────────────────
# STEP 5: NORMALIZE DATA (Min-Max)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: NORMALIZE (Min-Max Scaler)")
print("=" * 60)

feature_cols = [c for c in df.columns if c != 'normalized_label']
scaler_mm = MinMaxScaler()
df_normalized = df.copy()
df_normalized[feature_cols] = scaler_mm.fit_transform(df[feature_cols])
print("Min-Max Normalization applied (range [0,1]).")
print(df_normalized[feature_cols].describe().round(4).to_string())

# ─────────────────────────────────────────────
# STEP 6: STANDARDIZE DATA
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: STANDARDIZE (Standard Scaler)")
print("=" * 60)

scaler_std = StandardScaler()
df_standardized = df.copy()
df_standardized[feature_cols] = scaler_std.fit_transform(df[feature_cols])
print("StandardScaler applied (mean=0, std=1).")
print(df_standardized[feature_cols].describe().round(4).to_string())

# ─────────────────────────────────────────────
# STEP 7: SAVE PREPROCESSED DATASET
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: SAVE PREPROCESSED DATASET")
print("=" * 60)

df_normalized.to_csv("weather_preprocessed.csv", index=False)
print("Saved: 'weather_preprocessed.csv'")

print("\nConclusion:")
print("Weather dataset preprocessed successfully:")
print("  - Unnecessary attribute removed")
print("  - Missing values replaced with column mean")
print("  - Duplicate records removed")
print("  - Data normalized and standardized")
print("  - Dataset ready for classification/clustering tasks")
