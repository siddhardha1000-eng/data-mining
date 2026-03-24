"""
Practice No.: 2
Title: Explain ETL Process important for moving data in the Data Warehouse
Subject: Data Mining (241AI003)
"""

import pandas as pd
import numpy as np
from io import StringIO
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STAGE 1: EXTRACT
# ─────────────────────────────────────────────
print("=" * 60)
print("ETL STAGE 1: EXTRACT")
print("=" * 60)

# Simulated Source 1 – CSV data (Sales)
csv_data = """TransactionID,CustomerName,Amount,Date,Status
1,Alice,500.00,2024-01-10,Completed
2,Bob,300.50,2024-01-11,Pending
3,Alice,500.00,2024-01-10,Completed
4,Charlie,,2024-01-12,Completed
5,Dave,700.00,2024-01-13,Cancelled
6,Eve,450.75,2024-01-14,Completed
7,Frank,620.00,,Completed
8,Grace,310.00,2024-01-15,Completed
"""

# Simulated Source 2 – Additional records
incremental_data = """TransactionID,CustomerName,Amount,Date,Status
9,Heidi,800.00,2024-01-16,Completed
10,Ivan,150.25,2024-01-17,Completed
"""

df_full = pd.read_csv(StringIO(csv_data))
df_incremental = pd.read_csv(StringIO(incremental_data))

print("Full Extraction (Source 1):")
print(df_full.to_string(index=False))

print("\nIncremental Extraction (New records only):")
print(df_incremental.to_string(index=False))

# Combine into staging area
df_staged = pd.concat([df_full, df_incremental], ignore_index=True)
print(f"\nStaging area size: {len(df_staged)} records")

# ─────────────────────────────────────────────
# STAGE 2: TRANSFORM
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETL STAGE 2: TRANSFORM")
print("=" * 60)

# 2a. Remove duplicates
before = len(df_staged)
df_staged = df_staged.drop_duplicates()
print(f"[2a] Duplicates removed : {before - len(df_staged)}")

# 2b. Handle missing values
print(f"[2b] Missing values before:\n{df_staged.isnull().sum().to_string()}")
df_staged['Amount'] = df_staged['Amount'].fillna(df_staged['Amount'].mean())
df_staged['Date'] = df_staged['Date'].fillna('Unknown')
print(f"     Missing values after :\n{df_staged.isnull().sum().to_string()}")

# 2c. Data type conversion
df_staged['Date'] = pd.to_datetime(df_staged['Date'], errors='coerce')
df_staged['Amount'] = df_staged['Amount'].astype(float).round(2)
print("\n[2c] Data types after conversion:")
print(df_staged.dtypes.to_string())

# 2d. Standardize text
df_staged['CustomerName'] = df_staged['CustomerName'].str.strip().str.title()
df_staged['Status'] = df_staged['Status'].str.strip().str.capitalize()

# 2e. Apply business rule – keep only Completed transactions
df_transformed = df_staged[df_staged['Status'] == 'Completed'].copy()
print(f"\n[2e] After business rule (Completed only): {len(df_transformed)} records")

# 2f. Aggregation
agg = df_transformed.groupby('CustomerName').agg(
    Total_Amount=('Amount', 'sum'),
    Transaction_Count=('TransactionID', 'count')
).reset_index()
print("\n[2f] Aggregated Summary:")
print(agg.to_string(index=False))

# ─────────────────────────────────────────────
# STAGE 3: LOAD
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETL STAGE 3: LOAD")
print("=" * 60)

# Full Load – save all transformed records
df_transformed.to_csv("transformed_transactions.csv", index=False)
print("[3a] Full Load  : 'transformed_transactions.csv' saved.")

# Incremental Load – save only new records
df_incremental_clean = df_incremental.copy()
df_incremental_clean['Amount'] = df_incremental_clean['Amount'].fillna(0)
df_incremental_clean.to_csv("incremental_load.csv", index=False)
print("[3b] Incremental Load: 'incremental_load.csv' saved.")

# Fact table (transactions)
fact_table = df_transformed[['TransactionID', 'CustomerName', 'Amount', 'Date']].copy()
fact_table.to_csv("fact_transactions.csv", index=False)

# Dimension table (customers)
dim_customer = df_transformed[['CustomerName']].drop_duplicates().reset_index(drop=True)
dim_customer['CustomerID'] = dim_customer.index + 1
dim_customer.to_csv("dim_customers.csv", index=False)

print("[3c] Fact Table   : 'fact_transactions.csv' saved.")
print("[3d] Dim Table    : 'dim_customers.csv' saved.")

print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
print("ETL process completed successfully.")
print(f"  Extracted : {len(df_staged)} records")
print(f"  Transformed: {len(df_transformed)} records (Completed transactions)")
print(f"  Loaded     : Fact + Dimension tables ready for analysis.")
