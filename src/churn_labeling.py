
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "valid_customer_transactions.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD TRANSACTION DATA
# --------------------------------------------------

print("\nLoading transaction data...")

df = pd.read_csv(INPUT_FILE)

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"], errors="coerce"
)

df["Customer ID"] = pd.to_numeric(
    df["Customer ID"], errors="coerce"
)

df["Revenue"] = pd.to_numeric(
    df["Revenue"], errors="coerce"
)

df["Quantity"] = pd.to_numeric(
    df["Quantity"], errors="coerce"
)

df = df.dropna(
    subset=[
        "Customer ID",
        "InvoiceDate",
        "Invoice",
        "Revenue",
        "Quantity"
    ]
).copy()

df = df[
    (df["Revenue"] > 0) &
    (df["Quantity"] > 0)
].copy()

df["Customer ID"] = df["Customer ID"].astype("int64")

print("Transactions loaded:", len(df))
print("Unique customers:", df["Customer ID"].nunique())

# --------------------------------------------------
# 3. DEFINE OBSERVATION AND PREDICTION WINDOWS
# --------------------------------------------------

max_date = df["InvoiceDate"].max()

# Reserve the last 90 days for future churn labelling.
prediction_end = max_date
prediction_start = max_date.normalize() - pd.Timedelta(days=90)

# Use the 365 days before the prediction period
# to calculate customer features.
observation_start = prediction_start - pd.Timedelta(days=365)

print("\nDATE WINDOWS")
print("Observation start:", observation_start)
print("Observation end:", prediction_start)
print("Prediction start:", prediction_start)
print("Prediction end:", prediction_end)

# --------------------------------------------------
# 4. SPLIT HISTORICAL AND FUTURE TRANSACTIONS
# --------------------------------------------------

observation_data = df[
    (df["InvoiceDate"] >= observation_start) &
    (df["InvoiceDate"] < prediction_start)
].copy()

future_data = df[
    (df["InvoiceDate"] >= prediction_start) &
    (df["InvoiceDate"] <= prediction_end)
].copy()

print("\nOBSERVATION DATA")
print("Transactions:", len(observation_data))
print(
    "Unique customers:",
    observation_data["Customer ID"].nunique()
)

print("\nFUTURE DATA")
print("Transactions:", len(future_data))
print(
    "Unique customers:",
    future_data["Customer ID"].nunique()
)

if observation_data.empty:
    raise ValueError("Observation period contains no transactions.")

if future_data.empty:
    raise ValueError("Prediction period contains no transactions.")

# --------------------------------------------------
# 5. CREATE CUSTOMER FEATURES
# --------------------------------------------------

print("\nCreating customer features...")

customer_features = observation_data.groupby(
    "Customer ID"
).agg(
    LastPurchaseDate=("InvoiceDate", "max"),
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum"),
    Total_Quantity=("Quantity", "sum"),
    Unique_Products=("StockCode", "nunique")
).reset_index()

# Recency is calculated at the end of the observation period.
customer_features["Recency_Days"] = (
    prediction_start - customer_features["LastPurchaseDate"]
).dt.days

# Average spending per invoice.
customer_features["Average_Order_Value"] = (
    customer_features["Monetary"] /
    customer_features["Frequency"]
)

# --------------------------------------------------
# 6. CREATE FUTURE PURCHASE INDICATORS
# --------------------------------------------------

print("\nChecking future customer purchases...")

future_activity = future_data.groupby(
    "Customer ID"
).agg(
    Future_Purchase_Count=("Invoice", "nunique")
).reset_index()

# --------------------------------------------------
# 7. CREATE CHURN LABELS
# --------------------------------------------------

customer_features = customer_features.merge(
    future_activity,
    on="Customer ID",
    how="left"
)

customer_features["Future_Purchase_Count"] = (
    customer_features["Future_Purchase_Count"]
    .fillna(0)
    .astype(int)
)

# Churn = 1 means no purchase during the next 90 days.
# Churn = 0 means at least one purchase during that period.

customer_features["Churn"] = np.where(
    customer_features["Future_Purchase_Count"] == 0,
    1,
    0
)

# --------------------------------------------------
# 8. FINAL DATASET
# --------------------------------------------------

# Keep CustomerID for identification, but do not use it
# as a predictive feature during model training.

churn_dataset = customer_features[
    [
        "Customer ID",
        "Recency_Days",
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Average_Order_Value",
        "Future_Purchase_Count",
        "Churn"
    ]
].copy()

# --------------------------------------------------
# 9. SAVE DATASET
# --------------------------------------------------

output_file = OUTPUT_DIR / "churn_dataset.csv"

churn_dataset.to_csv(
    output_file,
    index=False
)

print("\nChurn dataset saved:", output_file)

# --------------------------------------------------
# 10. CHURN SUMMARY
# --------------------------------------------------

churn_summary = churn_dataset["Churn"].value_counts().rename(
    index={
        0: "Active",
        1: "Churned"
    }
)

print("\n========== CHURN SUMMARY ==========")
print(churn_summary)

total_customers = len(churn_dataset)
churned_customers = int(
    (churn_dataset["Churn"] == 1).sum()
)

active_customers = int(
    (churn_dataset["Churn"] == 0).sum()
)

churn_rate = (
    churned_customers / total_customers
) * 100

print("\nTotal customers:", total_customers)
print("Churned customers:", churned_customers)
print("Active customers:", active_customers)
print(f"Churn rate: {churn_rate:.2f}%")

# --------------------------------------------------
# 11. SAVE CHURN REPORT
# --------------------------------------------------

summary_report = pd.DataFrame({
    "Metric": [
        "Observation Start",
        "Observation End",
        "Prediction Start",
        "Prediction End",
        "Total Customers",
        "Churned Customers",
        "Active Customers",
        "Churn Rate Percentage"
    ],
    "Value": [
        str(observation_start),
        str(prediction_start),
        str(prediction_start),
        str(prediction_end),
        total_customers,
        churned_customers,
        active_customers,
        round(churn_rate, 2)
    ]
})

report_file = REPORT_DIR / "churn_summary.csv"

summary_report.to_csv(
    report_file,
    index=False
)

# --------------------------------------------------
# 12. FINAL VALIDATION
# --------------------------------------------------

print("\n========== FINAL VALIDATION ==========")

print("Dataset shape:", churn_dataset.shape)

print("\nMissing values:")
print(churn_dataset.isnull().sum())

print("\nChurn label distribution:")
print(
    churn_dataset["Churn"].value_counts()
    .sort_index()
)

print("\nSample customer records:")
print(churn_dataset.head())

print("\nGenerated files:")
print("- data/processed/churn_dataset.csv")
print("- reports/churn_summary.csv")

print("\nSTAGE 7 COMPLETED SUCCESSFULLY!")
print("=================================")
