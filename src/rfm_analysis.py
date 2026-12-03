
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "valid_customer_transactions.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD VALID CUSTOMER TRANSACTIONS
# --------------------------------------------------

print("\nLoading valid customer transactions...")

df = pd.read_csv(INPUT_FILE)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
df["Revenue"] = pd.to_numeric(df["Revenue"], errors="coerce")

df = df.dropna(
    subset=["Customer ID", "InvoiceDate", "Invoice", "Revenue"]
)

df = df[
    (df["Revenue"] > 0) &
    (df["Customer ID"] > 0)
].copy()

df["Customer ID"] = df["Customer ID"].astype("int64")

print("Transactions loaded:", len(df))
print("Unique customers:", df["Customer ID"].nunique())

# --------------------------------------------------
# 3. DEFINE REFERENCE DATE
# --------------------------------------------------

# This date is used for retrospective RFM segmentation.
# It is one day after the last transaction in the dataset.

reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("\nReference date:", reference_date)

# --------------------------------------------------
# 4. CALCULATE RFM METRICS
# --------------------------------------------------

print("\nCalculating RFM metrics...")

rfm = df.groupby("Customer ID").agg(
    Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum")
).reset_index()

rfm.columns = [
    "CustomerID",
    "Recency",
    "Frequency",
    "Monetary"
]

print("\nRFM dataset created successfully.")
print(rfm.head())

# --------------------------------------------------
# 5. CALCULATE RFM SCORES
# --------------------------------------------------

# Rank-based scoring handles repeated values more reliably.

rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["RFM_Score"] = (
    rfm["R_Score"].astype(str) +
    rfm["F_Score"].astype(str) +
    rfm["M_Score"].astype(str)
)

# --------------------------------------------------
# 6. CUSTOMER SEGMENTATION
# --------------------------------------------------

def assign_segment(row):

    r = row["R_Score"]
    f = row["F_Score"]
    m = row["M_Score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"

    elif f >= 4 and m >= 3:
        return "Loyal Customers"

    elif r >= 4 and f <= 2:
        return "Recent Customers"

    elif r <= 2 and f >= 3:
        return "At Risk"

    elif r <= 2 and f <= 2:
        return "Hibernating"

    elif r >= 3 and f >= 3:
        return "Potential Loyalists"

    else:
        return "Need Attention"


rfm["Segment"] = rfm.apply(assign_segment, axis=1)

# --------------------------------------------------
# 7. SAVE RFM DATASET
# --------------------------------------------------

output_file = OUTPUT_DIR / "customer_rfm.csv"

rfm.to_csv(output_file, index=False)

print("\nRFM dataset saved:", output_file)

# --------------------------------------------------
# 8. CUSTOMER SEGMENT SUMMARY
# --------------------------------------------------

segment_summary = rfm.groupby("Segment").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Recency=("Recency", "mean"),
    Average_Frequency=("Frequency", "mean"),
    Average_Monetary=("Monetary", "mean"),
    Total_Revenue=("Monetary", "sum")
).reset_index()

segment_summary = segment_summary.sort_values(
    by="Customer_Count",
    ascending=False
)

summary_file = REPORT_DIR / "rfm_segment_summary.csv"

segment_summary.to_csv(summary_file, index=False)

print("\nCUSTOMER SEGMENT SUMMARY")
print(segment_summary.to_string(index=False))

# --------------------------------------------------
# 9. VISUALIZATION 1: SEGMENT DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

segment_counts = rfm["Segment"].value_counts()

plt.bar(
    segment_counts.index,
    segment_counts.values
)

plt.title("Customer Distribution by RFM Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "customer_segment_distribution.png",
    dpi=300
)

plt.show()

# --------------------------------------------------
# 10. VISUALIZATION 2: RECENCY VS FREQUENCY
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    rfm["Recency"],
    rfm["Frequency"],
    alpha=0.5
)

plt.title("Customer Recency vs Frequency")
plt.xlabel("Recency (Days)")
plt.ylabel("Purchase Frequency")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "recency_vs_frequency.png",
    dpi=300
)

plt.show()

# --------------------------------------------------
# 11. VISUALIZATION 3: MONETARY DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.hist(
    rfm["Monetary"],
    bins=40
)

plt.title("Customer Monetary Value Distribution")
plt.xlabel("Total Customer Spend (GBP)")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "monetary_distribution.png",
    dpi=300
)

plt.show()

# --------------------------------------------------
# 12. FINAL VALIDATION
# --------------------------------------------------

print("\n========== RFM ANALYSIS COMPLETED ==========")

print("Total customers analysed:", len(rfm))
print("Total customer segments:", rfm["Segment"].nunique())

print("\nRFM score distribution:")
print(rfm["RFM_Score"].value_counts().head(10))

print("\nSegment counts:")
print(rfm["Segment"].value_counts())

print("\nGenerated files:")
print("- data/processed/customer_rfm.csv")
print("- reports/rfm_segment_summary.csv")
print("- reports/figures/customer_segment_distribution.png")
print("- reports/figures/recency_vs_frequency.png")
print("- reports/figures/monetary_distribution.png")

print("\n============================================")
