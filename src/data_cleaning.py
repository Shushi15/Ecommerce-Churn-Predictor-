
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# STAGE 5: ADVANCED DATA CLEANING
# ==========================================

# 1. DEFINE PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD BOTH EXCEL WORKSHEETS
# ==========================================

print("\nLOADING EXCEL DATASET...")

sheets = pd.read_excel(INPUT_FILE, sheet_name=None)

dataframes = []

for sheet_name, data in sheets.items():

    data.columns = data.columns.str.strip()

    data["Source_Sheet"] = sheet_name

    dataframes.append(data)

df = pd.concat(dataframes, ignore_index=True)

# Store original record count
original_count = len(df)

print("Original dataset shape:", df.shape)
print("Total worksheets loaded:", len(sheets))


# ==========================================
# 3. STANDARDIZE COLUMN FORMATS
# ==========================================

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"], errors="coerce"
)

df["Quantity"] = pd.to_numeric(
    df["Quantity"], errors="coerce"
)

df["Price"] = pd.to_numeric(
    df["Price"], errors="coerce"
)

df["Customer ID"] = pd.to_numeric(
    df["Customer ID"], errors="coerce"
)

print("\nDATA TYPES STANDARDIZED")

print("\nDATA TYPES:")
print(df.dtypes)


# ==========================================
# 4. VALIDATE DUPLICATE TRANSACTIONS
# ==========================================

# Source_Sheet is metadata, not transaction data.

transaction_columns = [
    col for col in df.columns
    if col != "Source_Sheet"
]

# Duplicates including Source_Sheet
duplicates_with_source = df.duplicated().sum()

# Duplicates excluding Source_Sheet
duplicates_without_source = df.duplicated(
    subset=transaction_columns
).sum()

# Find duplicate groups appearing in multiple sheets
duplicate_rows = df[
    df.duplicated(
        subset=transaction_columns,
        keep=False
    )
]

cross_sheet_groups = (
    duplicate_rows
    .groupby(transaction_columns, dropna=False)
    ["Source_Sheet"]
    .nunique()
)

cross_sheet_count = int(
    (cross_sheet_groups > 1).sum()
)

print("\n--- DUPLICATE VALIDATION ---")

print(
    "Duplicates including Source_Sheet:",
    duplicates_with_source
)

print(
    "Duplicates excluding Source_Sheet:",
    duplicates_without_source
)

print(
    "Duplicate groups across worksheets:",
    cross_sheet_count
)

print("\nCROSS-WORKSHEET DUPLICATE EXAMPLES:")

cross_sheet_examples = duplicate_rows[
    duplicate_rows.duplicated(
        subset=transaction_columns,
        keep=False
    )
]

cross_sheet_examples = cross_sheet_examples[
    cross_sheet_examples["Source_Sheet"].isin(
        df["Source_Sheet"].unique()
    )
]

print(
    cross_sheet_examples.head(10)
)


# ==========================================
# 5. REMOVE EXACT DUPLICATE TRANSACTIONS
# ==========================================

duplicate_count = duplicates_without_source

df = df.drop_duplicates(
    subset=transaction_columns
).copy()

print("\nDUPLICATE TRANSACTIONS REMOVED:",
      duplicate_count)

print("RECORDS AFTER DEDUPLICATION:", len(df))


# ==========================================
# 6. IDENTIFY CANCELLED INVOICES
# ==========================================

invoice_text = (
    df["Invoice"]
    .astype("string")
    .str.strip()
    .str.upper()
)

df["Is_Cancelled"] = invoice_text.str.startswith(
    "C", na=False
)

cancelled_transactions = df[
    df["Is_Cancelled"]
].copy()

print(
    "\nCANCELLED TRANSACTIONS:",
    len(cancelled_transactions)
)


# ==========================================
# 7. IDENTIFY PRODUCT RETURNS
# ==========================================

# Negative quantities in non-cancelled invoices.

df["Is_Return"] = (
    (df["Quantity"] < 0) &
    (~df["Is_Cancelled"])
)

return_transactions = df[
    df["Is_Return"]
].copy()

print(
    "\nNON-CANCELLED RETURN TRANSACTIONS:",
    len(return_transactions)
)


# ==========================================
# 8. IDENTIFY MISSING CUSTOMER IDs
# ==========================================

missing_customer_transactions = df[
    df["Customer ID"].isna()
].copy()

print(
    "\nMISSING CUSTOMER ID RECORDS:",
    len(missing_customer_transactions)
)


# ==========================================
# 9. IDENTIFY INVALID PRICES
# ==========================================

df["Is_Invalid_Price"] = (
    df["Price"].isna() |
    (df["Price"] <= 0)
)

invalid_price_transactions = df[
    df["Is_Invalid_Price"]
].copy()

print(
    "\nZERO OR NEGATIVE PRICE RECORDS:",
    len(invalid_price_transactions)
)


# ==========================================
# 10. CALCULATE TRANSACTION REVENUE
# ==========================================

df["Revenue"] = (
    df["Quantity"] * df["Price"]
)

print("\nTRANSACTION REVENUE CALCULATED")


# ==========================================
# 11. CREATE VALID CUSTOMER PURCHASE DATA
# ==========================================

# Include only identified customers,
# completed invoices, positive quantities
# and positive prices.

valid_mask = (
    df["Customer ID"].notna() &
    (~df["Is_Cancelled"]) &
    (df["Quantity"] > 0) &
    (df["Price"] > 0) &
    (df["InvoiceDate"].notna())
)

valid_customer_transactions = df[
    valid_mask
].copy()

print(
    "\nVALID CUSTOMER PURCHASE RECORDS:",
    len(valid_customer_transactions)
)

print(
    "UNIQUE CUSTOMERS:",
    valid_customer_transactions["Customer ID"].nunique()
)


# ==========================================
# 12. SAVE CLEANED DATASETS
# ==========================================

print("\nSAVING CLEANED DATASETS...")


# Save all deduplicated transactions

df.to_csv(
    OUTPUT_DIR / "cleaned_transactions.csv",
    index=False
)


# Save valid customer purchases

valid_customer_transactions.to_csv(
    OUTPUT_DIR / "valid_customer_transactions.csv",
    index=False
)


# Save cancelled transactions

cancelled_transactions.to_csv(
    OUTPUT_DIR / "cancelled_transactions.csv",
    index=False
)


# Save product returns

return_transactions.to_csv(
    OUTPUT_DIR / "return_transactions.csv",
    index=False
)


# Save records with missing Customer IDs

missing_customer_transactions.to_csv(
    OUTPUT_DIR / "missing_customer_transactions.csv",
    index=False
)


# Save invalid price records

invalid_price_transactions.to_csv(
    OUTPUT_DIR / "invalid_price_transactions.csv",
    index=False
)

print("ALL DATASETS EXPORTED SUCCESSFULLY!")


# ==========================================
# 13. GENERATE DATA QUALITY SUMMARY
# ==========================================

summary = pd.DataFrame({

    "Metric": [

        "Original Transactions",

        "Duplicates Including Source Sheet",

        "Duplicates Excluding Source Sheet",

        "Cross-Worksheet Duplicate Groups",

        "Duplicate Transactions Removed",

        "Transactions After Deduplication",

        "Cancelled Transactions",

        "Non-Cancelled Return Transactions",

        "Missing Customer ID Records",

        "Invalid Price Records",

        "Valid Customer Purchase Records",

        "Unique Customers in Valid Purchases"

    ],

    "Count": [

        original_count,

        duplicates_with_source,

        duplicates_without_source,

        cross_sheet_count,

        duplicate_count,

        len(df),

        len(cancelled_transactions),

        len(return_transactions),

        len(missing_customer_transactions),

        len(invalid_price_transactions),

        len(valid_customer_transactions),

        valid_customer_transactions[
            "Customer ID"
        ].nunique()

    ]

})


# Export quality report

summary.to_csv(
    REPORT_DIR / "data_quality_summary.csv",
    index=False
)


# ==========================================
# 14. FINAL DATA VERIFICATION
# ==========================================

print("\n" + "=" * 55)

print("ADVANCED DATA CLEANING COMPLETED")

print("=" * 55)


print("\nORIGINAL DATASET SHAPE:")

print(original_count)


print("\nCLEANED DATASET SHAPE:")

print(df.shape)


print("\nVALID CUSTOMER DATASET SHAPE:")

print(valid_customer_transactions.shape)


print("\nREMAINING EXACT DUPLICATES:")

print(
    df.duplicated(
        subset=transaction_columns
    ).sum()
)


print("\nMISSING VALUES IN CLEANED DATA:")

print(df.isnull().sum())


print("\nUNIQUE CUSTOMER COUNT:")

print(
    valid_customer_transactions[
        "Customer ID"
    ].nunique()
)


print("\nOUTPUT DATASET LOCATION:")

print(OUTPUT_DIR)


print("\nDATA QUALITY SUMMARY:")

print(summary.to_string(index=False))


print("\nREPORT LOCATION:")

print(REPORT_DIR)


print("\nALL CLEANING OPERATIONS COMPLETED SUCCESSFULLY!")
