
import pandas as pd
import numpy as np

# ==========================================
# 1. INSPECT EXCEL WORKSHEETS
# ==========================================

file_path = "data/raw/online_retail_II.xlsx"

excel = pd.ExcelFile(file_path)

print("\nWORKSHEETS AVAILABLE:")
print(excel.sheet_names)


# ==========================================
# 2. LOAD ALL WORKSHEETS
# ==========================================

sheets = pd.read_excel(file_path, sheet_name=None)

dataframes = []

for sheet_name, data in sheets.items():
    data["Source_Sheet"] = sheet_name
    dataframes.append(data)

df = pd.concat(dataframes, ignore_index=True)

print("\nCOMBINED DATASET SHAPE:")
print(df.shape)


# ==========================================
# 3. MISSING VALUE ANALYSIS
# ==========================================

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nMISSING VALUE PERCENTAGE:")
print((df.isnull().mean() * 100).round(2))


# ==========================================
# 4. DUPLICATE TRANSACTION ANALYSIS
# ==========================================

print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())


# ==========================================
# 5. CANCELLED INVOICE ANALYSIS
# ==========================================

cancelled = df[
    df["Invoice"].astype("string").str.startswith("C", na=False)
]

print("\nCANCELLED INVOICES:")
print(len(cancelled))


# ==========================================
# 6. NEGATIVE QUANTITY ANALYSIS
# ==========================================

negative_quantity = df[df["Quantity"] < 0]

print("\nNEGATIVE QUANTITY RECORDS:")
print(len(negative_quantity))


# ==========================================
# 7. PRICE ANALYSIS
# ==========================================

zero_price = df[df["Price"] == 0]

negative_price = df[df["Price"] < 0]

print("\nZERO PRICE RECORDS:")
print(len(zero_price))

print("\nNEGATIVE PRICE RECORDS:")
print(len(negative_price))


# ==========================================
# 8. CUSTOMER ID ANALYSIS
# ==========================================

missing_customer = df["Customer ID"].isnull()

print("\nMISSING CUSTOMER IDs:")
print(missing_customer.sum())


# ==========================================
# 9. GENERAL DATASET SUMMARY
# ==========================================

print("\nDATASET STATISTICS:")
print(df.describe(include="all"))


# ==========================================
# 10. SAVE DATA QUALITY REPORT
# ==========================================

report = pd.DataFrame({
    "Metric": [
        "Total Transactions",
        "Duplicate Records",
        "Cancelled Invoices",
        "Negative Quantities",
        "Zero Prices",
        "Negative Prices",
        "Missing Customer IDs"
    ],
    "Count": [
        len(df),
        df.duplicated().sum(),
        len(cancelled),
        len(negative_quantity),
        len(zero_price),
        len(negative_price),
        missing_customer.sum()
    ]
})

report.to_csv("reports/data_quality_report.csv", index=False)

print("\nDATA QUALITY REPORT SAVED SUCCESSFULLY!")
print(report)

# ==========================================
# STAGE 4: INVESTIGATE DATA QUALITY ISSUES
# ==========================================

# 1. Inspect missing Customer ID records

print("\n--- MISSING CUSTOMER ID EXAMPLES ---")
print(
    df[df["Customer ID"].isnull()]
    .head(10)
)


# 2. Inspect duplicate transactions

print("\n--- DUPLICATE TRANSACTION EXAMPLES ---")

duplicate_examples = df[df.duplicated(keep=False)].copy()

duplicate_examples["Invoice_Sort"] = (
    duplicate_examples["Invoice"].astype(str)
)

print(
    duplicate_examples
    .sort_values("Invoice_Sort")
    .drop(columns=["Invoice_Sort"])
    .head(20)
)

# 3. Inspect cancelled invoices

print("\n--- CANCELLED INVOICE EXAMPLES ---")
print(cancelled.head(10))


# 4. Inspect negative quantities

print("\n--- NEGATIVE QUANTITY EXAMPLES ---")
print(negative_quantity.head(10))


# 5. Inspect zero-price transactions

print("\n--- ZERO PRICE EXAMPLES ---")
print(zero_price.head(10))


# 6. Inspect negative-price transactions

print("\n--- NEGATIVE PRICE EXAMPLES ---")
print(negative_price)


# 7. Check transaction dates

print("\n--- TRANSACTION DATE RANGE ---")
print("Earliest:", df["InvoiceDate"].min())
print("Latest:", df["InvoiceDate"].max())


# 8. Check customer counts

print("\n--- CUSTOMER STATISTICS ---")
print("Unique Customers:", df["Customer ID"].nunique())

print("\nInvestigation completed!")
