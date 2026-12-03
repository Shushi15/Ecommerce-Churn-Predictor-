
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "churn_dataset.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in [OUTPUT_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD CHURN DATASET
# --------------------------------------------------

print("\nLoading churn dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)
print("Customers:", len(df))

# --------------------------------------------------
# 3. DATA VALIDATION
# --------------------------------------------------

print("\nChecking missing values...")
print(df.isnull().sum())

if df.isnull().sum().any():
    raise ValueError("Missing values detected. Resolve them before proceeding.")

if not set(df["Churn"].unique()).issubset({0, 1}):
    raise ValueError("Churn target must contain only 0 and 1.")

if df["Churn"].nunique() != 2:
    raise ValueError("Both churn classes must be present.")

# --------------------------------------------------
# 4. SELECT PREDICTIVE FEATURES
# --------------------------------------------------

# Exclude Customer ID because it is an identifier.
# Exclude Future_Purchase_Count because it contains
# information from the future and causes data leakage.

feature_columns = [
    "Recency_Days",
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Unique_Products",
    "Average_Order_Value"
]

X = df[feature_columns].copy()
y = df["Churn"].copy()

print("\nSelected features:")
print(feature_columns)

print("\nTarget distribution:")
print(y.value_counts())

# --------------------------------------------------
# 5. FEATURE ENGINEERING
# --------------------------------------------------

print("\nApplying logarithmic transformations...")

# Purchase-related variables are often highly skewed.
# log1p reduces skew while preserving zero values.

log_columns = [
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Unique_Products",
    "Average_Order_Value"
]

for column in log_columns:
    X[f"Log_{column}"] = np.log1p(X[column])

# Keep original features and transformed features.
# This lets us compare their usefulness later.

print("\nEngineered features:")
print(X.columns.tolist())

# --------------------------------------------------
# 6. CHECK OUTLIERS
# --------------------------------------------------

print("\nChecking potential outliers using IQR...")

outlier_report = []

for column in feature_columns:

    Q1 = X[column].quantile(0.25)
    Q3 = X[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outlier_count = (
        (X[column] < lower_bound) |
        (X[column] > upper_bound)
    ).sum()

    outlier_report.append({
        "Feature": column,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Outlier_Count": int(outlier_count)
    })

outlier_df = pd.DataFrame(outlier_report)

outlier_df.to_csv(
    REPORT_DIR / "outlier_report.csv",
    index=False
)

print(outlier_df.to_string(index=False))

# We are reporting outliers, not deleting them.
# Unusually high customer spending can be genuine.

# --------------------------------------------------
# 7. CORRELATION ANALYSIS
# --------------------------------------------------

print("\nGenerating feature correlation heatmap...")

correlation_data = X.copy()
correlation_data["Churn"] = y

correlation_matrix = correlation_data.corr()

plt.figure(figsize=(12, 9))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=75,
    ha="right"
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "feature_correlation.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 8. TRAIN-TEST SPLIT
# --------------------------------------------------

print("\nSplitting dataset into training and testing sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# --------------------------------------------------
# 9. FEATURE SCALING
# --------------------------------------------------

print("\nScaling numerical features...")

scaler = StandardScaler()

# Fit scaler ONLY on training data.
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using the training scaler.
X_test_scaled = scaler.transform(X_test)

# Convert arrays back to DataFrames.
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X.columns
)

# --------------------------------------------------
# 10. SAVE PREPARED DATASETS
# --------------------------------------------------

print("\nSaving prepared datasets...")

X_train_scaled.to_csv(
    OUTPUT_DIR / "X_train.csv",
    index=False
)

X_test_scaled.to_csv(
    OUTPUT_DIR / "X_test.csv",
    index=False
)

y_train.to_frame().to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_frame().to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)

# Save the fitted scaler for future predictions.
joblib.dump(
    scaler,
    MODEL_DIR / "feature_scaler.pkl"
)

# Save feature names to preserve the exact order.
joblib.dump(
    X.columns.tolist(),
    MODEL_DIR / "feature_names.pkl"
)

# --------------------------------------------------
# 11. SAVE FEATURE ENGINEERING SUMMARY
# --------------------------------------------------

summary = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Total Original Features",
        "Total Engineered Features",
        "Training Records",
        "Testing Records",
        "Training Percentage",
        "Testing Percentage",
        "Random State"
    ],
    "Value": [
        len(df),
        len(feature_columns),
        X.shape[1],
        len(X_train),
        len(X_test),
        "80%",
        "20%",
        42
    ]
})

summary.to_csv(
    REPORT_DIR / "feature_engineering_summary.csv",
    index=False
)

# --------------------------------------------------
# 12. FINAL VALIDATION
# --------------------------------------------------

print("\n========== FINAL VALIDATION ==========")

print("Original dataset:", df.shape)
print("Engineered feature dataset:", X.shape)

print("Training feature shape:", X_train_scaled.shape)
print("Testing feature shape:", X_test_scaled.shape)

print("\nMissing values in training data:")
print(X_train_scaled.isnull().sum().sum())

print("\nMissing values in testing data:")
print(X_test_scaled.isnull().sum().sum())

print("\nGenerated files:")
print("- data/processed/X_train.csv")
print("- data/processed/X_test.csv")
print("- data/processed/y_train.csv")
print("- data/processed/y_test.csv")
print("- models/feature_scaler.pkl")
print("- models/feature_names.pkl")
print("- reports/outlier_report.csv")
print("- reports/feature_engineering_summary.csv")
print("- reports/figures/feature_correlation.png")

print("\nSTAGE 8 COMPLETED SUCCESSFULLY!")
print("=================================")
