
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "valid_customer_transactions.csv"
)

REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD TRANSACTIONS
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
        "Quantity",
        "StockCode"
    ]
).copy()

df = df[
    (df["Revenue"] > 0) &
    (df["Quantity"] > 0)
].copy()

df["Customer ID"] = df["Customer ID"].astype("int64")

print("Transactions:", len(df))
print("Unique customers:", df["Customer ID"].nunique())

# --------------------------------------------------
# 3. DEFINE TEMPORAL WINDOWS
# --------------------------------------------------

# The dataset ends on 9 December 2011.
# We reserve two non-overlapping 90-day label windows.

max_date = df["InvoiceDate"].max()

test_cutoff = max_date.normalize() - pd.Timedelta(days=90)
train_cutoff = test_cutoff - pd.Timedelta(days=90)

# Each snapshot uses 365 days of historical behaviour.
observation_days = 365
prediction_days = 90

print("\nTEMPORAL VALIDATION WINDOWS")

print("\nTRAINING SNAPSHOT")
print(
    "Observation:",
    train_cutoff - pd.Timedelta(days=observation_days),
    "to",
    train_cutoff
)
print(
    "Label period:",
    train_cutoff,
    "to",
    train_cutoff + pd.Timedelta(days=prediction_days)
)

print("\nTESTING SNAPSHOT")
print(
    "Observation:",
    test_cutoff - pd.Timedelta(days=observation_days),
    "to",
    test_cutoff
)
print(
    "Label period:",
    test_cutoff,
    "to",
    max_date
)

# --------------------------------------------------
# 4. CREATE CUSTOMER SNAPSHOT FUNCTION
# --------------------------------------------------

def create_customer_snapshot(data, cutoff, snapshot_name):

    observation_start = cutoff - pd.Timedelta(
        days=observation_days
    )

    prediction_end = min(
        cutoff + pd.Timedelta(days=prediction_days),
        max_date
    )

    # Historical features: strictly before cutoff.
    historical = data[
        (data["InvoiceDate"] >= observation_start) &
        (data["InvoiceDate"] < cutoff)
    ].copy()

    # Future purchases: cutoff onward.
    future = data[
        (data["InvoiceDate"] >= cutoff) &
        (data["InvoiceDate"] <= prediction_end)
    ].copy()

    if historical.empty:
        raise ValueError(
            f"{snapshot_name}: no historical transactions."
        )

    if future.empty:
        raise ValueError(
            f"{snapshot_name}: no future transactions."
        )

    # Customer features from historical transactions.
    features = historical.groupby("Customer ID").agg(
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        Total_Quantity=("Quantity", "sum"),
        Unique_Products=("StockCode", "nunique")
    ).reset_index()

    features["Recency_Days"] = (
        cutoff - features["LastPurchaseDate"]
    ).dt.days

    features["Average_Order_Value"] = (
        features["Monetary"] / features["Frequency"]
    )

    # Future purchase activity.
    future_activity = future.groupby("Customer ID").agg(
        Future_Purchase_Count=("Invoice", "nunique")
    ).reset_index()

    features = features.merge(
        future_activity,
        on="Customer ID",
        how="left"
    )

    features["Future_Purchase_Count"] = (
        features["Future_Purchase_Count"]
        .fillna(0)
        .astype(int)
    )

    # Churn label: no future purchase.
    features["Churn"] = (
        features["Future_Purchase_Count"] == 0
    ).astype(int)

    features["Snapshot"] = snapshot_name

    return features


# --------------------------------------------------
# 5. BUILD TRAINING AND TESTING SNAPSHOTS
# --------------------------------------------------

print("\nCreating training snapshot...")

train_data = create_customer_snapshot(
    df,
    train_cutoff,
    "Training"
)

print("\nCreating testing snapshot...")

test_data = create_customer_snapshot(
    df,
    test_cutoff,
    "Testing"
)

print("\nTRAINING SNAPSHOT")
print("Customers:", len(train_data))
print(train_data["Churn"].value_counts())

print("\nTESTING SNAPSHOT")
print("Customers:", len(test_data))
print(test_data["Churn"].value_counts())

# --------------------------------------------------
# 6. SELECT MODEL FEATURES
# --------------------------------------------------

feature_columns = [
    "Recency_Days",
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Unique_Products",
    "Average_Order_Value"
]

def prepare_features(data):

    X = data[feature_columns].copy()

    log_columns = [
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Unique_Products",
        "Average_Order_Value"
    ]

    for column in log_columns:
        X[f"Log_{column}"] = np.log1p(
            X[column].clip(lower=0)
        )

    return X


X_train = prepare_features(train_data)
y_train = train_data["Churn"]

X_test = prepare_features(test_data)
y_test = test_data["Churn"]

# --------------------------------------------------
# 7. TRAIN A PIPELINE
# --------------------------------------------------

print("\nTraining Logistic Regression...")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

# --------------------------------------------------
# 8. TEMPORAL TEST EVALUATION
# --------------------------------------------------

print("\nEvaluating on later time period...")

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

if y_test.nunique() != 2:
    raise ValueError(
        "Temporal test period must contain both churn classes."
    )

results = {
    "Model": "Logistic Regression",
    "Training_Customers": len(train_data),
    "Testing_Customers": len(test_data),
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "F1_Score": f1_score(
        y_test, predictions, zero_division=0
    ),
    "ROC_AUC": roc_auc_score(
        y_test, probabilities
    )
}

print("\nTEMPORAL VALIDATION RESULTS")

for key, value in results.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Active", "Churned"],
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

# --------------------------------------------------
# 9. SAVE TEMPORAL DATASETS AND RESULTS
# --------------------------------------------------

train_data.to_csv(
    DATA_DIR / "temporal_train_dataset.csv",
    index=False
)

test_data.to_csv(
    DATA_DIR / "temporal_test_dataset.csv",
    index=False
)

pd.DataFrame([results]).to_csv(
    REPORT_DIR / "temporal_validation_results.csv",
    index=False
)

joblib.dump(
    model,
    MODEL_DIR / "temporal_logistic_regression.pkl"
)

# Save test predictions for later error analysis.
test_predictions = test_data[
    ["Customer ID", "Churn"]
].copy()

test_predictions["Predicted_Churn"] = predictions
test_predictions["Churn_Probability"] = probabilities

test_predictions.to_csv(
    REPORT_DIR / "temporal_test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 10. FINAL VALIDATION
# --------------------------------------------------

print("\n========== FINAL VALIDATION ==========")

print("Training cutoff:", train_cutoff)
print("Testing cutoff:", test_cutoff)

print("Training customers:", len(train_data))
print("Testing customers:", len(test_data))

print("\nMissing training feature values:")
print(X_train.isnull().sum().sum())

print("\nMissing testing feature values:")
print(X_test.isnull().sum().sum())

print("\nGenerated files:")
print("- data/processed/temporal_train_dataset.csv")
print("- data/processed/temporal_test_dataset.csv")
print("- reports/temporal_validation_results.csv")
print("- reports/temporal_test_predictions.csv")
print("- models/temporal_logistic_regression.pkl")

print("\nSTAGE 11 TEMPORAL VALIDATION COMPLETED!")
print("========================================")
