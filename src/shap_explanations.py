
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap

from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "temporal_logistic_regression.pkl"

TRAIN_FILE = DATA_DIR / "temporal_train_dataset.csv"
TEST_FILE = DATA_DIR / "temporal_test_dataset.csv"

# --------------------------------------------------
# 2. CHECK REQUIRED FILES
# --------------------------------------------------

for file in [MODEL_FILE, TRAIN_FILE, TEST_FILE]:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found: {file}\n"
            "Run the existing temporal validation script first."
        )

print("\nLoading temporal model and datasets...")

model = joblib.load(MODEL_FILE)

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

# --------------------------------------------------
# 3. PREPARE FEATURES
# --------------------------------------------------

feature_columns = [
    "Recency_Days",
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Unique_Products",
    "Average_Order_Value"
]

log_columns = [
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Unique_Products",
    "Average_Order_Value"
]


def prepare_features(data):

    X = data[feature_columns].copy()

    for column in log_columns:
        X[f"Log_{column}"] = np.log1p(
            X[column].clip(lower=0)
        )

    return X


X_train = prepare_features(train_df)
X_test = prepare_features(test_df)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

# --------------------------------------------------
# 4. SELECT BACKGROUND AND EXPLANATION DATA
# --------------------------------------------------

# Use a small representative training sample
# as the SHAP background dataset.

background = X_train.sample(
    n=min(50, len(X_train)),
    random_state=42
)

# Explain up to 50 testing customers.

sample_size = min(50, len(X_test))

X_explain = X_test.sample(
    n=sample_size,
    random_state=42
)

print("\nBackground samples:", len(background))
print("Customers to explain:", len(X_explain))

# --------------------------------------------------
# 5. DEFINE MODEL PREDICTION FUNCTION
# --------------------------------------------------

def predict_churn(data):

    data = pd.DataFrame(
        data,
        columns=X_train.columns
    )

    # Class 1 represents churn.

    return model.predict_proba(data)[:, 1]


# --------------------------------------------------
# 6. CREATE SHAP EXPLAINER
# --------------------------------------------------

print("\nCreating SHAP explainer...")

explainer = shap.Explainer(
    predict_churn,
    background,
    algorithm="permutation",
    feature_names=X_train.columns.tolist()
)

# Permutation SHAP needs at least 2 * features + 1 evaluations.

max_evaluations = 2 * X_train.shape[1] + 1

print("Calculating SHAP values...")

shap_values = explainer(
    X_explain,
    max_evals=max_evaluations
)

print("SHAP calculation completed!")

# --------------------------------------------------
# 7. GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

print("\nGenerating SHAP feature importance...")

plt.figure()

shap.plots.bar(
    shap_values,
    max_display=12,
    show=False
)

plt.title("SHAP Global Feature Importance")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 8. SHAP SUMMARY PLOT
# --------------------------------------------------

print("\nGenerating SHAP summary plot...")

plt.figure()

shap.plots.beeswarm(
    shap_values,
    max_display=12,
    show=False
)

plt.title("SHAP Summary Plot")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. INDIVIDUAL CUSTOMER EXPLANATION
# --------------------------------------------------

print("\nGenerating individual customer explanation...")

plt.figure()

shap.plots.waterfall(
    shap_values[0],
    max_display=12,
    show=False
)

plt.title("Individual Customer Churn Explanation")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_customer_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 10. SAVE CUSTOMER CONTRIBUTIONS
# --------------------------------------------------

contributions = pd.DataFrame(
    shap_values.values,
    columns=X_explain.columns
)

contributions.insert(
    0,
    "Customer_ID",
    test_df.loc[X_explain.index, "Customer ID"].values
)

contributions["Predicted_Churn_Probability"] = (
    predict_churn(X_explain)
)

contributions.to_csv(
    REPORT_DIR / "shap_customer_contributions.csv",
    index=False
)

# --------------------------------------------------
# 11. FINAL VALIDATION
# --------------------------------------------------

print("\n========== SHAP VALIDATION ==========")

print("Model:", MODEL_FILE.name)
print("Features explained:", X_train.shape[1])
print("Customers explained:", len(X_explain))

print("\nGenerated files:")

print("- reports/figures/shap_feature_importance.png")
print("- reports/figures/shap_summary_plot.png")
print("- reports/figures/shap_customer_explanation.png")
print("- reports/shap_customer_contributions.csv")

print("\nSHAP EXPLAINABILITY COMPLETED SUCCESSFULLY!")
print("==========================================")
