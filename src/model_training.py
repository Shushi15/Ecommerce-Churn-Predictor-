
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in [MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD PREPARED DATA
# --------------------------------------------------

print("\nLoading prepared datasets...")

X_train_scaled = pd.read_csv(DATA_DIR / "X_train.csv")
X_test_scaled = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
original_scaler = joblib.load(MODEL_DIR / "feature_scaler.pkl")

X_train_scaled = X_train_scaled[feature_names]
X_test_scaled = X_test_scaled[feature_names]

y_train = y_train.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

if X_train_scaled.empty or X_test_scaled.empty:
    raise ValueError("Training or testing dataset is empty.")

if y_train.nunique() != 2 or y_test.nunique() != 2:
    raise ValueError("Both training and testing data must contain two classes.")

if len(X_train_scaled) != len(y_train):
    raise ValueError("Training features and labels have different lengths.")

if len(X_test_scaled) != len(y_test):
    raise ValueError("Testing features and labels have different lengths.")

print("Training data:", X_train_scaled.shape)
print("Testing data:", X_test_scaled.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# --------------------------------------------------
# 3. RECONSTRUCT UNSCALED TRAINING FEATURES
# --------------------------------------------------

print("\nPreparing leakage-safe validation split...")

X_train_raw = pd.DataFrame(
    original_scaler.inverse_transform(X_train_scaled),
    columns=feature_names
)

# Keep a separate final test set.
# It will not be used for model selection.

X_subtrain_raw, X_validation_raw, y_subtrain, y_validation = (
    train_test_split(
        X_train_raw,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )
)

y_subtrain = y_subtrain.reset_index(drop=True)
y_validation = y_validation.reset_index(drop=True)

# Fit a new scaler ONLY on the subtraining data.

validation_scaler = StandardScaler()

X_subtrain = pd.DataFrame(
    validation_scaler.fit_transform(X_subtrain_raw),
    columns=feature_names
)

X_validation = pd.DataFrame(
    validation_scaler.transform(X_validation_raw),
    columns=feature_names
)

print("Subtraining data:", X_subtrain.shape)
print("Validation data:", X_validation.shape)

# --------------------------------------------------
# 4. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

def create_models():

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

        print("XGBoost is available.")

    except ImportError:
        print("XGBoost is not available. Skipping it.")

    return models


# --------------------------------------------------
# 5. MODEL SELECTION USING VALIDATION DATA
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 1: MODEL SELECTION USING VALIDATION DATA")
print("=" * 60)

validation_results = []
validation_models = {}

for model_name, model in create_models().items():

    print("\nTraining:", model_name)

    model.fit(X_subtrain, y_subtrain)

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]

    metrics = {
        "Model": model_name,
        "Validation_Accuracy": accuracy_score(
            y_validation, predictions
        ),
        "Validation_Precision": precision_score(
            y_validation, predictions, zero_division=0
        ),
        "Validation_Recall": recall_score(
            y_validation, predictions, zero_division=0
        ),
        "Validation_F1": f1_score(
            y_validation, predictions, zero_division=0
        ),
        "Validation_ROC_AUC": roc_auc_score(
            y_validation, probabilities
        )
    }

    validation_results.append(metrics)
    validation_models[model_name] = model

    print(
        f"Validation ROC-AUC: "
        f"{metrics['Validation_ROC_AUC']:.4f}"
    )

validation_df = pd.DataFrame(validation_results)

validation_df = validation_df.sort_values(
    by="Validation_ROC_AUC",
    ascending=False
).reset_index(drop=True)

validation_df.to_csv(
    REPORT_DIR / "model_validation_comparison.csv",
    index=False
)

# Select the best model ONLY using validation ROC-AUC.

best_model_name = validation_df.iloc[0]["Model"]

print("\nSelected model:", best_model_name)
print("Selection metric: Validation ROC-AUC")

# --------------------------------------------------
# 6. RETRAIN MODELS USING FULL TRAINING DATA
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 2: RETRAINING USING FULL TRAINING DATA")
print("=" * 60)

final_models = {}

for model_name, model in create_models().items():

    print("\nRetraining:", model_name)

    model.fit(X_train_scaled, y_train)

    final_models[model_name] = model

    model_filename = (
        model_name.lower()
        .replace(" ", "_")
        + ".pkl"
    )

    joblib.dump(
        model,
        MODEL_DIR / model_filename
    )

    print("Saved:", model_filename)

# Save the selected model.
best_model = final_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_churn_model.pkl"
)

# --------------------------------------------------
# 7. FINAL EVALUATION ON UNTOUCHED TEST DATA
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 3: FINAL TEST SET EVALUATION")
print("=" * 60)

test_results = []
test_predictions = {}

for model_name, model in final_models.items():

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    test_predictions[model_name] = {
        "predictions": predictions,
        "probabilities": probabilities
    }

    metrics = {
        "Model": model_name,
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

    test_results.append(metrics)

    print("\n", model_name)
    print(pd.Series(metrics).to_string())

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Active", "Churned"],
            zero_division=0
        )
    )

# These metrics report test performance.
# They are NOT used to select the best model.

test_results_df = pd.DataFrame(test_results)

# Combine validation selection results and final test metrics.

comparison_df = validation_df.merge(
    test_results_df,
    on="Model",
    how="left"
)

comparison_df["Selected_Model"] = (
    comparison_df["Model"] == best_model_name
)

comparison_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(comparison_df.to_string(index=False))

# --------------------------------------------------
# 8. BEST MODEL CONFUSION MATRIX
# --------------------------------------------------

best_test_predictions = test_predictions[
    best_model_name
]["predictions"]

cm = confusion_matrix(
    y_test,
    best_test_predictions,
    labels=[0, 1]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Active", "Churned"]
)

disp.plot(values_format="d")

plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "best_model_confusion_matrix.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. ROC CURVE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for model_name, predictions in test_predictions.items():

    probabilities = predictions["probabilities"]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_value = roc_auc_score(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_value:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Final Test Set")

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "roc_curve_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. FEATURE IMPORTANCE
# --------------------------------------------------

importance_values = None

if hasattr(best_model, "feature_importances_"):

    importance_values = best_model.feature_importances_

elif hasattr(best_model, "coef_"):

    importance_values = np.abs(
        best_model.coef_[0]
    )

if importance_values is not None:

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    importance.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        importance["Feature"],
        importance["Importance"]
    )

    plt.gca().invert_yaxis()

    plt.title(f"Feature Importance - {best_model_name}")
    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 11. FINAL VALIDATION
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL MODEL TRAINING SUMMARY")
print("=" * 60)

print("Models trained:", len(final_models))
print("Selected model:", best_model_name)

print("\nSelection based on:")
print("Validation ROC-AUC")

print("\nFinal test performance:")
print(
    test_results_df[
        test_results_df["Model"] == best_model_name
    ].to_string(index=False)
)

print("\nSaved model files:")

for model_name in final_models:
    filename = (
        model_name.lower()
        .replace(" ", "_")
        + ".pkl"
    )
    print("-", filename)

print("- best_churn_model.pkl")

print("\nGenerated reports:")
print("- reports/model_validation_comparison.csv")
print("- reports/model_comparison.csv")
print("- reports/figures/best_model_confusion_matrix.png")
print("- reports/figures/roc_curve_comparison.png")

if (REPORT_DIR / "feature_importance.csv").exists():
    print("- reports/feature_importance.csv")
    print("- reports/figures/feature_importance.png")

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
print("========================================")
