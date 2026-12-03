
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in [REPORT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading training and testing datasets...")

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

if len(X_train_scaled) != len(y_train):
    raise ValueError("Training features and labels have different lengths.")

if len(X_test_scaled) != len(y_test):
    raise ValueError("Testing features and labels have different lengths.")

if y_train.nunique() != 2 or y_test.nunique() != 2:
    raise ValueError("Training and testing datasets must contain both classes.")

print("Training data:", X_train_scaled.shape)
print("Testing data:", X_test_scaled.shape)

# --------------------------------------------------
# 3. LOAD TRAINED MODELS
# --------------------------------------------------

print("\nLoading trained models...")

models = {
    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.pkl"
    ),
    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest.pkl"
    )
}

# --------------------------------------------------
# 4. LOAD VALIDATION-SELECTED MODEL
# --------------------------------------------------

validation_file = REPORT_DIR / "model_validation_comparison.csv"

if not validation_file.exists():
    raise FileNotFoundError(
        "Validation comparison file not found. "
        "Run python src/model_training.py first."
    )

validation_df = pd.read_csv(validation_file)

if validation_df.empty:
    raise ValueError("Model validation comparison file is empty.")

best_model_name = validation_df.iloc[0]["Model"]

if best_model_name not in models:
    raise ValueError(
        f"Selected model '{best_model_name}' is not available "
        "in the loaded models."
    )

best_model = models[best_model_name]

print("\nSelected model from validation results:", best_model_name)

# --------------------------------------------------
# 5. LEAKAGE-SAFE CROSS-VALIDATION
# --------------------------------------------------

print("\nPerforming leakage-safe 5-fold cross-validation...")

# Reconstruct original unscaled training features.
# The saved scaler was fitted on the original training split.

X_train_raw = pd.DataFrame(
    original_scaler.inverse_transform(X_train_scaled),
    columns=feature_names
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = []

for model_name, model in models.items():

    print("\nEvaluating:", model_name)

    # Scaling is fitted independently inside every CV fold.
    cv_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clone(model))
    ])

    scores = cross_validate(
        cv_pipeline,
        X_train_raw,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    cv_results.append({
        "Model": model_name,
        "Accuracy_Mean": scores["test_accuracy"].mean(),
        "Accuracy_Std": scores["test_accuracy"].std(),
        "Precision_Mean": scores["test_precision"].mean(),
        "Recall_Mean": scores["test_recall"].mean(),
        "F1_Mean": scores["test_f1"].mean(),
        "ROC_AUC_Mean": scores["test_roc_auc"].mean(),
        "ROC_AUC_Std": scores["test_roc_auc"].std()
    })

cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    REPORT_DIR / "cross_validation_results.csv",
    index=False
)

print("\nCROSS-VALIDATION RESULTS")
print(cv_df.to_string(index=False))

# --------------------------------------------------
# 6. FINAL TEST SET EVALUATION
# --------------------------------------------------

print("\nEvaluating models on the untouched test set...")

test_results = []
model_predictions = {}

for model_name, model in models.items():

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    model_predictions[model_name] = {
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
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "PR_AUC": average_precision_score(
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

test_df = pd.DataFrame(test_results)

test_df.to_csv(
    REPORT_DIR / "detailed_model_evaluation.csv",
    index=False
)

print("\nTEST SET RESULTS")
print(test_df.to_string(index=False))

# --------------------------------------------------
# 7. CONFUSION MATRICES
# --------------------------------------------------

for model_name, model in models.items():

    predictions = model_predictions[model_name]["predictions"]

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Active", "Churned"]
    )

    disp.plot(values_format="d")

    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    filename = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 8. ROC CURVE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for model_name, predictions in model_predictions.items():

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
        label=f"{model_name} (AUC={auc_value:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "evaluation_roc_curve.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. PRECISION-RECALL CURVE
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for model_name, predictions in model_predictions.items():

    probabilities = predictions["probabilities"]

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        probabilities
    )

    ap = average_precision_score(
        y_test,
        probabilities
    )

    plt.plot(
        recall,
        precision,
        label=f"{model_name} (AP={ap:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. FALSE POSITIVE AND FALSE NEGATIVE ANALYSIS
# --------------------------------------------------

print("\nPreparing prediction error analysis...")

# Use validation-selected model, not test-set model selection.

best_predictions = model_predictions[
    best_model_name
]["predictions"]

best_probabilities = model_predictions[
    best_model_name
]["probabilities"]

original_churn_data = pd.read_csv(
    DATA_DIR / "churn_dataset.csv"
)

# Reconstruct the same stratified split used by feature engineering.
all_indices = np.arange(len(original_churn_data))

_, test_indices = train_test_split(
    all_indices,
    test_size=0.20,
    random_state=42,
    stratify=original_churn_data["Churn"]
)

error_analysis = original_churn_data.iloc[
    test_indices
].copy().reset_index(drop=True)

# Verify that the reconstructed customer rows align with y_test.
reconstructed_labels = error_analysis["Churn"].astype(int).to_numpy()

if not np.array_equal(reconstructed_labels, y_test.to_numpy()):
    raise ValueError(
        "Customer row alignment failed. The reconstructed test "
        "indices do not match y_test. Check the split settings "
        "in feature_engineering.py."
    )

error_analysis["Actual_Churn"] = y_test.to_numpy()
error_analysis["Predicted_Churn"] = best_predictions
error_analysis["Churn_Probability"] = best_probabilities

error_analysis["Prediction_Result"] = np.select(
    [
        (error_analysis["Actual_Churn"] == 1) &
        (error_analysis["Predicted_Churn"] == 1),

        (error_analysis["Actual_Churn"] == 0) &
        (error_analysis["Predicted_Churn"] == 0),

        (error_analysis["Actual_Churn"] == 0) &
        (error_analysis["Predicted_Churn"] == 1),

        (error_analysis["Actual_Churn"] == 1) &
        (error_analysis["Predicted_Churn"] == 0)
    ],
    [
        "True Positive",
        "True Negative",
        "False Positive",
        "False Negative"
    ],
    default="Unknown"
)

error_analysis.to_csv(
    REPORT_DIR / "prediction_error_analysis.csv",
    index=False
)

print("\nPREDICTION ERROR SUMMARY")
print(
    error_analysis["Prediction_Result"].value_counts()
)

# --------------------------------------------------
# 11. FEATURE COEFFICIENTS / IMPORTANCE
# --------------------------------------------------

if hasattr(best_model, "feature_importances_"):

    importance_values = best_model.feature_importances_

elif hasattr(best_model, "coef_"):

    importance_values = np.abs(
        best_model.coef_[0]
    )

else:
    importance_values = None

if importance_values is not None:

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / "model_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.gca().invert_yaxis()

    plt.title(f"Feature Importance - {best_model_name}")
    plt.xlabel("Importance / Absolute Coefficient")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "evaluation_feature_importance.png",
        dpi=300
    )

    plt.close()

    print("\nFEATURE IMPORTANCE")
    print(importance_df.to_string(index=False))

# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n========== STAGE 10 SUMMARY ==========")

print("Models evaluated:", len(models))
print("Selected model:", best_model_name)
print("Selection based on: Validation ROC-AUC")

print("\nSelected model final test results:")

print(
    test_df[
        test_df["Model"] == best_model_name
    ].to_string(index=False)
)

print("\nGenerated reports:")
print("- reports/cross_validation_results.csv")
print("- reports/detailed_model_evaluation.csv")
print("- reports/prediction_error_analysis.csv")
print("- reports/model_feature_importance.csv")

print("\nGenerated charts:")
print("- reports/figures/logistic_regression_confusion_matrix.png")
print("- reports/figures/random_forest_confusion_matrix.png")
print("- reports/figures/evaluation_roc_curve.png")
print("- reports/figures/precision_recall_curve.png")
print("- reports/figures/evaluation_feature_importance.png")

print("\nSTAGE 10 COMPLETED SUCCESSFULLY!")
print("=================================")
