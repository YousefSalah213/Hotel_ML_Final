import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from src.utils.comparison_logger import upsert_model_comparison

ARTIFACT_DIR = PROJECT_DIR / "artifacts"
CLEAN_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
RANDOM_STATE = 42
CV_FOLDS = 5


def evaluate_model(model_name, model, X_test, y_test):
    """Evaluate a fitted classifier on the held-out test set."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print(f"{model_name} — HELD-OUT TEST RESULTS")
    print("=" * 60)
    print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1 score : {f1_score(y_test, predictions, zero_division=0):.4f}")

    if y_test.nunique() == 2:
        print(f"ROC-AUC  : {roc_auc_score(y_test, probabilities):.4f}")
    else:
        print("ROC-AUC  : not available because the test set contains only one class")

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print("\nClassification report:")
    print(classification_report(y_test, predictions, digits=4, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; labels 0, 1):")
    print(cm)

    version = "Tuned" if "tuned" in model_name.lower() else "Baseline"
    upsert_model_comparison({
        "task": "Classification",
        "model": "Logistic Regression",
        "version": version,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    })

    return predictions


print("Loading the cleaned dataset...")

if not CLEAN_PATH.exists():
    raise FileNotFoundError(
        "Cleaned dataset is missing. Run python src/data/DataPreprocessing.py first. "
        f"Expected: {CLEAN_PATH}"
    )

hotel = pd.read_pickle(CLEAN_PATH)
TARGET_COLUMN = "IsCanceled"


# Define features and prevent target leakage
# Assumption: prediction is made at or near the time the booking is created.
LEAKAGE_COLUMNS = ["ReservationStatus", "ReservationStatusDate"]
POST_BOOKING_OR_UNCERTAIN_COLUMNS = [
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]
columns_to_drop = [
    col for col in LEAKAGE_COLUMNS + POST_BOOKING_OR_UNCERTAIN_COLUMNS
    if col in hotel.columns
]
print("\nColumns excluded from the features:\n", columns_to_drop, sep="")

X = hotel.drop(columns=[TARGET_COLUMN] + columns_to_drop)
y = hotel[TARGET_COLUMN]
print("\nFeature matrix dimensions:", X.shape)
print("Target dimensions:", y.shape)

# Identify numerical and categorical features
NUMERIC_COLS = X.select_dtypes(include=["number", "bool"]).columns.tolist()
CATEGORICAL_COLS = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()
print("\nNumerical columns:\n", NUMERIC_COLS, sep="")
print("\nCategorical columns:\n", CATEGORICAL_COLS, sep="")

# Split the data before fitting preprocessing to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print("\nTraining feature dimensions:", X_train.shape)
print("Testing feature dimensions:", X_test.shape)
print("\nTraining target distribution:\n", y_train.value_counts(normalize=True).round(3), sep="")
print("\nTesting target distribution:\n", y_test.value_counts(normalize=True).round(3), sep="")

# Build numerical and categorical preprocessing pipelines
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, NUMERIC_COLS),
    ("cat", categorical_pipeline, CATEGORICAL_COLS),
], remainder="drop")

# Avoid requesting more folds than the minority class can support.
minority_count = int(y_train.value_counts().min())
n_splits = min(CV_FOLDS, minority_count)
if n_splits < 2:
    raise ValueError(
        "Classification cross-validation requires at least two training examples "
        "in each class. Check the target distribution and test size."
    )

cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
print(f"Using {n_splits}-fold stratified cross-validation on training data only.")

# ---------------------------------------------------------------------------
# 1. Baseline logistic regression
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("1. BASELINE (UNTUNED) LOGISTIC REGRESSION")
print("=" * 60)

baseline_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

baseline_cv = cross_validate(
    baseline_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=-1,
    error_score="raise",
)

print(f"\nBaseline cross-validation results ({n_splits}-fold):")
for metric in scoring:
    values = baseline_cv[f"test_{metric}"]
    print(f"{metric}: {values.mean():.4f} +/- {values.std():.4f}")

baseline_pipeline.fit(X_train, y_train)
evaluate_model("Baseline logistic regression", baseline_pipeline, X_test, y_test)

# ---------------------------------------------------------------------------
# 2. Hyperparameter tuning
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("2. HYPERPARAMETER-TUNED LOGISTIC REGRESSION")
print("=" * 60)

tuning_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                solver="auto",
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

# scikit-learn 1.10+ uses alpha (= 1 / C) and l1_ratio (0.0 = L2, 1.0 = L1)
# instead of the removed 'penalty' and deprecated 'C' / 'liblinear' parameters.
param_distributions = {
    "classifier__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    "classifier__l1_ratio": [0.0, 0.5, 1.0],
}

random_search = RandomizedSearchCV(
    estimator=tuning_pipeline,
    param_distributions=param_distributions,
    n_iter=8,
    scoring="f1",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    refit=True,
    error_score="raise",
)
random_search.fit(X_train, y_train)

print("\nBest hyperparameters:")
for parameter, value in random_search.best_params_.items():
    print(f"  {parameter}: {value}")
print(f"Best cross-validation F1 selected during search: {random_search.best_score_:.4f}")

# RandomizedSearchCV refits the best pipeline on all training data. Do not run
# another CV on the same data and present it as an independent tuned estimate;
# use the untouched test set for final evaluation instead.
best_tuned_pipeline = random_search.best_estimator_
evaluate_model("Tuned logistic regression", best_tuned_pipeline, X_test, y_test)

# ---------------------------------------------------------------------------
# 3. Save fitted models
# ---------------------------------------------------------------------------
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
baseline_path = ARTIFACT_DIR / "hotel_cancellation_logistic_baseline.joblib"
tuned_path = ARTIFACT_DIR / "hotel_cancellation_logistic_tuned.joblib"

joblib.dump(baseline_pipeline, baseline_path)
joblib.dump(best_tuned_pipeline, tuned_path)

print("\nSaved fitted classification models:")
print(" -", baseline_path)
print(" -", tuned_path)
print("Classification training and evaluation complete.")
