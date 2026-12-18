import sys
from pathlib import Path
import joblib
import pandas as pd

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, RandomizedSearchCV, train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)


# SETTINGS
PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from src.utils.comparison_logger import upsert_model_comparison
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
CLEAN_PATH = Path(__file__).resolve().parents[2] / "datasets" / "hotel_booking" / "H2_clean.pkl"

RANDOM_STATE = 42
CV_FOLDS = 5
MIN_CATEGORY_FREQUENCY = 30
TARGET = "IsCanceled"

LEAKAGE_COLUMNS = [
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests"
]


# FUNCTION TO PRINT TEST RESULTS
def print_results(y_test, y_pred, y_prob, version=None):

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    if version is not None:
        upsert_model_comparison({
            "task": "Classification",
            "model": "AdaBoost",
            "version": version,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "ROC_AUC": roc,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })


# 1. LOAD AND PREPARE DATA

print("\nLoading dataset...")

hotel = pd.read_pickle(CLEAN_PATH)

y = hotel[TARGET].astype(int)

columns_to_drop = [TARGET] + LEAKAGE_COLUMNS
columns_to_drop = [col for col in columns_to_drop if col in hotel.columns]

X = hotel.drop(columns=columns_to_drop)

print("Dataset loaded successfully.")
print("Number of features:", X.shape[1])
print("Number of records:", X.shape[0])


# 2. SPLIT DATA

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
categorical_cols = [col for col in X.columns if col not in numeric_cols]

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# 3. PREPROCESSING

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("encoder", OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=MIN_CATEGORY_FREQUENCY,
        sparse_output=True
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])


# 4. CROSS-VALIDATION SETTINGS

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


# 5. BASELINE ADABOOST MODEL

print("\n========== BASELINE MODEL ==========")

baseline_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=1,
            random_state=RANDOM_STATE
        ),
        n_estimators=100,
        learning_rate=1.0,
        random_state=RANDOM_STATE
    ))
])

cv_scores_base = cross_validate(
    baseline_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)

print("\n5-Fold Cross-Validation:")

for metric in scoring:
    scores = cv_scores_base["test_" + metric]
    print(f"{metric.upper()}: {scores.mean():.4f}")

baseline_pipeline.fit(X_train, y_train)

y_pred_base = baseline_pipeline.predict(X_test)
y_prob_base = baseline_pipeline.predict_proba(X_test)[:, 1]

print("\nTest Results:")
print_results(y_test, y_pred_base, y_prob_base, version="Baseline")


# 6. TUNE ADABOOST MODEL

print("\n========== TUNED MODEL ==========")

tuning_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", AdaBoostClassifier(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        random_state=RANDOM_STATE
    ))
])

param_distributions = {
    "classifier__n_estimators": [100, 200, 300, 400, 500],
    "classifier__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    "classifier__estimator__max_depth": [1, 2, 3],
    "classifier__estimator__class_weight": [None, "balanced"]
}

print("\nSearching for the best parameters...")

random_search = RandomizedSearchCV(
    estimator=tuning_pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="f1",
    cv=3,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=0,
    refit=True
)

random_search.fit(X_train, y_train)

best_adaboost_pipeline = random_search.best_estimator_

print("\nBest Parameters:")
for param, value in random_search.best_params_.items():
    print(f"{param}: {value}")


# 7. EVALUATE TUNED MODEL

cv_scores_tuned = cross_validate(
    best_adaboost_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)

print("\n5-Fold Cross-Validation:")

for metric in scoring:
    scores = cv_scores_tuned["test_" + metric]
    print(f"{metric.upper()}: {scores.mean():.4f}")

# RandomizedSearchCV already fitted the best model because refit=True.

y_pred_tuned = best_adaboost_pipeline.predict(X_test)
y_prob_tuned = best_adaboost_pipeline.predict_proba(X_test)[:, 1]

print("\nTest Results:")
print_results(y_test, y_pred_tuned, y_prob_tuned, version="Tuned")


# 8. SAVE MODELS

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump( baseline_pipeline, ARTIFACT_DIR / "hotel_cancellation_adaboost_baseline.joblib")
joblib.dump(best_adaboost_pipeline,ARTIFACT_DIR / "hotel_cancellation_adaboost_tuned.joblib")

print("\nModels saved successfully.")
