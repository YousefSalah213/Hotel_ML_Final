from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

PROJECT_DIR = Path(__file__).resolve().parents[2]
CLEAN_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

hotel = pd.read_pickle(CLEAN_PATH)

target = "IsCanceled"
drop_cols = [
    c for c in [
        target, "ReservationStatus", "ReservationStatusDate",
        "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
        "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    ]
    if c in hotel.columns
]

X = hotel.drop(columns=drop_cols)
y = hotel[target]

num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


def build_pipeline():
    return Pipeline([
        ("prep", clone(preprocessor)),
        ("svm", SVC(random_state=42)),
    ])


def evaluate(name, model, fit_seconds):
    print(f"\n=== {name} ===", flush=True)
    predictions = model.predict(X_test)
    scores = model.decision_function(X_test)
    print(f"Test Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Test Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Test Recall   : {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Test F1       : {f1_score(y_test, predictions):.4f}")
    print(f"Test ROC-AUC  : {roc_auc_score(y_test, scores):.4f}")
    print(f"Fit time      : {fit_seconds:.2f} s")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))


if __name__ == "__main__":
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}", flush=True)

    # 1. Train and save Baseline SVM
    baseline = build_pipeline()
    start = perf_counter()
    baseline.fit(X_train, y_train)
    evaluate("SVM Baseline", baseline, perf_counter() - start)

    baseline_path = ARTIFACT_DIR / "hotel_cancellation_svm_baseline.joblib"
    joblib.dump(baseline, baseline_path)
    print(f"Saved baseline model to: {baseline_path}")

    # 2. Tune and save Tuned SVM
    search = GridSearchCV(
        build_pipeline(),
        {"svm__C": [1.0, 4.0, 10.0]},
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=1,
        verbose=2,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV F1: {search.best_score_:.4f}")
    evaluate("SVM Tuned", search.best_estimator_, search.refit_time_)

    tuned_path = ARTIFACT_DIR / "hotel_cancellation_svm_tuned.joblib"
    joblib.dump(search.best_estimator_, tuned_path)
    print(f"Saved tuned model to: {tuned_path}")