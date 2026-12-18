import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.utils.comparison_logger import upsert_model_comparison

DATA_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
RANDOM_STATE = 42
TARGET = "IsCanceled"

EXCLUDED_FEATURES = [
    TARGET,
    "ReservationStatus", 
    "ReservationStatusDate", 
    "AssignedRoomType", #mmkn tzhr b3d el 7gz
    "BookingChanges", # nfs el fekra
    "DaysInWaitingList", 
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

MONTH_NUMBERS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

FREQUENCY_COLUMNS = ["Country", "Agent", "Company"]


def build_features(hotel):
    X = hotel.drop(columns=EXCLUDED_FEATURES).copy()

    categorical_columns = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for column in categorical_columns:
        values = X[column].astype("string").str.strip()
        values = values.mask(values.isin(["NULL", "nan", "None", ""]))
        X[column] = values.astype(object).where(values.notna(), np.nan)

    X["ArrivalMonthNum"] = X.pop("ArrivalDateMonth").map(MONTH_NUMBERS)
    X["TotalNights"] = X["StaysInWeekendNights"] + X["StaysInWeekNights"]
    X["TotalGuests"] = X["Adults"] + X["Children"].fillna(0) + X["Babies"]

    X["HasAgent"] = X["Agent"].notna().astype(int)
    X["HasCompany"] = X["Company"].notna().astype(int)

    previous_bookings = (
        X["PreviousCancellations"] + X["PreviousBookingsNotCanceled"]
    )
    X["PrevCancelRatio"] = (
        X["PreviousCancellations"] / previous_bookings.replace(0, np.nan)
    ).fillna(0)

    X["TotalEstRevenue"] = X["ADR"] * X["TotalNights"]
    X["LeadTimePerNight"] = X["LeadTime"] / (X["TotalNights"] + 1)

    return X


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.counts_ = {column: X[column].value_counts() for column in FREQUENCY_COLUMNS}
        return self

    def transform(self, X):
        transformed = X.copy()
        for column, counts in self.counts_.items():
            transformed[f"{column}_Freq"] = X[column].map(counts).fillna(0)
        return transformed


def build_pipeline(X_train):
    categorical_columns = X_train.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    numeric_columns = [
        column for column in X_train.columns if column not in categorical_columns
    ]

    numeric_columns.extend(f"{column}_Freq" for column in FREQUENCY_COLUMNS)

    categorical_indices = list(
        range(len(numeric_columns), len(numeric_columns) + len(categorical_columns))
    )

    preprocessor = ColumnTransformer([
        ("num", "passthrough", numeric_columns),
        (
            "cat",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
                encoded_missing_value=np.nan,
                max_categories=250,
            ),
            categorical_columns,
        ),
    ])

    classifier = HistGradientBoostingClassifier(
        categorical_features=categorical_indices,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("frequency", FrequencyEncoder()),
        ("prep", preprocessor),
        ("clf", classifier),
    ])


def evaluate(name, version, model, X_test, y_test, fit_seconds):
    print(f"\n=== {name} ===", flush=True)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, zero_division=0)
    rec = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"Test Accuracy : {acc:.4f}")
    print(f"Test Precision: {prec:.4f}")
    print(f"Test Recall   : {rec:.4f}")
    print(f"Test F1       : {f1:.4f}")
    print(f"Test ROC-AUC  : {roc_auc:.4f}")
    print(f"Fit time      : {fit_seconds:.2f} s")

    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(cm)

    print("\nClassification report:")
    print(classification_report(y_test, predictions, digits=4, zero_division=0))

    upsert_model_comparison({
        "task": "Classification",
        "model": "HistGradientBoosting",
        "version": version,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    })


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    hotel = pd.read_pickle(DATA_PATH)
    X = build_features(hotel)
    y = hotel[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Input features after frequency encoding: {X_train.shape[1] + len(FREQUENCY_COLUMNS)}")

    baseline = build_pipeline(X_train)
    start = perf_counter()
    baseline.fit(X_train, y_train)
    evaluate( #name, version, model, X_test, y_test, fit_seconds)
        "HistGradientBoosting Baseline",
        "Baseline",
        baseline,
        X_test,
        y_test,
        perf_counter() - start,
    )

    search = GridSearchCV(
        build_pipeline(X_train),
        {
            "clf__learning_rate": [0.03, 0.1],
            "clf__max_leaf_nodes": [31, 127],
            "clf__min_samples_leaf": [10, 20],
            "clf__max_iter": [500],
            "clf__l2_regularization": [0.5],
        },
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1,
        verbose=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV F1: {search.best_score_:.4f}")
    evaluate(
        "HistGradientBoosting Tuned",
        "Tuned",
        search.best_estimator_,
        X_test,
        y_test,
        search.refit_time_,
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, ARTIFACT_DIR / "hotel_cancellation_histgradientboosting_baseline.joblib")
    joblib.dump(search.best_estimator_, ARTIFACT_DIR / "hotel_cancellation_histgradientboosting_tuned.joblib")
    print("\nLogged metrics to outputs/model_comparison.csv and saved artifacts.")


if __name__ == "__main__":
    main()
