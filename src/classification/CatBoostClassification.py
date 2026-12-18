"""
Run src/data/DataPreprocessing.py first.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))
from src.utils.comparison_logger import upsert_model_comparison

# ============================================================
# CATBOOST PREPROCESSING
# ============================================================

CATEGORICAL_COLS = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "DepositType", "Agent",
    "Company", "CustomerType",
]


class CatBoostPreparer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.feature_names_ = list(X.columns)
        return self

    def transform(self, X):
        X = X[self.feature_names_].copy()
        for col in (c for c in CATEGORICAL_COLS if c in X.columns):
            values = X[col].astype("object")
            # H2.csv pads text with spaces; missing IDs appear as "NULL".
            X[col] = values.where(values.notna(), "NULL").astype(str).str.strip()
        return X


# ============================================================
# MODEL TRAINING AND EVALUATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
CLEAN_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "catboost_classification"
RANDOM_STATE = 42
DROPPED = [
    "ReservationStatus", "ReservationStatusDate",  # direct leakage
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",  # post-booking
]
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]


def make_pipeline(**params):
    model = CatBoostClassifier(
        cat_features=tuple(CATEGORICAL_COLS), random_seed=RANDOM_STATE, verbose=0,
        allow_writing_files=False, **params,
    )
    return Pipeline([("preprocessor", CatBoostPreparer()), ("classifier", model)])


def metrics(model, X, y):
    pred = model.predict(X).astype(int)
    prob = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    hotel = pd.read_pickle(CLEAN_PATH)
    y = hotel["IsCanceled"]
    X = hotel.drop(columns=["IsCanceled"] + DROPPED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {"train_rows": len(X_train), "test_rows": len(X_test),
               "features": list(X.columns)}

    # 1. Baseline
    baseline = make_pipeline(auto_class_weights="Balanced")
    scores = cross_validate(baseline, X_train, y_train, cv=cv, scoring=SCORING,
                            error_score="raise")
    start = time.time()
    baseline.fit(X_train, y_train)
    results["baseline"] = {
        "cv": {m: [scores[f"test_{m}"].mean(), scores[f"test_{m}"].std()] for m in SCORING},
        "test": metrics(baseline, X_test, y_test),
        "train": metrics(baseline, X_train, y_train),
        "fit_seconds": time.time() - start,
    }
    print("Baseline:", json.dumps(results["baseline"]), flush=True)

    # 2. Tuning on the training set only.
    space = {
        "classifier__iterations": [500, 1000, 1500],
        "classifier__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "classifier__depth": [4, 6, 8],
        "classifier__l2_leaf_reg": [1, 3, 5, 10],
        "classifier__auto_class_weights": ["Balanced", "SqrtBalanced", "None"],
    }
    search = RandomizedSearchCV(
        make_pipeline(), space, n_iter=15, scoring=SCORING, refit="f1", cv=cv,
        random_state=RANDOM_STATE, verbose=2, error_score="raise",
    )
    start = time.time()
    search.fit(X_train, y_train)
    search_seconds = time.time() - start
    tuned, i = search.best_estimator_, search.best_index_
    results["tuned"] = {
        "best_params": search.best_params_,
        "cv": {m: [search.cv_results_[f"mean_test_{m}"][i],
                   search.cv_results_[f"std_test_{m}"][i]] for m in SCORING},
        "test": metrics(tuned, X_test, y_test),
        "train": metrics(tuned, X_train, y_train),
        "fit_seconds": search.refit_time_,
        "search_seconds": search_seconds,
    }
    print("Tuned:", json.dumps(results["tuned"]), flush=True)
    pd.DataFrame(search.cv_results_).to_csv(OUTPUT_DIR / "search_results.csv", index=False)
    joblib.dump(baseline, ARTIFACT_DIR / "hotel_cancellation_catboost_baseline.joblib")
    joblib.dump(tuned, ARTIFACT_DIR / "hotel_cancellation_catboost_tuned.joblib")

    for stage_key, version_label in [("baseline", "Baseline"), ("tuned", "Tuned")]:
        t = results[stage_key]["test"]
        cm = t["confusion_matrix"]
        upsert_model_comparison({
            "task": "Classification",
            "model": "CatBoost",
            "version": version_label,
            "Accuracy": t["accuracy"],
            "Precision": t["precision"],
            "Recall": t["recall"],
            "F1": t["f1"],
            "ROC_AUC": t["roc_auc"],
            "tn": int(cm[0][0]),
            "fp": int(cm[0][1]),
            "fn": int(cm[1][0]),
            "tp": int(cm[1][1]),
        })

    # 3. Figures
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ConfusionMatrixDisplay.from_estimator(tuned, X_test, y_test, ax=axes[0], colorbar=False)
    for name, model in [("Baseline", baseline), ("Tuned", tuned)]:
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[1], name=name)
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=axes[2], name=name)
    for axis, title in zip(axes, ["Tuned confusion matrix", "ROC curve", "Precision-recall curve"]):
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "evaluation.png", dpi=150)
    importance = pd.Series(
        tuned.named_steps["classifier"].get_feature_importance(), index=X.columns
    ).sort_values()
    importance.plot(kind="barh", figsize=(8, 6), title="Tuned CatBoost feature importance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    results["feature_importance"] = importance.sort_values(ascending=False).to_dict()

    # 4. Robustness checks with the chosen settings
    checks = {}
    for col in ["Country", "DepositType", "ADR"]:
        model = clone(tuned).set_params(classifier__cat_features=tuple(
            c for c in CATEGORICAL_COLS if c != col))
        model.fit(X_train.drop(columns=col), y_train)
        checks[f"without_{col}"] = metrics(model, X_test.drop(columns=col), y_test)

    arrival = pd.to_datetime(
        hotel["ArrivalDateYear"].astype(str) + "-" + hotel["ArrivalDateMonth"].str.strip()
        + "-" + hotel["ArrivalDateDayOfMonth"].astype(str), format="%Y-%B-%d")
    cutoff = arrival.quantile(0.8)
    early, late = arrival <= cutoff, arrival > cutoff
    model = clone(tuned).fit(X[early], y[early])
    checks["time_split"] = metrics(model, X[late], y[late])
    checks["time_split"].update(cutoff=str(cutoff.date()), cancel_rate=float(y[late].mean()))

    train_keys = set(pd.util.hash_pandas_object(X_train, index=False))
    twin = pd.util.hash_pandas_object(X_test, index=False).isin(train_keys)
    checks["test_without_train_twins"] = metrics(tuned, X_test[~twin], y_test[~twin])
    checks["twin_share"] = float(twin.mean())
    results["checks"] = checks
    (OUTPUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print("Checks:", json.dumps(checks))
    print("DONE")


if __name__ == "__main__":
    # Use an importable module name so saved pipelines can reload the transformer.
    sys.path.insert(0, str(PROJECT_DIR))
    from src.classification.CatBoostClassification import main as train

    train()
