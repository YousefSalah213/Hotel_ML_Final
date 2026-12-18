import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "random_forest_regression"
CLEAN_PATH = Path(__file__).resolve().parents[2] / "datasets" / "hotel_booking" / "H2_clean.pkl"
RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER = 20
MIN_CATEGORY_FREQUENCY = 30
ADR_MIN, ADR_MAX = 0.0, 1000.0

# Prediction point: the moment the reservation is created.
EXCLUDED_COLUMNS = [
    "ADR",                                          # target
    "IsCanceled",                                   # future outcome
    "ReservationStatus", "ReservationStatusDate",   # future outcome
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList",   # known only later
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",        # may change later
]

SEARCH_SPACE = {
    "regressor__n_estimators": [200, 300],
    "regressor__max_depth": [None, 20, 30],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__max_features": ["sqrt", 0.2, 0.33, 0.5],
}

SCORING = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error",
           "r2": "r2"}


def load_data():
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"Run DataPreprocessing.py first. Expected: {CLEAN_PATH}")
    hotel = pd.read_pickle(CLEAN_PATH)
    hotel = hotel[hotel["ADR"].between(ADR_MIN, ADR_MAX)].reset_index(drop=True)
    X = hotel.drop(columns=EXCLUDED_COLUMNS)

    for column in X.select_dtypes(exclude=["number", "bool"]).columns:
        X[column] = X[column].str.strip()
    return X, hotel["ADR"].astype(float)


def make_pipeline(model):
    """Trees are invariant to monotonic transforms, so no scaling or log step."""
    numeric = make_column_selector(dtype_include=["number", "bool"])
    categorical = make_column_selector(dtype_exclude=["number", "bool"])
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                      min_frequency=MIN_CATEGORY_FREQUENCY,
                                      sparse_output=False)),
        ]), categorical),
    ])
    return Pipeline([("preprocessor", preprocessor), ("regressor", model)])


def metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}


def evaluate(name, pipeline, X_train, y_train, X_test, y_test, cv):
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=SCORING,
                            return_train_score=True)
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    test = metrics(y_test, pipeline.predict(X_test))
    train = metrics(y_train, pipeline.predict(X_train))
    row = {
        "model": name,
        "cv_MAE": -scores["test_mae"].mean(), "cv_MAE_std": scores["test_mae"].std(),
        "cv_RMSE": -scores["test_rmse"].mean(), "cv_RMSE_std": scores["test_rmse"].std(),
        "cv_R2": scores["test_r2"].mean(), "cv_R2_std": scores["test_r2"].std(),
        "test_MAE": test["MAE"], "test_RMSE": test["RMSE"], "test_R2": test["R2"],
        "train_RMSE": train["RMSE"], "train_R2": train["R2"],
        "fit_seconds": fit_seconds,
    }
    print(f"\n{name} Cross-Validation Results ({CV_FOLDS}-Fold):")
    print(f"MAE:  {row['cv_MAE']:.4f} +/- {row['cv_MAE_std']:.4f}")
    print(f"RMSE: {row['cv_RMSE']:.4f} +/- {row['cv_RMSE_std']:.4f}")
    print(f"R²:   {row['cv_R2']:.4f} +/- {row['cv_R2_std']:.4f}")
    print(f"\n{name} Test-Set Evaluation:")
    print(f"Test MAE:  {row['test_MAE']:.4f}")
    print(f"Test RMSE: {row['test_RMSE']:.4f}")
    print(f"Test R²:   {row['test_R2']:.4f}")
    print(f"Train R²:  {row['train_R2']:.4f} | Fit time: {fit_seconds:.1f} s", flush=True)
    return row


def banner(title):
    print("\n" + "=" * 50 + f"\n{title}\n" + "=" * 50, flush=True)


def main():
    print("Loading the cleaned dataset...")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE)
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print("ADR feature dimensions:", X.shape)
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape, flush=True)

    rows = []
    dummy = make_pipeline(DummyRegressor(strategy="mean"))
    rows.append(evaluate("Mean predictor (reference)", dummy, X_train, y_train, X_test, y_test, cv))

    banner("BASELINE (UNTUNED) RANDOM FOREST REGRESSOR")
    baseline = make_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))
    rows.append(evaluate("Baseline", baseline, X_train, y_train, X_test, y_test, cv))
    joblib.dump(baseline, ARTIFACT_DIR / "hotel_adr_random_forest_baseline.joblib", compress=3)

    banner("HYPERPARAMETER-TUNED RANDOM FOREST REGRESSOR")
    print("Running Randomized Search for Hyperparameter Tuning...", flush=True)
    # Tuning sees the training set only; the test set is not touched here.
    search = RandomizedSearchCV(
        make_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
        SEARCH_SPACE, n_iter=N_ITER, cv=cv, scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE, n_jobs=-1, verbose=2, refit=False)
    start = time.perf_counter()
    search.fit(X_train, y_train)
    search_seconds = time.perf_counter() - start

    table = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    table.to_csv(OUTPUT_DIR / "tuning_results.csv", index=False)
    print("\nBest Hyperparameters Found:")
    for param, value in search.best_params_.items():
        print(f"  {param}: {value}")

    tuned = make_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))
    tuned.set_params(**search.best_params_)
    rows.append(evaluate("Tuned", tuned, X_train, y_train, X_test, y_test, cv))
    joblib.dump(tuned, ARTIFACT_DIR / "hotel_adr_random_forest_tuned.joblib", compress=3)

    banner("Saved models successfully:\n"
           f"  - Baseline: {ARTIFACT_DIR / 'hotel_adr_random_forest_baseline.joblib'}\n"
           f"  - Tuned:    {ARTIFACT_DIR / 'hotel_adr_random_forest_tuned.joblib'}")

#    for row in rows[1:]:
#        row["model"] = f"Random Forest {row['model'].lower()}"
#    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "results.csv", index=False)
#    (OUTPUT_DIR / "best_config.json").write_text(json.dumps({
#        "best_params": search.best_params_, "search_space": SEARCH_SPACE,
#        "n_iter": N_ITER, "cv_folds": CV_FOLDS, "optimization_metric": "RMSE",
#        "best_cv_RMSE": -search.best_score_, "search_seconds": search_seconds,
#    }, indent=2))

    # Figures: predicted vs actual, and permutation importance per source column.
    prediction = tuned.predict(X_test)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, prediction, s=4, alpha=0.25)
    limit = max(y_test.max(), prediction.max())
    plt.plot([0, limit], [0, limit], "k--", linewidth=1)
    plt.xlabel("Actual ADR"); plt.ylabel("Predicted ADR")
    plt.title("Tuned Random Forest: test set")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "predicted_vs_actual.png", dpi=150); plt.close()

    # Computed for explanation only; it does not influence any modelling choice.
    sample = X_test.sample(min(3000, len(X_test)), random_state=RANDOM_STATE)
    importance = permutation_importance(
        tuned, sample, y_test.loc[sample.index], n_repeats=3,
        random_state=RANDOM_STATE, scoring="neg_root_mean_squared_error")
    series = pd.Series(importance.importances_mean, index=X.columns).sort_values()
    series.sort_values(ascending=False).to_csv(OUTPUT_DIR / "feature_importance.csv",
                                               header=["rmse_increase"])
    series.tail(12).plot(kind="barh", figsize=(8, 5))
    plt.xlabel("Increase in RMSE when the column is shuffled")
    plt.title("Permutation importance (test sample)")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150); plt.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
