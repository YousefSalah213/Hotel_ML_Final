from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

TARGET = "ADR"
RANDOM_STATE = 42

EXCLUDED_FEATURES = [
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

SKEWED_FEATURES = [
    "LeadTime",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]

CV_METRICS = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

PARAMETER_SPACE = {
    "regressor__n_estimators": [100, 200, 300, 500],
    "regressor__learning_rate": [0.02, 0.05, 0.10],
    "regressor__num_leaves": [15, 31, 63],
    "regressor__max_depth": [5, 8, -1],
    "regressor__min_child_samples": [20, 50, 100],
    "regressor__subsample": [0.8, 1.0],
    "regressor__colsample_bytree": [0.8, 1.0],
    "regressor__reg_alpha": [0.0, 0.1, 1.0],
    "regressor__reg_lambda": [0.0, 0.1, 1.0],
}


def build_pipeline(features):
    numeric_columns = features.select_dtypes(include=["number", "bool"]).columns
    categorical_columns = [column for column in features if column not in numeric_columns]
    skewed_columns = [column for column in SKEWED_FEATURES if column in numeric_columns]
    other_numeric_columns = [
        column for column in numeric_columns if column not in skewed_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    skewed_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=30,
            sparse_output=False,
        )),
    ])

    preprocess = ColumnTransformer([
        ("numeric", numeric_pipeline, other_numeric_columns),
        ("skewed", skewed_pipeline, skewed_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])

    regressor = LGBMRegressor(
        objective="regression",
        random_state=RANDOM_STATE,
        n_jobs=2,
    )

    return Pipeline([
        ("preprocessor", preprocess),
        ("regressor", regressor),
    ])


def print_test_results(name, pipeline, X_test, y_test):
    predictions = pipeline.predict(X_test)

    print(f"\n{name} — held-out test results")
    print(f"MAE:  {mean_absolute_error(y_test, predictions):.4f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.4f}")
    print(f"R²:   {r2_score(y_test, predictions):.4f}")


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    hotel = pd.read_pickle(DATA_PATH)

    # Match the target range and row order used by XGBoostRegression.py.
    hotel = hotel.loc[hotel[TARGET].between(0.0, 1000.0)].reset_index(drop=True)

    X = hotel.drop(columns=[TARGET, *EXCLUDED_FEATURES])
    y = hotel[TARGET].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")

    baseline = build_pipeline(X_train)
    baseline_cv = cross_validate(
        baseline,
        X_train,
        y_train,
        cv=cv,
        scoring=CV_METRICS,
        n_jobs=1,
        error_score="raise",
    )

    print("\nBaseline — training-set cross-validation")
    for metric, label in (("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²")):
        scores = baseline_cv[f"test_{metric}"]
        mean_score = scores.mean() if metric == "r2" else -scores.mean()
        print(f"{label}: {mean_score:.4f} ± {scores.std():.4f}")

    start = perf_counter()
    baseline.fit(X_train, y_train)
    baseline_fit_time = perf_counter() - start

    tuning_pipeline = build_pipeline(X_train)
    # LightGBM only uses row subsampling when subsample_freq is positive.
    tuning_pipeline.set_params(regressor__subsample_freq=1)

    search = RandomizedSearchCV(
        estimator=tuning_pipeline,
        param_distributions=PARAMETER_SPACE,
        n_iter=10,
        scoring=CV_METRICS,
        refit="r2",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        error_score="raise",
    )

    start = perf_counter()
    search.fit(X_train, y_train)
    search_time = perf_counter() - start

    print("\nTuned LightGBM — best parameters")
    for parameter, value in search.best_params_.items():
        print(f"{parameter.removeprefix('regressor__')} = {value}")

    results = search.cv_results_
    best_index = search.best_index_
    print(f"Selected CV MAE:  {-results['mean_test_mae'][best_index]:.4f}")
    print(f"Selected CV RMSE: {-results['mean_test_rmse'][best_index]:.4f}")
    print(f"Selected CV R²:   {search.best_score_:.4f}")

    print(f"\nBaseline full-training fit: {baseline_fit_time:.2f} s")
    print(f"Tuned full-training refit:  {search.refit_time_:.2f} s")
    print(f"Total tuning time:          {search_time:.2f} s")

    tuned = search.best_estimator_
    print_test_results("Baseline LightGBM", baseline, X_test, y_test)
    print_test_results("Tuned LightGBM", tuned, X_test, y_test)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_path = ARTIFACT_DIR / "hotel_adr_lightgbm_baseline.joblib"
    tuned_path = ARTIFACT_DIR / "hotel_adr_lightgbm_tuned.joblib"

    joblib.dump(baseline, baseline_path)
    joblib.dump(tuned, tuned_path)
    print(f"\nSaved baseline pipeline to {baseline_path}")
    print(f"Saved tuned pipeline to {tuned_path}")


if __name__ == "__main__":
    main()