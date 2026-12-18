from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
RANDOM_STATE = 42

TARGET = "ADR"
EXCLUDED_FEATURES = [
    TARGET,
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]


def build_pipeline(X_train, regressor):
    numeric_columns = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_columns = [
        column for column in X_train.columns if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ])

    return Pipeline([
        ("prep", preprocessor),
        ("svr", regressor),
    ])


def evaluate(name, pipeline, X_test, y_test, fit_seconds):
    print(f"\n=== {name} ===", flush=True)

    predictions = pipeline.predict(X_test)

    print(f"Test MAE : {mean_absolute_error(y_test, predictions):.4f}")
    print(f"Test RMSE: {root_mean_squared_error(y_test, predictions):.4f}")
    print(f"Test R2  : {r2_score(y_test, predictions):.4f}")
    print(f"Fit time : {fit_seconds:.2f} s")


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    # Match the filtered rows and row order of the shared regression benchmark.
    hotel = pd.read_pickle(DATA_PATH)
    hotel = hotel.loc[hotel[TARGET].between(0.0, 1000.0)].reset_index(drop=True)

    X = hotel.drop(columns=EXCLUDED_FEATURES)
    y = hotel[TARGET].astype(float)

    # Use the same holdout split for both SVR configurations.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}", flush=True)
    print(f"Input features: {X_train.shape[1]}", flush=True)

    baseline = build_pipeline(X_train, SVR())
    start = perf_counter()
    baseline.fit(X_train, y_train)
    evaluate("SVR Baseline", baseline, X_test, y_test, perf_counter() - start)

    search = GridSearchCV(
        build_pipeline(X_train, SVR()),
        {"svr__C": [1.0, 10.0], "svr__epsilon": [0.1, 0.5]},
        scoring="r2",
        cv=KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1,
        verbose=2,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV R2: {search.best_score_:.4f}")
    evaluate("SVR Tuned", search.best_estimator_, X_test, y_test, search.refit_time_)


if __name__ == "__main__":
    main()