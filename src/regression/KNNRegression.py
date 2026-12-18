
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import the comparison logger
from src.utils.comparison_logger import upsert_model_comparison


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
RANDOM_STATE = 42

EXCLUDED_FEATURES = [
    "ADR",
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "Company",
    "Agent",
    "Country",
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


def print_results(name, y_test, predictions, version):
    """Calculate, print, and log KNN regression metrics."""

    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"\n=== {name} Regression Results ===")
    print(f"Test MAE : {mae:.4f}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test R2  : {r2:.4f}")

    # Save the results in the shared model comparison CSV
    upsert_model_comparison({
        "task": "Regression",
        "model": "KNN",
        "version": version,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    })

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the same cleaned rows used by the shared regression benchmark.
    hotel = pd.read_pickle(DATA_PATH)
    hotel = hotel.loc[hotel["ADR"].between(0.0, 1000.0)].reset_index(drop=True)

    y = hotel["ADR"].astype(float)
    X = hotel.drop(columns=EXCLUDED_FEATURES)

    # Trim categorical strings while preserving missing values.
    for column in X.select_dtypes(include=["object", "string", "category"]).columns:
        X[column] = X[column].astype("string").str.strip().astype(object)
        X[column] = X[column].where(X[column].notna(), float("nan"))

    # Keep the feature engineering used by the original KNN experiment.
    X["ArrivalMonthNum"] = X.pop("ArrivalDateMonth").map(MONTH_NUMBERS).fillna(0)
    X["TotalNights"] = X["StaysInWeekendNights"] + X["StaysInWeekNights"]
    X["TotalGuests"] = (
        X["Adults"]
        + pd.to_numeric(X["Children"], errors="coerce").fillna(0)
        + X["Babies"]
    )

    # Reproduce the holdout split used by LightGBM and XGBoost.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    print(
        f"Training rows: {len(X_train)} | Test rows: {len(X_test)}",
        flush=True,
    )

    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    categorical_columns = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Fit preprocessing separately inside each CV fold.
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns,
        ),
    ])

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("knn", KNeighborsRegressor(n_jobs=-1)),
    ])

    # 1. Train and save Baseline KNN
    baseline = clone(pipeline)
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    print_results(
        "Untuned KNN",
        y_test,
        baseline_predictions,
        "Baseline",
    )

    baseline_path = ARTIFACT_DIR / "hotel_adr_knn_baseline.joblib"
    joblib.dump(baseline, baseline_path)
    print(f"Saved baseline model to: {baseline_path}")

    # 2. Search only the training set and select by mean CV R2.
    parameter_space = {
        "knn__n_neighbors": [5, 9, 11, 15, 21],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=6,
        scoring="r2",
        cv=3,
        n_jobs=1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=1,
    )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    tuned_predictions = best_model.predict(X_test)

    print_results(
        "Tuned KNN",
        y_test,
        tuned_predictions,
        "Tuned",
    )

    print(f"Best Parameters: {search.best_params_}")
    print(f"Best CV R2: {search.best_score_:.4f}")

    # 3. Save Tuned KNN
    tuned_path = ARTIFACT_DIR / "hotel_adr_knn_tuned.joblib"
    joblib.dump(best_model, tuned_path)
    print(f"Saved tuned model to: {tuned_path}")


if __name__ == "__main__":
    main()
