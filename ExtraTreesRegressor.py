from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
CLEAN_PATH = Path(__file__).resolve().parents[2] / "datasets" / "hotel_booking" / "H2_clean.pkl"

RANDOM_STATE = 42
CV_FOLDS = 5
MIN_CATEGORY_FREQUENCY = 30
ADR_MIN = 0.0
ADR_MAX = 1000.0


# 1. LOAD AND PREPARE DATA

print("Loading cleaned dataset...")


hotel = pd.read_pickle(CLEAN_PATH)

rows_before = len(hotel)
hotel = hotel[hotel["ADR"].between(ADR_MIN, ADR_MAX)].reset_index(drop=True)

print("Rows removed:", rows_before - len(hotel))

target = "ADR"

excluded_columns = [
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests"
]

X = hotel.drop(columns=[target] + [
    col for col in excluded_columns if col in hotel.columns
])

y = hotel[target].astype(float)

print("Features:", X.shape)
print("Target:", y.shape)


# 2. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()

categorical_cols = [
    col for col in X.columns if col not in numeric_cols
]


# 3. PREPROCESSING

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("encoder", OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=MIN_CATEGORY_FREQUENCY,
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])


# 4. CROSS-VALIDATION

cv = KFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}


def print_cv_results(scores):
    print(f"MAE:  {-scores['test_mae'].mean():.4f}")
    print(f"RMSE: {-scores['test_rmse'].mean():.4f}")
    print(f"R²:   {scores['test_r2'].mean():.4f}")


def print_test_results(y_true, y_pred):
    print(f"Test MAE:  {mean_absolute_error(y_true, y_pred):.4f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_true, y_pred)):.4f}")
    print(f"Test R²:   {r2_score(y_true, y_pred):.4f}")


# 5. BASELINE EXTRA TREES

print("\n" + "=" * 45)
print("BASELINE EXTRA TREES")
print("=" * 45)

baseline_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", ExtraTreesRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

baseline_scores = cross_validate(
    baseline_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)

print("\nCross-Validation Results:")
print_cv_results(baseline_scores)

baseline_pipeline.fit(X_train, y_train)
baseline_pred = baseline_pipeline.predict(X_test)

print("\nTest Results:")
print_test_results(y_test, baseline_pred)


# 6. TUNED EXTRA TREES

print("\n" + "=" * 45)
print("TUNED EXTRA TREES")
print("=" * 45)

tuning_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", ExtraTreesRegressor(
        random_state=RANDOM_STATE,
        n_jobs=1
    ))
])

param_distributions = {
    "regressor__n_estimators": [50, 100],
    "regressor__max_depth": [None, 20],
    "regressor__min_samples_split": [2, 5],
    "regressor__min_samples_leaf": [1, 2],
    "regressor__max_features": [0.7, 1.0]
}

random_search = RandomizedSearchCV(
    tuning_pipeline,
    param_distributions=param_distributions,
    n_iter=5,
    scoring="r2",
    cv=3,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=0
)

print("\nSearching for best parameters...")
random_search.fit(X_train, y_train)

best_pipeline = random_search.best_estimator_

print("\nBest Parameters:")
for param, value in random_search.best_params_.items():
    print(f"{param}: {value}")

tuned_scores = cross_validate(
    best_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)

print("\nCross-Validation Results:")
print_cv_results(tuned_scores)

tuned_pred = best_pipeline.predict(X_test)

print("\nTest Results:")
print_test_results(y_test, tuned_pred)


# 7. SAVE MODELS

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(baseline_pipeline,ARTIFACT_DIR / "hotel_adr_extra_trees_baseline.joblib")
joblib.dump(best_pipeline,ARTIFACT_DIR / "hotel_adr_extra_trees_tuned.joblib")

print("\nBoth Extra Trees models saved successfully.")
