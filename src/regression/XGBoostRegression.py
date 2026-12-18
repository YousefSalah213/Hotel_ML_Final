from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
CLEAN_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
RANDOM_STATE = 42
CV_FOLDS = 5
MIN_CATEGORY_FREQUENCY = 30
ADR_MIN = 0.0
ADR_MAX = 1000.0

# ============================================================
# 1. LOAD THE CLEANED DATA AND PREPARE IT FOR ADR REGRESSION
# ============================================================

print("Loading the cleaned dataset...")

if not CLEAN_PATH.exists():
    raise FileNotFoundError(
        "Cleaned dataset is missing. Run python src/data/DataPreprocessing.py first. "
        f"Expected: {CLEAN_PATH}"
    )

hotel = pd.read_pickle(CLEAN_PATH)

# H2 contains an implausible ADR of 5400. A single value like this distorts
# the cross-validation RMSE/R2 of whichever fold contains it.
rows_before = len(hotel)
hotel = hotel[hotel["ADR"].between(ADR_MIN, ADR_MAX)].reset_index(drop=True)
print("Rows removed for ADR outside", (ADR_MIN, ADR_MAX), ":", rows_before - len(hotel))

ADR_TARGET = "ADR"
LEAKAGE_COLUMNS = ["ReservationStatus", "ReservationStatusDate"]
POST_BOOKING_OR_UNCERTAIN_COLUMNS = [
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]
SKEWED_COLUMNS = ["LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled"]

# These columns should not be used to predict ADR
# at the time a reservation is created.
ADR_EXCLUDED_COLUMNS = (
    ["IsCanceled"]
    + LEAKAGE_COLUMNS
    + POST_BOOKING_OR_UNCERTAIN_COLUMNS
)

# Keep ADR as the target, not as an input feature.
adr_drop_columns = list(
    dict.fromkeys(
        [ADR_TARGET]
        + [
            column
            for column in ADR_EXCLUDED_COLUMNS
            if column in hotel.columns
        ]
    )
)

X_adr = hotel.drop(columns=adr_drop_columns)
y_adr = hotel[ADR_TARGET].astype(float)

print("ADR feature dimensions:", X_adr.shape)
print("ADR target dimensions:", y_adr.shape)

# Split the data. Do not use stratify for regression.
X_train, X_test, y_train, y_test = train_test_split(
    X_adr,
    y_adr,
    test_size=0.20,
    random_state=RANDOM_STATE
)

# Identify numerical and categorical features.
adr_numeric_cols = X_adr.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

adr_categorical_cols = [
    column
    for column in X_adr.columns
    if column not in adr_numeric_cols
]

adr_skewed_cols = [
    column
    for column in SKEWED_COLUMNS
    if column in adr_numeric_cols
]

adr_plain_numeric_cols = [
    column
    for column in adr_numeric_cols
    if column not in adr_skewed_cols
]

# Numerical preprocessing.
adr_numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# Log transformation for skewed numerical features.
adr_skewed_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        (
            "log",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        ("scaler", StandardScaler())
    ]
)

# Categorical preprocessing.
adr_categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="missing"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=MIN_CATEGORY_FREQUENCY,
                sparse_output=False
            )
        )
    ]
)

# Combine the preprocessing steps.
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            adr_numeric_pipeline,
            adr_plain_numeric_cols
        ),
        (
            "num_skewed",
            adr_skewed_pipeline,
            adr_skewed_cols
        ),
        (
            "cat",
            adr_categorical_pipeline,
            adr_categorical_cols
        )
    ],
    remainder="drop"
)

print("Data prepared successfully.")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# Set up cross-validation strategy
cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

# ============================================================
# 2. UNTUNED (BASELINE) XGBOOST MODEL
# ============================================================
print("\n" + "="*50)
print("BASELINE (UNTUNED) XGBOOST REGRESSOR")
print("="*50)

baseline_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1))
])

# Cross-Validation Evaluation
cv_scores_base = cross_validate(baseline_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

print(f"\nBaseline Cross-Validation Results ({CV_FOLDS}-Fold):")
print(f"MAE:  {-cv_scores_base['test_mae'].mean():.4f} +/- {cv_scores_base['test_mae'].std():.4f}")
print(f"RMSE: {-cv_scores_base['test_rmse'].mean():.4f} +/- {cv_scores_base['test_rmse'].std():.4f}")
print(f"R²:   {cv_scores_base['test_r2'].mean():.4f} +/- {cv_scores_base['test_r2'].std():.4f}")

# Fit baseline on full training set and evaluate on test set
baseline_pipeline.fit(X_train, y_train)
y_pred_base = baseline_pipeline.predict(X_test)

base_mae = mean_absolute_error(y_test, y_pred_base)
base_rmse = np.sqrt(mean_squared_error(y_test, y_pred_base))
base_r2 = r2_score(y_test, y_pred_base)

print("\nBaseline Test-Set Evaluation:")
print(f"Test MAE:  {base_mae:.4f}")
print(f"Test RMSE: {base_rmse:.4f}")
print(f"Test R²:   {base_r2:.4f}")


# ============================================================
# 3. HYPERPARAMETER-TUNED XGBOOST MODEL
# ============================================================
print("\n" + "="*50)
print("HYPERPARAMETER-TUNED XGBOOST REGRESSOR")
print("="*50)

# Define the model pipeline to tune
tuning_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1))
])

# Define the hyperparameter search space
param_distributions = {
    "regressor__n_estimators": [100, 200, 300],
    "regressor__max_depth": [3, 5, 7, 9],
    "regressor__learning_rate": [0.01, 0.05, 0.1, 0.2],
    "regressor__subsample": [0.7, 0.85, 1.0],
    "regressor__colsample_bytree": [0.7, 0.85, 1.0],
}

# Use RandomizedSearchCV for efficient hyperparameter optimization[cite: 7]
print("\nRunning Randomized Search for Hyperparameter Tuning...")
random_search = RandomizedSearchCV(
    estimator=tuning_pipeline,
    param_distributions=param_distributions,
    n_iter=10,  # Number of parameter settings sampled
    scoring="r2",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1
)

random_search.fit(X_train, y_train)

print("\nBest Hyperparameters Found:")
for param, value in random_search.best_params_.items():
    print(f"  {param}: {value}")

best_tuned_pipeline = random_search.best_estimator_

# Evaluate best tuned model on cross-validation
cv_scores_tuned = cross_validate(best_tuned_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

print(f"\nTuned Cross-Validation Results ({CV_FOLDS}-Fold):")
print(f"MAE:  {-cv_scores_tuned['test_mae'].mean():.4f} +/- {cv_scores_tuned['test_mae'].std():.4f}")
print(f"RMSE: {-cv_scores_tuned['test_rmse'].mean():.4f} +/- {cv_scores_tuned['test_rmse'].std():.4f}")
print(f"R²:   {cv_scores_tuned['test_r2'].mean():.4f} +/- {cv_scores_tuned['test_r2'].std():.4f}")

# Evaluate tuned model on held-out test set
y_pred_tuned = best_tuned_pipeline.predict(X_test)

tuned_mae = mean_absolute_error(y_test, y_pred_tuned)
tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
tuned_r2 = r2_score(y_test, y_pred_tuned)

print("\nTuned Test-Set Evaluation:")
print(f"Test MAE:  {tuned_mae:.4f}")
print(f"Test RMSE: {tuned_rmse:.4f}")
print(f"Test R²:   {tuned_r2:.4f}")


# ============================================================
# 4. SAVE ARTIFACTS
# ============================================================
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(baseline_pipeline, ARTIFACT_DIR / "hotel_adr_xgboost_baseline.joblib")
joblib.dump(best_tuned_pipeline, ARTIFACT_DIR / "hotel_adr_xgboost_tuned.joblib")

print("\n" + "="*50)
print("Saved models successfully:")
print(f"  - Baseline: {ARTIFACT_DIR / 'hotel_adr_xgboost_baseline.joblib'}")
print(f"  - Tuned:    {ARTIFACT_DIR / 'hotel_adr_xgboost_tuned.joblib'}")
print("="*50)
