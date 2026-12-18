from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
OUTPUT_DIR = PROJECT_DIR / "outputs"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

# General settings
RANDOM_STATE = 42
ADR_MIN = 0.0
ADR_MAX = 1000.0

BASELINE_CLUSTERS = 3

CLUSTER_OPTIONS = range(2, 21)

METRIC_SAMPLE_SIZE = 5000


print("\nLoading dataset...")

# Load the dataset
hotel = pd.read_pickle(DATA_PATH)

hotel = hotel[hotel["ADR"].between(ADR_MIN, ADR_MAX)].reset_index(drop=True)

# Create a new feature representing the total number of nights
hotel["TotalNights"] = (
    hotel["StaysInWeekendNights"] + hotel["StaysInWeekNights"]
)

# Create a new feature representing the total number of guests
hotel["TotalGuests"] = (
    hotel["Adults"]
    + pd.to_numeric(hotel["Children"], errors="coerce").fillna(0)
    + hotel["Babies"]
)

# Select the numerical features used for clustering
FEATURES = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

X = hotel[FEATURES].copy()
print("Dataset shape:", X.shape)


# Prepare the data before training the model
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler()),
])

# Apply preprocessing to the data
X_processed = preprocessor.fit_transform(X)


# Select random samples for calculating evaluation metrics
rng = np.random.default_rng(RANDOM_STATE)
sample_indices = rng.choice(
    len(X_processed),
    size=min(METRIC_SAMPLE_SIZE, len(X_processed)),
    replace=False,
)


print("\n========== BASELINE GMM MODEL ==========")

# Start measuring the training time
start = perf_counter()

# Create the baseline GMM model with 3 clusters
baseline_model = GaussianMixture(
    n_components=BASELINE_CLUSTERS,
    covariance_type="diag",
    random_state=RANDOM_STATE,
)

baseline_model.fit(X_processed)

# Calculate how long training took
baseline_fit_seconds = perf_counter() - start


print("\n========== TUNING GMM MODEL ==========")

best_model = None
best_bic = np.inf
best_fit_seconds = 0.0

# Try different numbers of clusters
for n in CLUSTER_OPTIONS:
    t0 = perf_counter()

    model = GaussianMixture(
        n_components=n,
        n_init=3,
        covariance_type="diag",
        random_state=RANDOM_STATE,
    )

    # Train the model
    model.fit(X_processed)
    elapsed = perf_counter() - t0

    # Calculate BIC and AIC to evaluate the model
    bic = model.bic(X_processed)
    aic = model.aic(X_processed)

    print(f"Clusters: {n:2d} | BIC: {bic:.2f} | AIC: {aic:.2f}")

    if bic < best_bic:
        best_bic = bic
        best_model = model
        best_fit_seconds = elapsed


print("\nBest number of clusters:", best_model.n_components)


# Function to evaluate a GMM model
def evaluate_gmm(stage, model, fit_seconds):

    labels = model.predict(X_processed)

    sample_X = X_processed[sample_indices]
    sample_labels = labels[sample_indices]

    unique_sample = np.unique(sample_labels)

    # Calculate Silhouette Score and Davies-Bouldin Index
    if 2 <= unique_sample.size < len(sample_labels):
        sil = float(silhouette_score(sample_X, sample_labels))
        dbi = float(davies_bouldin_score(sample_X, sample_labels))
    else:
        sil = np.nan
        dbi = np.nan

    counts = np.bincount(labels, minlength=model.n_components)

    # Calculate the percentage of records in the smallest cluster
    smallest_cluster_pct = float(100.0 * counts.min() / len(labels))


    bic = float(model.bic(X_processed))
    aic = float(model.aic(X_processed))


    print(f"\n========== {stage.upper()} GMM RESULTS ==========")
    print("Number of Clusters  :", model.n_components)
    print(f"BIC                 : {bic:.2f}")
    print(f"AIC                 : {aic:.2f}")
    print(f"Silhouette Score    : {sil:.4f}")
    print(f"Davies-Bouldin Index: {dbi:.4f}")


    return {
        "stage": stage,
        "n_components": int(model.n_components),
        "covariance_type": model.covariance_type,
        "n_init": int(model.n_init),
        "silhouette_score": sil,
        "davies_bouldin_score": dbi,
        "bic": bic,
        "aic": aic,
        "smallest_cluster_pct": smallest_cluster_pct,
        "fit_seconds": float(fit_seconds),
    }


# Evaluate both baseline and tuned models
baseline_metrics = evaluate_gmm("baseline", baseline_model, baseline_fit_seconds)
tuned_metrics = evaluate_gmm("tuned", best_model, best_fit_seconds)


# Create the output folder if it does not exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save the comparison between baseline and tuned models
summary_df = pd.DataFrame([baseline_metrics, tuned_metrics])
summary_path = OUTPUT_DIR / "gmm_baseline_vs_tuned.csv"
summary_df.to_csv(summary_path, index=False)

print(f"\nSaved GMM comparison CSV -> {summary_path}")


# Create the artifacts folder if it does not exist
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


baseline_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("gmm", baseline_model),
])

tuned_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("gmm", best_model),
])

# Save both trained models using Joblib
joblib.dump(baseline_pipeline, ARTIFACTS_DIR / "hotel_gmm_baseline.joblib")
joblib.dump(tuned_pipeline, ARTIFACTS_DIR / "hotel_gmm_tuned.joblib")

print("Models saved successfully!")
