"""HDBSCAN clustering. Run DataPreprocessing.py first.

Two feature representations, each with a baseline (library defaults) and a tuned run:
  shared  - same features, preprocessing and PCA as Clustering.py
  compact - six booking-behaviour features, log / standard scaled
"""
import itertools
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "clustering"
CLEAN_PATH = Path(__file__).resolve().parents[2] / "datasets" / "hotel_booking" / "H2_clean.pkl"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

MIN_CLUSTER_SIZE = [250, 500, 1000, 2000]
MIN_SAMPLES = [5, 25, 100]
SELECTION = ["leaf", "eom"]
PCA_DIMS = [2, 5, 10]
GRID_SAMPLE_SIZE = 6000
# HDBSCAN library defaults, written out (min_samples=None means min_cluster_size).
BASELINE_PARAMS = {"min_cluster_size": 5, "min_samples": 5, "cluster_selection_method": "eom"}

LIMITS = {"shared": {"max_noise": 0.30, "max_k": 12}, "compact": {"max_noise": 0.25, "max_k": 20}}

hotel = pd.read_pickle(CLEAN_PATH)
excluded = ["ReservationStatus", "ReservationStatusDate", "IsCanceled", "ADR", "AssignedRoomType",
            "BookingChanges", "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
X = hotel.drop(columns=excluded)
X["TotalNights"] = X["StaysInWeekendNights"] + X["StaysInWeekNights"]
X["TotalGuests"] = X["Adults"] + X["Children"] + X["Babies"]
X = X.drop(columns=["ArrivalDateYear", "ArrivalDateDayOfMonth"])

rng = np.random.default_rng(SEED)
sample = rng.choice(len(X), min(10000, len(X)), replace=False)
grid_idx = rng.choice(len(X), min(GRID_SAMPLE_SIZE, len(X)), replace=False)
scale_ratio = len(grid_idx) / len(X)


def onehot(min_frequency):
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=False)


numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
categorical = [c for c in X.columns if c not in numeric]
shared_pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                      ("encoder", onehot(30))]), categorical),
])
shared_pca = PCA(n_components=0.85, random_state=SEED)
Z_shared = shared_pca.fit_transform(shared_pre.fit_transform(X))

compact_pre = ColumnTransformer([
    ("log", Pipeline([("imputer", SimpleImputer(strategy="median")), ("log", FunctionTransformer(np.log1p)),
                      ("scaler", StandardScaler())]),
     ["LeadTime", "TotalNights"]),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
     ["TotalGuests", "IsRepeatedGuest"]),
    ("cat", onehot(500), ["MarketSegment", "CustomerType"]),
])
Z_compact = compact_pre.fit_transform(X)
SPACES = {"shared": Z_shared, "compact": Z_compact}


def evaluate_arrays(Z_full, labels, eval_idx=None):
    """Compute internal clustering metrics safely while excluding noise (-1)."""
    labels = np.asarray(labels)
    valid_mask = labels >= 0
    unique_clusters = np.unique(labels[valid_mask])
    k = int(unique_clusters.size)
    noise_rate = float((~valid_mask).mean())

    if k > 0:
        _, counts = np.unique(labels[valid_mask], return_counts=True)
        largest = float(counts.max() / valid_mask.sum())
    else:
        largest = 1.0

    result = {
        "clusters": k,
        "noise": noise_rate,
        "largest": largest,
        "silhouette_score": np.nan,
        "davies_bouldin_score": np.nan,
    }

    if eval_idx is None:
        clustered_idx = np.flatnonzero(valid_mask)
    else:
        clustered_idx = eval_idx[labels[eval_idx] >= 0]

    if clustered_idx.size > 2:
        clustered_labels = labels[clustered_idx]
        n_unique_eval = np.unique(clustered_labels).size
        if 2 <= n_unique_eval < clustered_idx.size:
            result["silhouette_score"] = float(
                silhouette_score(Z_full[clustered_idx], clustered_labels)
            )
            result["davies_bouldin_score"] = float(
                davies_bouldin_score(Z_full[clustered_idx], clustered_labels)
            )
    return result


def fit_data(Z, dims, **params):
    start = time.time()
    X_in = Z[:, :dims] if dims is not None else Z
    labels = HDBSCAN(copy=True, n_jobs=4, **params).fit_predict(X_in)
    return labels, time.time() - start


# Evaluation protocol (identical for baseline and tuned):
#   - the grid search runs on a 6,000-row subsample only to choose hyperparameters (speed);
#   - baseline and tuned models are then both fitted on the FULL data (same rows, same features);
#   - both are scored by the same function on the same 10,000-row evaluation sample (`sample`),
#     using the full feature representation Z_full, with noise excluded.
summary, grid, baseline_labels, best_labels, best_params = [], [], {}, {}, {}
for space in SPACES:
    Z_full = SPACES[space]
    Z_grid = Z_full[grid_idx]
    full_dims = Z_full.shape[1]

    rows = []
    dims_options = PCA_DIMS if space == "shared" else [None]
    for dims, mcs, ms, method in itertools.product(dims_options, MIN_CLUSTER_SIZE, MIN_SAMPLES, SELECTION):
        scaled_mcs = max(15, int(round(mcs * scale_ratio)))
        scaled_ms = max(5, min(scaled_mcs, int(round(ms * scale_ratio))))
        grid_params = {
            "min_cluster_size": scaled_mcs,
            "min_samples": scaled_ms,
            "cluster_selection_method": method,
        }
        g_labels, g_seconds = fit_data(Z_grid, dims, **grid_params)
        g_eval = evaluate_arrays(Z_grid, g_labels, eval_idx=None)
        rows.append({
            "features": space,
            "pca_dims": dims or full_dims,
            "min_cluster_size": mcs,
            "min_samples": ms,
            "cluster_selection_method": method,
            **g_eval,
            "fit_seconds": g_seconds,
        })
    grid += rows

    table = pd.DataFrame(rows)
    limit = LIMITS[space]
    ok = table[
        (table["noise"] <= limit["max_noise"])
        & table["clusters"].between(2, limit["max_k"])
        & table["silhouette_score"].notna()
    ]
    if ok.empty:
        ok = table[table["silhouette_score"].notna()]
    best = ok.sort_values("silhouette_score", ascending=False, kind="stable").iloc[0]

    tuned_params = {
        "min_cluster_size": int(best["min_cluster_size"]),
        "min_samples": int(best["min_samples"]),
        "cluster_selection_method": str(best["cluster_selection_method"]),
    }
    tuned_dims = int(best["pca_dims"])
    fit_dims = tuned_dims if tuned_dims < full_dims else None

    # Baseline and tuned: same data (full), same evaluation sample, same features and metric code.
    b_labels, b_seconds = fit_data(Z_full, None, **BASELINE_PARAMS)
    b_eval = evaluate_arrays(Z_full, b_labels, eval_idx=sample)
    baseline_labels[space] = b_labels
    summary.append({
        "features": space,
        "model": "baseline",
        "pca_dims": full_dims,
        **BASELINE_PARAMS,
        "fit_rows": len(Z_full),
        "eval_rows": len(sample),
        **b_eval,
        "fit_seconds": b_seconds,
    })
    print("Baseline:", summary[-1], flush=True)

    t_labels, t_seconds = fit_data(Z_full, fit_dims, **tuned_params)
    t_eval = evaluate_arrays(Z_full, t_labels, eval_idx=sample)
    best_labels[space] = t_labels
    best_params[space] = {"pca_dims": tuned_dims, **tuned_params}
    summary.append({
        "features": space,
        "model": "tuned",
        "pca_dims": tuned_dims,
        **tuned_params,
        "fit_rows": len(Z_full),
        "eval_rows": len(sample),
        **t_eval,
        "fit_seconds": t_seconds,
    })
    print("Tuned:", summary[-1], flush=True)

pd.DataFrame(grid).to_csv(OUTPUT_DIR / "hdbscan_grid.csv", index=False)
summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUTPUT_DIR / "hdbscan_summary.csv", index=False)
print("\n", summary_df.to_string(index=False), "\nBest parameters:", best_params)

figure, axes = plt.subplots(1, 2, figsize=(14, 6))
for axis, space in zip(axes, SPACES):
    xy = PCA(n_components=2, random_state=SEED).fit_transform(SPACES[space])[sample]
    labels = best_labels[space][sample]
    axis.scatter(*xy[labels < 0].T, s=5, c="lightgrey", label="noise")
    axis.scatter(*xy[labels >= 0].T, s=5, c=labels[labels >= 0], cmap="tab20")
    n_c = int(np.unique(labels[labels >= 0]).size)
    axis.set_title(f"HDBSCAN, {space} features ({n_c} clusters)")
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.legend(loc="best")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "hdbscan_pca_clusters.png", dpi=200)
plt.close()

labels = best_labels["compact"]
profile = hotel.assign(Cluster=labels, TotalNights=X["TotalNights"], TotalGuests=X["TotalGuests"])
top = lambda s: f"{s.mode().iat[0]} ({s.value_counts(normalize=True).iat[0]:.0%})"
profile = profile.groupby("Cluster").agg(
    bookings=("LeadTime", "size"), lead_time_median=("LeadTime", "median"),
    nights_mean=("TotalNights", "mean"), guests_mean=("TotalGuests", "mean"),
    repeated=("IsRepeatedGuest", "mean"), segment=("MarketSegment", top), customer_type=("CustomerType", top),
    cancel_rate=("IsCanceled", "mean"), adr_mean=("ADR", "mean"))
profile.to_csv(OUTPUT_DIR / "hdbscan_cluster_profile.csv")
print("\n", profile.round(2).to_string())

stab_n = min(10000, len(X))
stab_scale = stab_n / len(X)
stab_params = {
    "min_cluster_size": max(15, int(round(best_params["compact"]["min_cluster_size"] * stab_scale))),
    "min_samples": max(5, int(round(best_params["compact"]["min_samples"] * stab_scale))),
    "cluster_selection_method": best_params["compact"]["cluster_selection_method"],
}
scores = []
for seed in range(5):
    idx = np.random.default_rng(seed).choice(len(X), stab_n, replace=False)
    sub = HDBSCAN(copy=True, n_jobs=4, **stab_params).fit_predict(Z_compact[idx])
    scores.append(adjusted_rand_score(labels[idx], sub))
print(f"\nStability ARI over 5 subsets: {np.mean(scores):.3f} (min {min(scores):.3f})")

# HDBSCAN has no predict(): new bookings take the label of their nearest fitted bookings.
# Baseline and tuned artifacts are built the same way (compact features) so the GUI can load either.
for name, fitted_labels in [("baseline", baseline_labels["compact"]), ("tuned", labels)]:
    assigner = KNeighborsClassifier(n_neighbors=15, weights="distance").fit(Z_compact, fitted_labels)
    pipeline = Pipeline([("features", compact_pre), ("assign", assigner)])
    agreement = (pipeline.predict(X.iloc[sample]) == fitted_labels[sample]).mean()
    path = ARTIFACT_DIR / f"hotel_clustering_hdbscan_{name}.joblib"
    joblib.dump(pipeline, path)
    print(f"Saved {name} artifact: {path} (agreement with its HDBSCAN labels on the sample: {agreement:.3f})")
