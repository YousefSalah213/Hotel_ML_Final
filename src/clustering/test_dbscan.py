from itertools import product
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.pipeline.stage_manager import TransductiveClusterWrapper

CLEAN_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

hotel = pd.read_pickle(CLEAN_PATH)

# Use the same representative sample for every density-based comparison.
sample_df = hotel.sample(n=min(8000, len(hotel)), random_state=42)
print(f"Bookings sampled for DBSCAN: {len(sample_df)} / {len(hotel)}", flush=True)

drop_cols = [
    c for c in [
        "ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
        "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
        "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    ]
    if c in sample_df.columns
]
X = sample_df.drop(columns=drop_cols)

num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), cat_cols),
])

X_proc = preprocessor.fit_transform(X)


def evaluate(eps, min_samples):
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_proc)
    mask = labels != -1
    clusters = np.unique(labels[mask]).size
    coverage = float(mask.mean())
    silhouette = None
    score = None

    if 2 <= clusters < mask.sum():
        indices = np.flatnonzero(mask)
        if len(indices) > 2000:
            indices = np.random.default_rng(42).choice(indices, size=2000, replace=False)
        sampled_labels = labels[indices]
        if 2 <= np.unique(sampled_labels).size < len(sampled_labels):
            silhouette = float(silhouette_score(X_proc[indices], sampled_labels))
            score = coverage * (silhouette + 1) / 2

    print(
        f"eps={eps} | min_samples={min_samples} | clusters={clusters} | "
        f"noise={1 - coverage:.2%} | silhouette={silhouette} | selection_score={score}",
        flush=True,
    )
    return score


def build_dbscan_pipeline(eps: float, min_samples: int) -> Pipeline:
    return Pipeline([
        ("prep", clone(preprocessor)),
        ("dbscan", TransductiveClusterWrapper(DBSCAN(eps=eps, min_samples=min_samples))),
    ])


if __name__ == "__main__":
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Evaluate and save Baseline DBSCAN
    print("=== DBSCAN Baseline ===", flush=True)
    evaluate(eps=0.5, min_samples=5)

    baseline_pipeline = build_dbscan_pipeline(eps=0.5, min_samples=5)
    baseline_pipeline.fit(X)
    baseline_path = ARTIFACT_DIR / "hotel_clustering_dbscan_baseline.joblib"
    joblib.dump(baseline_pipeline, baseline_path)
    print(f"Saved baseline model to: {baseline_path}")

    # 2. Parameter search
    print("\n=== DBSCAN Parameter Search ===", flush=True)
    best = None
    # Reward cohesive groups and penalize solutions that mark most rows as noise.
    for eps, min_samples in product([0.5, 1.0, 1.5, 2.0], [5, 10, 20]):
        score = evaluate(eps, min_samples)
        if score is not None and (best is None or score > best[0]):
            best = (score, eps, min_samples)

    if best is None:
        raise RuntimeError("No candidate produced at least two evaluable clusters.")

    score, eps, min_samples = best
    print(f"\nBest DBSCAN parameters: eps={eps}, min_samples={min_samples}")
    print(f"Best selection score: {score:.4f}")

    # 3. Fit and save Tuned DBSCAN
    tuned_pipeline = build_dbscan_pipeline(eps=eps, min_samples=min_samples)
    tuned_pipeline.fit(X)
    tuned_path = ARTIFACT_DIR / "hotel_clustering_dbscan_tuned.joblib"
    joblib.dump(tuned_pipeline, tuned_path)
    print(f"Saved tuned model to: {tuned_path}")