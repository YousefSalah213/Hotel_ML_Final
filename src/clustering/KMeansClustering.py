from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "kmeans_experiment"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

RANDOM_STATE = 42
STABILITY_SEED = 123
BASELINE_K = 4
K_VALUES = range(2, 7)
METRIC_SAMPLE_SIZE = 3000

NUMERIC_FEATURES = ["LeadTime", "TotalNights", "TotalGuests"]
CATEGORICAL_FEATURES = ["MarketSegment", "CustomerType", "ReservedRoomType"]


def build_features(hotel):
    features = hotel[["LeadTime", *CATEGORICAL_FEATURES]].copy()

    night_columns = ["StaysInWeekendNights", "StaysInWeekNights"]
    guest_columns = ["Adults", "Children", "Babies"]

    # Leave an incomplete total missing so the pipeline can impute it.
    features["TotalNights"] = hotel[night_columns].sum(axis=1, min_count=2)
    features["TotalGuests"] = hotel[guest_columns].sum(axis=1, min_count=3)

    return features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor():
    lead_time_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])

    totals_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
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

    return ColumnTransformer([
        ("lead_time", lead_time_pipeline, ["LeadTime"]),
        ("totals", totals_pipeline, ["TotalNights", "TotalGuests"]),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def fit_and_evaluate(data, sample_indices, k, init, n_init):
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        random_state=RANDOM_STATE,
    )

    start = perf_counter()
    labels = model.fit_predict(data)
    fit_seconds = perf_counter() - start

    # Compare assignments after changing the random seed.
    repeated_model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        random_state=STABILITY_SEED,
    )
    repeated_labels = repeated_model.fit_predict(data)

    sample_data = data[sample_indices]
    sample_labels = labels[sample_indices]

    counts = np.bincount(labels, minlength=k)
    smallest_cluster_pct = 100 * counts.min() / len(labels)

    # Internal metrics require at least two represented clusters.
    sample_cluster_count = np.unique(sample_labels).size
    if 2 <= sample_cluster_count < len(sample_labels):
        silhouette = silhouette_score(sample_data, sample_labels)
        davies_bouldin = davies_bouldin_score(sample_data, sample_labels)
    else:
        silhouette = np.nan
        davies_bouldin = np.nan

    metrics = {
        "k": k,
        "init": init,
        "n_init": n_init,
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "inertia": model.inertia_,
        "smallest_cluster_pct": smallest_cluster_pct,
        "seed_stability_ari": adjusted_rand_score(labels, repeated_labels),
        "fit_seconds": fit_seconds,
    }

    return model, labels, metrics


def save_profiles(features, labels):
    profiled = features.assign(Cluster=labels)
    groups = profiled.groupby("Cluster", sort=True)

    counts = groups.size()
    distribution = pd.DataFrame({
        "bookings": counts,
        "percent": 100 * counts / len(profiled),
    })
    distribution.to_csv(OUTPUT_DIR / "cluster_sizes.csv")

    numeric_summary = groups[NUMERIC_FEATURES].agg(["mean", "median"])
    numeric_summary.columns = [
        f"{feature}_{statistic}" for feature, statistic in numeric_summary.columns
    ]
    numeric_summary.to_csv(OUTPUT_DIR / "numeric_profiles.csv")

    categorical_profiles = []
    for feature in CATEGORICAL_FEATURES:
        values = profiled[feature].astype("string").fillna("missing").str.strip()
        category_counts = (
            profiled.assign(category=values)
            .groupby(["Cluster", "category"])
            .size()
            .rename("bookings")
            .reset_index()
        )
        category_counts["percent_within_cluster"] = (
            100 * category_counts["bookings"] / category_counts["Cluster"].map(counts)
        )
        categorical_profiles.append(category_counts.assign(feature=feature))

    categorical_summary = pd.concat(categorical_profiles, ignore_index=True)
    categorical_summary.to_csv(OUTPUT_DIR / "categorical_profiles.csv", index=False)

    top_categories = (
        categorical_summary.sort_values("bookings", ascending=False)
        .groupby(["Cluster", "feature"], sort=True)
        .head(1)
        .sort_values(["Cluster", "feature"])
    )

    print("\nCluster sizes:")
    print(distribution.round(2).to_string())
    print("\nNumerical profiles in the original units:")
    print(numeric_summary.round(2).to_string())
    print("\nMost common category per feature within each cluster:")
    print(top_categories.round(2).to_string(index=False))


def save_plots(results, data, labels, sample_indices):
    # Use the same init and n_init across k values in the elbow plot.
    elbow = results.loc[results["init"] == "k-means++"].sort_values("k")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(elbow["k"], elbow["inertia"], marker="o")
    ax.set(
        title="K-Means elbow curve",
        xlabel="Number of clusters (k)",
        ylabel="Inertia (WCSS)",
        xticks=list(K_VALUES),
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "elbow.png", dpi=180)
    plt.close(fig)

    # Fit PCA for visualization only. K-Means was fit on the full feature space.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coordinates = pca.fit_transform(data)[sample_indices]
    sample_labels = labels[sample_indices]
    variance = 100 * pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(8, 5))
    for cluster in np.unique(labels):
        mask = sample_labels == cluster
        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=12,
            alpha=0.55,
            label=f"Cluster {cluster}",
        )

    ax.set(
        title="K-Means clusters projected onto two principal components",
        xlabel=f"PC1 ({variance[0]:.1f}% explained variance)",
        ylabel=f"PC2 ({variance[1]:.1f}% explained variance)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "clusters_pca.png", dpi=180)
    plt.close(fig)


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    hotel = pd.read_pickle(DATA_PATH)
    features = build_features(hotel)

    preprocessor = build_preprocessor()
    data = preprocessor.fit_transform(features)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = rng.choice(
        len(features),
        size=min(METRIC_SAMPLE_SIZE, len(features)),
        replace=False,
    )

    print(f"Bookings: {len(features):,}")
    print(f"Features before encoding: {features.shape[1]}")
    print(f"Features after encoding:  {data.shape[1]}")
    print(f"Rows sampled for distance metrics: {len(sample_indices):,}")

    baseline_model, _, baseline_metrics = fit_and_evaluate(
        data, sample_indices, k=BASELINE_K, init="random", n_init=1
    )
    print("\nBaseline metrics:")
    print(pd.Series(baseline_metrics).to_string())

    experiments = []
    for k in K_VALUES:
        for init in ("k-means++", "random"):
            print(f"Fitting k={k}, init={init}, n_init=10...")
            experiments.append(fit_and_evaluate(
                data, sample_indices, k=k, init=init, n_init=10
            ))

    results = pd.DataFrame([metrics for _, _, metrics in experiments])
    ranked = results.dropna(subset=["silhouette", "davies_bouldin"]).copy()
    if ranked.empty:
        raise ValueError("No candidate produced valid internal clustering metrics.")

    # Equal-weight ranks combine separation, compactness, stability and size.
    ranked["rank_total"] = (
        ranked["silhouette"].rank(ascending=False)
        + ranked["davies_bouldin"].rank(ascending=True)
        + ranked["seed_stability_ari"].rank(ascending=False)
        + ranked["smallest_cluster_pct"].rank(ascending=False)
    )
    ranked = ranked.sort_values(["rank_total", "silhouette"], ascending=[True, False])
    best_index = ranked.index[0]
    tuned_model, tuned_labels, tuned_metrics = experiments[best_index]

    print("\nParameter search results:")
    print(ranked.round(4).to_string(index=False))
    print("\nSelected configuration:")
    print(pd.Series(tuned_metrics).to_string())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    ranked_results = results.join(ranked[["rank_total"]])
    ranked_results["selected"] = ranked_results.index == best_index
    ranked_results.to_csv(OUTPUT_DIR / "search_results.csv", index=False)
    pd.DataFrame([baseline_metrics, tuned_metrics], index=["baseline", "tuned"]).to_csv(
        OUTPUT_DIR / "baseline_vs_tuned.csv"
    )

    save_profiles(features, tuned_labels)
    save_plots(results, data, tuned_labels, sample_indices)

    baseline_pipeline = Pipeline([("preprocessor", preprocessor), ("kmeans", baseline_model)])
    tuned_pipeline = Pipeline([("preprocessor", preprocessor), ("kmeans", tuned_model)])

    joblib.dump(baseline_pipeline, ARTIFACT_DIR / "hotel_kmeans_experiment_baseline.joblib")
    joblib.dump(tuned_pipeline, ARTIFACT_DIR / "hotel_kmeans_experiment_tuned.joblib")

    sample = features.iloc[[0]]
    print("\nFirst booking — input to the clustering pipeline:")
    print(sample.iloc[0].to_string())
    print(f"Cluster for this booking: {tuned_pipeline.predict(sample)[0]}")
    print(f"\nSaved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()