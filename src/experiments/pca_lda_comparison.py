
from __future__ import annotations

# ============================================================
# STEP 1: IMPORT LIBRARIES AND PROJECT MODULES
# Import required libraries for data processing, modeling,
# evaluation, visualization, and file handling.
# ============================================================

import argparse
import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# STEP 2: SET PROJECT DIRECTORY AND IMPORT PROJECT MODULES
# Configure the project path and import custom transformers,
# preprocessing tools, and saved model utilities.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.features.lda_transform import HotelLDATransformer
from src.features.pca_transform import HotelPCATransformer
from src.pipeline.stage_manager import (
    OUTPUT_DIR,
    RANDOM_STATE,
    SAVED_MODEL_SPECS,
    StagePreprocessor,
    _register_custom_unpickle_classes,
    get_task_features_and_target,
    list_available_saved_models,
    load_clean_dataset,
)


# ============================================================
# STEP 3: CLONE MODEL ESTIMATORS
# Create fresh model instances for each experiment.
# Adjust categorical settings to support numeric PCA/LDA data.
# ============================================================

def clone_estimator(estimator: object) -> object:
    """Safely clone sklearn and CatBoost estimators for pure numeric/PCA/LDA arrays."""
    if estimator.__class__.__name__ == "CatBoostClassifier":
        params = dict(estimator.get_params())
        params.pop("cat_features", None)
        params.setdefault("verbose", 0)
        params.setdefault("allow_writing_files", False)
        return estimator.__class__(**params)

    cloned = clone(estimator)
    if hasattr(cloned, "get_params") and "categorical_features" in cloned.get_params():
        cloned.set_params(categorical_features=None)
    return cloned


# ============================================================
# STEP 4: LOAD SAVED CLASSIFICATION MODELS
# Load previously trained model artifacts.
# Prefer Tuned models, and extract the classifier if saved
# inside a Pipeline.
# ============================================================

def load_models_from_artifacts() -> dict[str, object]:
    """Load saved Classification artifacts and extract their unfitted estimator templates."""
    _register_custom_unpickle_classes()
    available = list_available_saved_models(task="Classification")
    if not available:
        raise FileNotFoundError(
            "No saved Classification .joblib models found in artifacts/. "
            "Run your classification training scripts first."
        )

    templates: dict[str, object] = {}
    for saved_key, versions in available.items():
        # Prefer Tuned version; fall back to Baseline
        version = "Tuned" if "Tuned" in versions else next(iter(versions.keys()))
        path = versions[version]
        spec = SAVED_MODEL_SPECS[saved_key]

        loaded = joblib.load(path)
        estimator = loaded.steps[-1][1] if hasattr(loaded, "steps") else loaded

        label = f"{spec.display_name} ({version})"
        templates[label] = estimator
        print(f"Loaded artifact template: {label} <- {path.name}", flush=True)

    return templates


# ============================================================
# STEP 5: CREATE MODEL COMPARISON VISUALIZATION
# Generate grouped bar charts to compare F1-Score and ROC-AUC
# across Original, PCA, and LDA representations.
# ============================================================

def save_comparison_plot(df: pd.DataFrame, output_path: Path) -> Path:
    """Save side-by-side grouped bar charts of F1 and ROC-AUC by representation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(df["model_name"]))
    reps = ["original", "pca", "lda"]
    rep_labels = {"original": "Original", "pca": "PCA", "lda": "LDA"}

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=False)
    x = np.arange(len(models))
    width = 0.25

    for ax, metric, title in [
        (axes[0], "f1", "Held-Out Test F1 Score"),
        (axes[1], "roc_auc", "Held-Out Test ROC-AUC"),
    ]:
        for idx, rep in enumerate(reps):
            vals = []
            for model in models:
                match = df[(df["model_name"] == model) & (df["feature_representation"] == rep)]
                vals.append(float(match[metric].iloc[0]) if not match.empty else np.nan)
            bars = ax.bar(x + (idx - 1) * width, vals, width, label=rep_labels[rep])
            for bar, val in zip(bars, vals):
                if not np.isnan(val):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + 0.008,
                        f"{val:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric.upper())
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()

    fig.suptitle("Supervised Classification (Saved Artifacts): Original vs. PCA vs. LDA", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ============================================================
# STEP 6: START PCA/LDA BENCHMARK
# Main function responsible for comparing all models using
# Original, PCA, and LDA feature representations.
# ============================================================

def run_benchmark(pca_components: int | float = 0.95) -> pd.DataFrame:

    # --------------------------------------------------------
    # STEP 6.1: CREATE OUTPUT DIRECTORY AND LOAD SAVED MODELS
    # --------------------------------------------------------

    out_dir = OUTPUT_DIR / "dimensionality"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_templates = load_models_from_artifacts()

    # --------------------------------------------------------
    # STEP 6.2: LOAD CLEAN DATASET AND SELECT FEATURES/TARGET
    # --------------------------------------------------------

    df = load_clean_dataset()
    X, y = get_task_features_and_target(
        df, task="Classification", preprocess_stage="After Preprocessing"
    )

    # --------------------------------------------------------
    # STEP 6.3: SPLIT DATA INTO TRAINING AND TESTING SETS
    # Use stratification to preserve class distribution.
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # STEP 6.4: APPLY DATA PREPROCESSING
    # Fit preprocessing on training data only, then transform
    # both training and testing data using the same processor.
    # --------------------------------------------------------

    prep = StagePreprocessor(stage="After Preprocessing").fit(X_train)
    Z_train_orig = prep.transform(X_train)
    Z_test_orig = prep.transform(X_test)
    n_orig = Z_train_orig.shape[1]

    # --------------------------------------------------------
    # STEP 6.5: APPLY PCA DIMENSIONALITY REDUCTION
    # Fit PCA on training data and transform both datasets.
    # Preserve the requested amount of explained variance.
    # --------------------------------------------------------

    pca = HotelPCATransformer(
        n_components=pca_components, scale=False, random_state=RANDOM_STATE
    ).fit(Z_train_orig)

    Z_train_pca = pca.transform(Z_train_orig)
    Z_test_pca = pca.transform(Z_test_orig)
    pca_var_sum = float(pca.cumulative_variance_ratio_[-1])

    # --------------------------------------------------------
    # STEP 6.6: APPLY LDA DIMENSIONALITY REDUCTION
    # Fit supervised LDA using training features and labels.
    # The maximum number of components is classes - 1.
    # --------------------------------------------------------

    n_classes = int(pd.Series(y_train).nunique())
    lda = HotelLDATransformer(n_components=n_classes - 1, scale=False).fit(
        Z_train_orig, y_train
    )

    Z_train_lda = lda.transform(Z_train_orig)
    Z_test_lda = lda.transform(Z_test_orig)

    lda_var_sum = (
        float(np.sum(lda.explained_variance_ratio_))
        if lda.explained_variance_ratio_ is not None
        else np.nan
    )

    # --------------------------------------------------------
    # STEP 6.7: PREPARE FEATURE REPRESENTATIONS FOR COMPARISON
    # Store Original, PCA, and LDA training/testing datasets
    # along with their number of components and variance.
    # --------------------------------------------------------

    representations = [
        ("original", Z_train_orig, Z_test_orig, n_orig, 1.0),
        ("pca", Z_train_pca, Z_test_pca, Z_train_pca.shape[1], pca_var_sum),
        ("lda", Z_train_lda, Z_test_lda, Z_train_lda.shape[1], lda_var_sum),
    ]

    # --------------------------------------------------------
    # STEP 6.8: TRAIN MODELS ON EACH REPRESENTATION
    # Convert features to numeric arrays and train a fresh
    # model on each representation.
    # --------------------------------------------------------

    rows: list[dict[str, object]] = []

    for rep_name, X_tr, X_te, n_comp, var_sum in representations:
        X_tr_arr = X_tr.to_numpy(dtype=float)
        X_te_arr = X_te.to_numpy(dtype=float)

        for model_name, template in model_templates.items():
            model = clone_estimator(template)

            # Measure model training time
            start = perf_counter()
            model.fit(X_tr_arr, y_train)
            fit_seconds = perf_counter() - start

            # ------------------------------------------------
            # STEP 6.9: GENERATE PREDICTIONS AND SCORES
            # ------------------------------------------------

            y_pred = model.predict(X_te_arr)

            # Get probability or decision scores for ROC-AUC
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_te_arr)[:, 1]
            elif hasattr(model, "decision_function"):
                y_score = model.decision_function(X_te_arr)
            else:
                y_score = None

            # ------------------------------------------------
            # STEP 6.10: EVALUATE MODEL PERFORMANCE
            # Calculate confusion matrix and classification
            # metrics on the held-out testing dataset.
            # ------------------------------------------------

            tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

            row = {
                "model_name": model_name,
                "feature_representation": rep_name,
                "n_components": int(n_comp),
                "n_features_original": int(n_orig),
                "explained_variance_ratio_sum": round(var_sum, 6) if not np.isnan(var_sum) else np.nan,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": (
                    round(float(roc_auc_score(y_test, y_score)), 4)
                    if y_score is not None and pd.Series(y_test).nunique() == 2
                    else np.nan
                ),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "fit_seconds": round(float(fit_seconds), 4),
            }

            # ------------------------------------------------
            # STEP 6.11: COLLECT AND DISPLAY EXPERIMENT RESULTS
            # ------------------------------------------------

            rows.append(row)

            print(
                f"[{rep_name:8s} | d={n_comp:2d}] {model_name:38s} "
                f"Acc={row['accuracy']:.4f} F1={row['f1']:.4f} "
                f"ROC-AUC={row['roc_auc']:.4f} ({fit_seconds:.2f}s)",
                flush=True,
            )

    # --------------------------------------------------------
    # STEP 6.12: SAVE BENCHMARK RESULTS TO CSV
    # --------------------------------------------------------

    results_df = pd.DataFrame(rows)
    csv_path = out_dir / "pca_lda_comparison.csv"
    results_df.to_csv(csv_path, index=False)

    # --------------------------------------------------------
    # STEP 6.13: GENERATE AND SAVE COMPARISON PLOT
    # --------------------------------------------------------

    plot_path = save_comparison_plot(
        results_df, out_dir / "pca_lda_comparison.png"
    )

    print(f"\nSaved PCA/LDA benchmark CSV -> {csv_path}")
    print(f"Saved PCA/LDA benchmark plot -> {plot_path}")

    return results_df


# ============================================================
# STEP 7: DEFINE MAIN FUNCTION AND COMMAND-LINE ARGUMENTS
# Read the requested PCA components and start the benchmark.
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare saved Classification artifacts on Original, PCA, and LDA features."
    )
    parser.add_argument(
        "--pca-components",
        type=float,
        default=0.95,
        help="PCA n_components (integer >= 1 or explained variance ratio in (0, 1)).",
    )

    args = parser.parse_args()
    n_comp = int(args.pca_components) if args.pca_components >= 1 else float(args.pca_components)

    run_benchmark(pca_components=n_comp)


# ============================================================
# STEP 8: SCRIPT ENTRY POINT
# Execute main() when this file is run directly.
# ============================================================

if __name__ == "__main__":
    main()
