"""CLI entrypoint to fit, evaluate, and save standalone PCA and LDA transformers."""

from __future__ import annotations

import argparse
from sklearn.model_selection import train_test_split

from src.features.lda_transform import HotelLDATransformer
from src.features.pca_transform import HotelPCATransformer
from src.pipeline.stage_manager import (
    OUTPUT_DIR,
    PROJECT_DIR,
    RANDOM_STATE,
    StagePreprocessor,
    get_task_features_and_target,
    load_clean_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and save Hotel_ML PCA and LDA transformers.")
    parser.add_argument(
        "--pca-components",
        type=float,
        default=0.95,
        help="PCA n_components (integer >= 1 or explained variance ratio in (0, 1)).",
    )
    args = parser.parse_args()

    n_comp = int(args.pca_components) if args.pca_components >= 1 else float(args.pca_components)
    art_dir = PROJECT_DIR / "artifacts" / "dimensionality"
    out_dir = OUTPUT_DIR / "dimensionality"
    art_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean_dataset()
    X, y = get_task_features_and_target(df, task="Classification", preprocess_stage="After Preprocessing")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    prep = StagePreprocessor(stage="After Preprocessing").fit(X_train)
    Z_train = prep.transform(X_train)
    Z_test = prep.transform(X_test)

    # Fit and save PCA
    pca = HotelPCATransformer(n_components=n_comp, scale=False).fit(Z_train)
    pca.save(art_dir / "pca_transformer.joblib")
    pca.summary().to_csv(out_dir / "pca_explained_variance.csv", index=False)
    pca.save_scree_plot(out_dir / "pca_scree_plot.png")
    print(f"Saved PCA ({len(pca.output_feature_names_)} components) -> {art_dir / 'pca_transformer.joblib'}")

    # Fit and save LDA
    lda = HotelLDATransformer(n_components=None, scale=False).fit(Z_train, y_train)
    lda.save(art_dir / "lda_transformer.joblib")
    lda.save_projection_plot(Z_test, y_test, out_dir / "lda_projection_test.png")
    print(f"Saved LDA ({len(lda.output_feature_names_)} component(s)) -> {art_dir / 'lda_transformer.joblib'}")


if __name__ == "__main__":
    main()
