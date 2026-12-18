# Hotel_ML — Hotel Booking Demand ML & Live Prediction GUI

- **Repository URL**: https://github.com/YousefSalah213/Hotel_ML
- **Commit SHA**: 0f8e66641ba7efaa1d48c3695a49ceca48a83f2e

## New Modules & Features
- **Dedicated PCA (`src/features/pca_transform.py`)**: Leak-free `HotelPCATransformer` supporting component counts or explained-variance thresholds, variance summary tables, scree plots, and `joblib` persistence.
- **Dedicated LDA (`src/features/lda_transform.py`)**: Leak-free `HotelLDATransformer` with automatic `n_components <= n_classes - 1` bounds, projection plots, and `joblib` persistence.
- **Unified Stage & Model Manager (`src/pipeline/stage_manager.py`)**: Registers all 15 models across `src/classification/`, `src/regression/`, and `src/clustering/`, supports **Before vs. After Preprocessing** and **None vs. After PCA vs. After LDA**, enforces stage compatibility (e.g., blocking LDA for Regression/Clustering), and caches trained bundles under `artifacts/live_pipeline/`.
- **Interactive Live Prediction GUI (`app.py`)**: Streamlit web application with model/stage selectors, one-click artifact training, manual booking form + random dataset sampler, batch CSV upload, and step-by-step inspection of feature values at every pipeline stage.

## Quickstart Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run data preprocessing (creates datasets/hotel_booking/H2_clean.pkl)
python src/data/DataPreprocessing.py

# 3. Fit and save standalone PCA and LDA transformers + plots under outputs/dimensionality/
python -m src.features.run_dimensionality --pca-components 0.95

# 4. Launch the interactive Live Prediction GUI
streamlit run app.py

# (Optional) Launch the original CLI menu
python main.py
```

## Benchmark & Comparison Scripts

```bash
# Run PCA & LDA supervised comparison benchmark (outputs/dimensionality/pca_lda_comparison.csv)
python -m src.experiments.pca_lda_comparison

# Run classification benchmarks (idempotently updates outputs/model_comparison.csv)
python src/classification/HistGradientBoostingClassification.py
python src/classification/CatBoostClassification.py
python src/classification/LogisticRegressionClassification.py
python src/classification/AdaBoostClassifier.py

# Run clustering baseline-vs-tuned benchmarks
python src/clustering/KMeansClustering.py
python src/clustering/HDBSCANClustering.py
python src/clustering/GMM_Clustering.py
```
