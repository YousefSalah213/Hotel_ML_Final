"""Unified model registry, saved-artifact loader, stage preprocessing, and live inference engine for Hotel_ML."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

from src.features.lda_transform import HotelLDATransformer
from src.features.pca_transform import HotelPCATransformer

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "datasets" / "hotel_booking"
CSV_PATH = DATA_DIR / "H2.csv"
CLEAN_PATH = DATA_DIR / "H2_clean.pkl"
SAVED_ARTIFACT_DIR = PROJECT_DIR / "artifacts"
ARTIFACT_ROOT = SAVED_ARTIFACT_DIR / "live_pipeline"
OUTPUT_DIR = PROJECT_DIR / "outputs"

RANDOM_STATE = 42
ADR_MIN, ADR_MAX = 0.0, 1000.0

LEAKAGE_AND_POST_BOOKING = [
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

SKEWED_COLS = ["LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled"]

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

PREPROCESS_STAGES = ("Before Preprocessing", "After Preprocessing")
DIMRED_STAGES = ("None (Before PCA/LDA)", "After PCA", "After LDA")
MODEL_MODES = (
    "Saved Project Models (artifacts/*.joblib)",
    "Stage-Comparison Demo Models (artifacts/live_pipeline/)",
)

HGB_RAW_INPUT_COLUMNS = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "Company",
    "CustomerType",
    "ADR",
]

GMM_RAW_INPUT_COLUMNS = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

HDBSCAN_RAW_INPUT_COLUMNS = [
    "LeadTime",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "Company",
    "CustomerType",
]


def _clip_nonnegative(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0, None)


def _id_to_category(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    try:
        num = float(value)
        if num.is_integer():
            return str(int(num))
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate DataPreprocessing.py cleaning for training without plotting side effects."""
    hotel = df.copy()
    hotel = hotel.drop_duplicates().reset_index(drop=True)
    if "IsCanceled" in hotel.columns:
        hotel["IsCanceled"] = pd.to_numeric(hotel["IsCanceled"], errors="coerce")
        hotel = hotel.dropna(subset=["IsCanceled"]).reset_index(drop=True)
        hotel["IsCanceled"] = hotel["IsCanceled"].astype(int)
    for col in hotel.select_dtypes(include=["object", "string", "category"]).columns:
        hotel[col] = hotel[col].astype("object").where(hotel[col].notna(), np.nan)
        hotel[col] = hotel[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    for col in ("Agent", "Company"):
        if col in hotel.columns:
            hotel[col] = hotel[col].map(_id_to_category)
    return hotel


def clean_dataframe_for_inference(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text and ID fields at prediction time without dropping or reordering any rows."""
    hotel = df.copy()
    for col in hotel.select_dtypes(include=["object", "string", "category"]).columns:
        hotel[col] = hotel[col].astype("object").where(hotel[col].notna(), np.nan)
        hotel[col] = hotel[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    for col in ("Agent", "Company"):
        if col in hotel.columns:
            hotel[col] = hotel[col].map(_id_to_category)
    return hotel


def _ensure_engineered_totals(data: pd.DataFrame) -> pd.DataFrame:
    """Safely add TotalNights / TotalGuests without dropping rows."""
    out = data.copy()
    if "StaysInWeekendNights" in out.columns and "StaysInWeekNights" in out.columns:
        weekend = pd.to_numeric(out["StaysInWeekendNights"], errors="coerce").fillna(0)
        week = pd.to_numeric(out["StaysInWeekNights"], errors="coerce").fillna(0)
        computed_nights = weekend + week
        if "TotalNights" in out.columns:
            out["TotalNights"] = pd.to_numeric(out["TotalNights"], errors="coerce").fillna(computed_nights)
        else:
            out["TotalNights"] = computed_nights
    if "Adults" in out.columns or "Children" in out.columns or "Babies" in out.columns:
        adults = pd.to_numeric(out.get("Adults", 0), errors="coerce").fillna(0)
        children = pd.to_numeric(out.get("Children", 0), errors="coerce").fillna(0)
        babies = pd.to_numeric(out.get("Babies", 0), errors="coerce").fillna(0)
        computed_guests = adults + children + babies
        if "TotalGuests" in out.columns:
            out["TotalGuests"] = pd.to_numeric(out["TotalGuests"], errors="coerce").fillna(computed_guests)
        else:
            out["TotalGuests"] = computed_guests
    return out


def prepare_features_for_inference(
    df: pd.DataFrame,
    task: str,
    preprocess_stage: str,
    input_columns: list[str],
) -> pd.DataFrame:
    """Prepare inference feature matrix without dropping any rows (safe for batch CSVs)."""
    data = df.copy()
    if task == "Clustering" and preprocess_stage == "After Preprocessing":
        data = _ensure_engineered_totals(data)
    return data.reindex(columns=input_columns)


def prepare_hgb_features_for_inference(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate HistGradientBoostingClassification.build_features() without dropping rows."""
    X = clean_dataframe_for_inference(df)
    drop_cols = [c for c in ["IsCanceled"] + LEAKAGE_AND_POST_BOOKING if c in X.columns]
    X = X.drop(columns=drop_cols)

    categorical_columns = X.select_dtypes(include=["object", "string", "category"]).columns
    for column in categorical_columns:
        values = X[column].astype("string").str.strip()
        values = values.mask(values.isin(["NULL", "nan", "None", ""]))
        X[column] = values.astype(object).where(values.notna(), np.nan)

    if "ArrivalDateMonth" in X.columns:
        month_vals = X.pop("ArrivalDateMonth")
        mapped = month_vals.map(MONTH_NUMBERS)
        if "ArrivalMonthNum" in X.columns:
            X["ArrivalMonthNum"] = pd.to_numeric(X["ArrivalMonthNum"], errors="coerce").fillna(mapped)
        else:
            X["ArrivalMonthNum"] = mapped
    elif "ArrivalMonthNum" not in X.columns:
        X["ArrivalMonthNum"] = np.nan

    X = _ensure_engineered_totals(X)

    if "Agent" in X.columns:
        X["HasAgent"] = X["Agent"].notna().astype(int)
    else:
        X["HasAgent"] = 0
    if "Company" in X.columns:
        X["HasCompany"] = X["Company"].notna().astype(int)
    else:
        X["HasCompany"] = 0

    prev_cancel = pd.to_numeric(X.get("PreviousCancellations", 0), errors="coerce").fillna(0)
    prev_not_cancel = pd.to_numeric(X.get("PreviousBookingsNotCanceled", 0), errors="coerce").fillna(0)
    previous_bookings = prev_cancel + prev_not_cancel
    X["PrevCancelRatio"] = (prev_cancel / previous_bookings.replace(0, np.nan)).fillna(0)

    adr = pd.to_numeric(X.get("ADR", np.nan), errors="coerce")
    lead_time = pd.to_numeric(X.get("LeadTime", np.nan), errors="coerce")
    total_nights = pd.to_numeric(X.get("TotalNights", np.nan), errors="coerce")

    X["TotalEstRevenue"] = adr * total_nights
    X["LeadTimePerNight"] = lead_time / (total_nights + 1)
    return X


def load_raw_dataset() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH)


def load_clean_dataset() -> pd.DataFrame:
    """Load H2_clean.pkl with safe fallback to H2.csv if pickle/NumPy versions differ."""
    if CLEAN_PATH.is_file():
        try:
            return pd.read_pickle(CLEAN_PATH)
        except Exception:
            pass
    return clean_raw_dataframe(load_raw_dataset())


def get_task_features_and_target(
    df: pd.DataFrame,
    task: str,
    preprocess_stage: str,
) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    """Build feature matrix X and target y matching existing project conventions (training only)."""
    data = df.copy()
    if task == "Regression":
        if "ADR" in data.columns:
            data = data[data["ADR"].between(ADR_MIN, ADR_MAX)].reset_index(drop=True)
        drop_cols = ["ADR", "IsCanceled"] + LEAKAGE_AND_POST_BOOKING
        y = data["ADR"].astype(float) if "ADR" in data.columns else None
        X = data.drop(columns=[c for c in drop_cols if c in data.columns])
    elif task == "Classification":
        drop_cols = ["IsCanceled"] + LEAKAGE_AND_POST_BOOKING
        y = data["IsCanceled"].astype(int) if "IsCanceled" in data.columns else None
        X = data.drop(columns=[c for c in drop_cols if c in data.columns])
    elif task == "Clustering":
        drop_cols = ["IsCanceled", "ADR"] + LEAKAGE_AND_POST_BOOKING
        X = data.drop(columns=[c for c in drop_cols if c in data.columns])
        if preprocess_stage == "After Preprocessing":
            X = _ensure_engineered_totals(X)
        y = None
    else:
        raise ValueError(f"Unsupported task: {task}")
    return X, y


class StagePreprocessor(BaseEstimator, TransformerMixin):
    """Handles both 'Before Preprocessing' (raw minimal encoding) and 'After Preprocessing'."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.transformer_: Optional[ColumnTransformer] = None
        self.feature_names_in_: list[str] = []
        self.feature_names_out_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> "StagePreprocessor":
        self.feature_names_in_ = list(X.columns)
        num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
        cat_cols = [c for c in X.columns if c not in num_cols]

        if self.stage == "Before Preprocessing":
            self.transformer_ = ColumnTransformer(
                [
                    ("num", SimpleImputer(strategy="constant", fill_value=0), num_cols),
                    (
                        "cat",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
                                (
                                    "ord",
                                    OrdinalEncoder(
                                        handle_unknown="use_encoded_value",
                                        unknown_value=-1,
                                    ),
                                ),
                            ]
                        ),
                        cat_cols,
                    ),
                ],
                remainder="drop",
            )
        else:
            skewed = [c for c in SKEWED_COLS if c in num_cols]
            other_num = [c for c in num_cols if c not in skewed]
            transformers = []
            if other_num:
                transformers.append(
                    (
                        "num",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler()),
                            ]
                        ),
                        other_num,
                    )
                )
            if skewed:
                transformers.append(
                    (
                        "skewed",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="median")),
                                ("clip", FunctionTransformer(_clip_nonnegative, feature_names_out="one-to-one")),
                                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                ("scaler", StandardScaler()),
                            ]
                        ),
                        skewed,
                    )
                )
            if cat_cols:
                transformers.append(
                    (
                        "cat",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                                (
                                    "ohe",
                                    OneHotEncoder(
                                        handle_unknown="infrequent_if_exist",
                                        min_frequency=30,
                                        sparse_output=False,
                                    ),
                                ),
                            ]
                        ),
                        cat_cols,
                    )
                )
            self.transformer_ = ColumnTransformer(transformers, remainder="drop")

        self.transformer_.fit(X)
        try:
            self.feature_names_out_ = list(self.transformer_.get_feature_names_out())
        except Exception:
            out = self.transformer_.transform(X.iloc[:1])
            self.feature_names_out_ = [f"feat_{i}" for i in range(out.shape[1])]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.transformer_ is None:
            raise RuntimeError("StagePreprocessor must be fitted first.")
        aligned = X.reindex(columns=self.feature_names_in_)
        arr = self.transformer_.transform(aligned)
        if hasattr(arr, "toarray"):
            arr = arr.toarray()
        return pd.DataFrame(arr, columns=self.feature_names_out_, index=X.index)


class TransductiveClusterWrapper(BaseEstimator):
    """Adds live predict() + distance info to DBSCAN and HDBSCAN via nearest-neighbor assignment."""

    def __init__(self, clusterer: Any, n_neighbors: int = 5) -> None:
        self.clusterer = clusterer
        self.n_neighbors = n_neighbors
        self.knn_: Optional[KNeighborsClassifier] = None
        self.nn_: Optional[NearestNeighbors] = None
        self.labels_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y=None) -> "TransductiveClusterWrapper":
        arr = np.asarray(X, dtype=float)
        self.labels_ = self.clusterer.fit_predict(arr)
        self.knn_ = KNeighborsClassifier(n_neighbors=min(self.n_neighbors, max(1, len(arr))))
        self.knn_.fit(arr, self.labels_)
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(arr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.knn_.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.knn_.predict_proba(np.asarray(X, dtype=float))

    def nearest_distance(self, X: np.ndarray) -> np.ndarray:
        dists, _ = self.nn_.kneighbors(np.asarray(X, dtype=float), n_neighbors=1)
        return dists[:, 0]


@dataclass(frozen=True)
class SavedModelSpec:
    key: str
    display_name: str
    task: str
    artifact_stem: str
    source_script: str
    target_description: str
    comparison_model_name: Optional[str] = None
    form_input_columns: Optional[tuple[str, ...]] = None
    feature_mode: str = "standard"


SAVED_MODEL_SPECS: dict[str, SavedModelSpec] = {
    "saved_clf_histgb": SavedModelSpec(
        "saved_clf_histgb",
        "HistGradientBoosting Classifier",
        "Classification",
        "hotel_cancellation_histgradientboosting",
        "src/classification/HistGradientBoostingClassification.py",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        comparison_model_name="HistGradientBoosting",
        form_input_columns=tuple(HGB_RAW_INPUT_COLUMNS),
        feature_mode="hgb",
    ),
    "saved_clf_logistic": SavedModelSpec(
        "saved_clf_logistic",
        "Logistic Regression",
        "Classification",
        "hotel_cancellation_logistic",
        "src/classification/LogisticRegressionClassification.py",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        comparison_model_name="Logistic Regression",
    ),
    "saved_clf_adaboost": SavedModelSpec(
        "saved_clf_adaboost",
        "AdaBoost Classifier",
        "Classification",
        "hotel_cancellation_adaboost",
        "src/classification/AdaBoostClassifier.py",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        comparison_model_name="AdaBoost",
    ),
    "saved_clf_catboost": SavedModelSpec(
        "saved_clf_catboost",
        "CatBoost Classifier",
        "Classification",
        "hotel_cancellation_catboost",
        "src/classification/CatBoostClassification.py",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        comparison_model_name="CatBoost",
    ),
    "saved_clf_svm": SavedModelSpec(
        "saved_clf_svm",
        "SVM Classifier (SVC)",
        "Classification",
        "hotel_cancellation_svm",
        "src/classification/test_svm.py",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        comparison_model_name="SVM",
    ),
    "saved_reg_lightgbm": SavedModelSpec(
        "saved_reg_lightgbm",
        "LightGBM Regressor",
        "Regression",
        "hotel_adr_lightgbm",
        "src/regression/LightGBMRegression.py",
        "ADR (Average Daily Rate)",
        comparison_model_name="LightGBM",
    ),
    "saved_reg_xgboost": SavedModelSpec(
        "saved_reg_xgboost",
        "XGBoost Regressor",
        "Regression",
        "hotel_adr_xgboost",
        "src/regression/XGBoostRegression.py",
        "ADR (Average Daily Rate)",
        comparison_model_name="XGBoost",
    ),
    "saved_reg_rf": SavedModelSpec(
        "saved_reg_rf",
        "Random Forest Regressor",
        "Regression",
        "hotel_adr_random_forest",
        "src/regression/RandomForestRegression.py",
        "ADR (Average Daily Rate)",
        comparison_model_name="Random Forest",
    ),
    "saved_reg_extratrees": SavedModelSpec(
        "saved_reg_extratrees",
        "Extra Trees Regressor",
        "Regression",
        "hotel_adr_extra_trees",
        "src/regression/ExtraTreesRegressor.py",
        "ADR (Average Daily Rate)",
        comparison_model_name="Extra Trees",
    ),
    "saved_reg_knn": SavedModelSpec(
        "saved_reg_knn",
        "KNN Regressor",
        "Regression",
        "hotel_adr_knn",
        "src/regression/KNNRegression.py",
        "ADR (Average Daily Rate)",
        comparison_model_name="KNN",
    ),
    "saved_clu_hdbscan": SavedModelSpec(
        "saved_clu_hdbscan",
        "HDBSCAN (KNN Assignment)",
        "Clustering",
        "hotel_clustering_hdbscan",
        "src/clustering/HDBSCANClustering.py",
        "Cluster ID (-1 = Noise)",
        form_input_columns=tuple(HDBSCAN_RAW_INPUT_COLUMNS),
        feature_mode="hdbscan",
    ),
    "saved_clu_gmm": SavedModelSpec(
        "saved_clu_gmm",
        "Gaussian Mixture (GMM)",
        "Clustering",
        "hotel_gmm",
        "src/clustering/GMM_Clustering.py",
        "Cluster ID + Posterior Probabilities",
        form_input_columns=tuple(GMM_RAW_INPUT_COLUMNS),
        feature_mode="gmm",
    ),
    "saved_clu_kmeans": SavedModelSpec(
        "saved_clu_kmeans",
        "K-Means Clustering",
        "Clustering",
        "hotel_kmeans_experiment",
        "src/clustering/KMeansClustering.py",
        "Cluster ID (Booking Segment)",
        feature_mode="kmeans",
    ),
    "saved_clu_dbscan": SavedModelSpec(
        "saved_clu_dbscan",
        "DBSCAN (KNN Assignment)",
        "Clustering",
        "hotel_clustering_dbscan",
        "src/clustering/test_dbscan.py",
        "Cluster ID (-1 = Noise)",
        feature_mode="dbscan",
    ),
}


def saved_artifact_path(saved_key: str, version: str) -> Path:
    spec = SAVED_MODEL_SPECS[saved_key]
    return SAVED_ARTIFACT_DIR / f"{spec.artifact_stem}_{version.lower()}.joblib"


def list_available_saved_models(task: Optional[str] = None) -> dict[str, dict[str, Path]]:
    """Return {saved_key: {'Tuned': Path, 'Baseline': Path}} for saved .joblib files on disk."""
    available: dict[str, dict[str, Path]] = {}
    for key, spec in SAVED_MODEL_SPECS.items():
        if task is not None and spec.task != task:
            continue
        versions: dict[str, Path] = {}
        for version in ("Tuned", "Baseline"):
            path = saved_artifact_path(key, version)
            if path.is_file():
                versions[version] = path
        if versions:
            available[key] = versions
    return available


def _register_custom_unpickle_classes() -> None:
    """Expose script-local custom transformers on __main__ so saved .joblib files unpickle cleanly."""
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return
    if not hasattr(main_mod, "FrequencyEncoder"):
        try:
            from src.classification.HistGradientBoostingClassification import FrequencyEncoder

            setattr(main_mod, "FrequencyEncoder", FrequencyEncoder)
        except Exception:
            pass
    if not hasattr(main_mod, "CatBoostPreparer"):
        try:
            from src.classification.CatBoostClassification import CatBoostPreparer

            setattr(main_mod, "CatBoostPreparer", CatBoostPreparer)
        except Exception:
            pass


def _load_saved_model_metrics(spec: SavedModelSpec, version: str) -> dict[str, Any]:
    """Read official held-out metrics from outputs/ for a saved project artifact."""
    if spec.task in ("Classification", "Regression") and spec.comparison_model_name:
        comp_path = OUTPUT_DIR / "model_comparison.csv"
        if comp_path.is_file():
            df = pd.read_csv(comp_path)
            match = df[
                (df["task"] == spec.task)
                & (df["model"] == spec.comparison_model_name)
                & (df["version"].str.lower() == version.lower())
            ]
            if not match.empty:
                row = match.iloc[0].drop(labels=["task", "model", "version"], errors="ignore").dropna()
                return {
                    k: (int(v) if k in {"tn", "fp", "fn", "tp"} else round(float(v), 4))
                    for k, v in row.items()
                }
    elif spec.key == "saved_clu_hdbscan":
        path = OUTPUT_DIR / "clustering" / "hdbscan_summary.csv"
        if path.is_file():
            df = pd.read_csv(path)
            match = df[(df["features"] == "compact") & (df["model"].str.lower() == version.lower())]
            if not match.empty:
                row = match.iloc[0]
                return {
                    "features": str(row["features"]),
                    "clusters": int(row["clusters"]),
                    "noise_rate": round(float(row["noise"]), 4),
                    "silhouette_score": round(float(row["silhouette_score"]), 4),
                    "davies_bouldin_score": round(float(row["davies_bouldin_score"]), 4),
                }
    elif spec.key == "saved_clu_gmm":
        path = OUTPUT_DIR / "gmm_baseline_vs_tuned.csv"
        if path.is_file():
            df = pd.read_csv(path)
            match = df[df["stage"].str.lower() == version.lower()]
            if not match.empty:
                row = match.iloc[0]
                return {
                    "n_components": int(row["n_components"]),
                    "covariance_type": str(row["covariance_type"]),
                    "silhouette_score": round(float(row["silhouette_score"]), 4),
                    "davies_bouldin_score": round(float(row["davies_bouldin_score"]), 4),
                    "bic": round(float(row["bic"]), 2),
                }
    elif spec.key == "saved_clu_kmeans":
        path = OUTPUT_DIR / "kmeans_experiment" / "baseline_vs_tuned.csv"
        if path.is_file():
            df = pd.read_csv(path).rename(columns={"Unnamed: 0": "stage"})
            match = df[df["stage"].str.lower() == version.lower()]
            if not match.empty:
                row = match.iloc[0]
                return {
                    "k": int(row["k"]),
                    "silhouette": round(float(row["silhouette"]), 4),
                    "davies_bouldin": round(float(row["davies_bouldin"]), 4),
                    "inertia": round(float(row["inertia"]), 2),
                }
    return {}


def _patch_legacy_sklearn_estimators(obj: Any) -> None:
    """Fix SimpleImputer._fill_dtype mismatch when loading older scikit-learn .joblib files."""
    if isinstance(obj, SimpleImputer) and not hasattr(obj, "_fill_dtype"):
        if hasattr(obj, "statistics_"):
            obj._fill_dtype = obj.statistics_.dtype
    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            _patch_legacy_sklearn_estimators(step)
    if hasattr(obj, "transformers_"):
        for _, trans, _ in obj.transformers_:
            if trans not in ("drop", "passthrough"):
                _patch_legacy_sklearn_estimators(trans)



def load_saved_project_bundle(saved_key: str, version: str) -> Optional[dict[str, Any]]:
    """Load an official saved .joblib pipeline from artifacts/ into the unified bundle schema."""
    spec = SAVED_MODEL_SPECS[saved_key]
    path = saved_artifact_path(saved_key, version)
    if not path.is_file():
        return None

    _register_custom_unpickle_classes()
    model = joblib.load(path)
    _patch_legacy_sklearn_estimators(model)

    model_expected_cols: list[str] = []
    if hasattr(model, "feature_names_in_"):
        model_expected_cols = list(model.feature_names_in_)
    elif hasattr(model, "named_steps") and "prep" in model.named_steps and hasattr(model.named_steps["prep"], "feature_names_in_"):
        model_expected_cols = list(model.named_steps["prep"].feature_names_in_)

    if spec.form_input_columns is not None:
        input_columns = list(spec.form_input_columns)
    elif model_expected_cols:
        input_columns = list(model_expected_cols)
    else:
        input_columns = list(HGB_RAW_INPUT_COLUMNS)

    preprocessed_feature_count: Optional[int] = None
    if hasattr(model, "steps") and len(model.steps) >= 2:
        final_step = model.steps[-1][1]
        if hasattr(final_step, "n_features_in_"):
            preprocessed_feature_count = int(final_step.n_features_in_)

    return {
        "mode": "saved_project_model",
        "model_key": saved_key,
        "version": version,
        "display_name": f"{spec.display_name} ({version})",
        "task": spec.task,
        "source_script": spec.source_script,
        "artifact_path": str(path.relative_to(PROJECT_DIR)),
        "feature_mode": spec.feature_mode,
        "preprocess_stage": "Built-in (Saved Pipeline)",
        "dimred_stage": "Built-in (Saved Pipeline)",
        "input_columns": input_columns,
        "model_expected_columns": model_expected_cols,
        "preprocessed_feature_count": preprocessed_feature_count if preprocessed_feature_count is not None else len(input_columns),
        "model_input_feature_count": preprocessed_feature_count if preprocessed_feature_count is not None else len(input_columns),
        "preprocessor": None,
        "dimred": None,
        "model": model,
        "metrics": _load_saved_model_metrics(spec, version),
    }


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    task: str
    source_script: str
    target_description: str
    builder: Callable[[], Any]
    max_train_rows: Optional[int] = None


def _build_catboost():
    try:
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=200, random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False)
    except ImportError as exc:
        raise ImportError("Install 'catboost' (pip install catboost) to train CatBoost.") from exc


def _build_lightgbm():
    try:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1)
    except ImportError as exc:
        raise ImportError("Install 'lightgbm' (pip install lightgbm) to train LightGBM.") from exc


def _build_xgboost():
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=RANDOM_STATE, n_jobs=-1)
    except ImportError as exc:
        raise ImportError("Install 'xgboost' (pip install xgboost) to train XGBoost.") from exc


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "clf_logistic": ModelSpec(
        "clf_logistic", "Logistic Regression [Demo]", "Classification",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/classification/LogisticRegressionClassification.py)",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        lambda: LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_STATE),
    ),
    "clf_adaboost": ModelSpec(
        "clf_adaboost", "AdaBoost Classifier [Demo]", "Classification",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/classification/AdaBoostClassifier.py)",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        lambda: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
            n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE,
        ),
    ),
    "clf_histgb": ModelSpec(
        "clf_histgb", "HistGradientBoosting Classifier [Demo]", "Classification",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/classification/HistGradientBoostingClassification.py)",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        lambda: HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE),
    ),
    "clf_catboost": ModelSpec(
        "clf_catboost", "CatBoost Classifier [Demo]", "Classification",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/classification/CatBoostClassification.py)",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        _build_catboost,
    ),
    "clf_svm": ModelSpec(
        "clf_svm", "SVM Classifier (SVC) [Demo]", "Classification",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/classification/test_svm.py)",
        "IsCanceled (0=Not Canceled, 1=Canceled)",
        lambda: SVC(C=4.0, probability=True, random_state=RANDOM_STATE),
        max_train_rows=10000,
    ),
    "reg_lightgbm": ModelSpec(
        "reg_lightgbm", "LightGBM Regressor [Demo]", "Regression",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/regression/LightGBMRegression.py)",
        "ADR (Average Daily Rate)",
        _build_lightgbm,
    ),
    "reg_xgboost": ModelSpec(
        "reg_xgboost", "XGBoost Regressor [Demo]", "Regression",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/regression/XGBoostRegression.py)",
        "ADR (Average Daily Rate)",
        _build_xgboost,
    ),
    "reg_rf": ModelSpec(
        "reg_rf", "Random Forest Regressor [Demo]", "Regression",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/regression/RandomForestRegression.py)",
        "ADR (Average Daily Rate)",
        lambda: RandomForestRegressor(n_estimators=120, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
    ),
    "reg_extratrees": ModelSpec(
        "reg_extratrees", "Extra Trees Regressor [Demo]", "Regression",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/regression/ExtraTreesRegressor.py)",
        "ADR (Average Daily Rate)",
        lambda: ExtraTreesRegressor(n_estimators=120, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1),
    ),
    "reg_knn": ModelSpec(
        "reg_knn", "KNN Regressor [Demo]", "Regression",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/regression/KNNRegression.py)",
        "ADR (Average Daily Rate)",
        lambda: KNeighborsRegressor(n_neighbors=11, weights="distance", n_jobs=-1),
        max_train_rows=20000,
    ),
    "reg_svr": ModelSpec(
        "reg_svr", "SVR Regressor [Demo]", "Regression",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/regression/test_svr.py)",
        "ADR (Average Daily Rate)",
        lambda: SVR(C=10.0),
        max_train_rows=10000,
    ),
    "clu_kmeans": ModelSpec(
        "clu_kmeans", "K-Means Clustering [Demo]", "Clustering",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/clustering/KMeansClustering.py)",
        "Cluster ID (Booking Segment)",
        lambda: KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE),
    ),
    "clu_gmm": ModelSpec(
        "clu_gmm", "Gaussian Mixture (GMM) [Demo]", "Clustering",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/clustering/GMM_Clustering.py)",
        "Cluster ID + Posterior Probabilities",
        lambda: GaussianMixture(n_components=4, covariance_type="diag", random_state=RANDOM_STATE),
    ),
    "clu_hdbscan": ModelSpec(
        "clu_hdbscan", "HDBSCAN (KNN Assignment) [Demo]", "Clustering",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/clustering/HDBSCANClustering.py)",
        "Cluster ID (-1 = Noise)",
        lambda: TransductiveClusterWrapper(HDBSCAN(min_cluster_size=250, min_samples=25)),
        max_train_rows=10000,
    ),
    "clu_dbscan": ModelSpec(
        "clu_dbscan", "DBSCAN (KNN Assignment) [Demo]", "Clustering",
        "src/pipeline/stage_manager.py (Stage-Comparison Demo; reference: src/clustering/test_dbscan.py)",
        "Cluster ID (-1 = Noise)",
        lambda: TransductiveClusterWrapper(DBSCAN(eps=1.5, min_samples=10)),
        max_train_rows=8000,
    ),
}


def validate_stage_compatibility(spec: ModelSpec, preprocess_stage: str, dimred_stage: str) -> tuple[bool, str]:
    """Safeguard against mathematically invalid or incompatible stage combinations."""
    if dimred_stage == "After LDA" and spec.task != "Classification":
        return (
            False,
            f"LDA is a supervised classification projection and requires discrete class labels. "
            f"It is incompatible with {spec.task} model '{spec.display_name}'. "
            f"Select 'None (Before PCA/LDA)' or 'After PCA' instead.",
        )
    return True, "Compatible"


def artifact_path(model_key: str, preprocess_stage: str, dimred_stage: str) -> Path:
    p_slug = "before_prep" if preprocess_stage == "Before Preprocessing" else "after_prep"
    d_slug = {
        "None (Before PCA/LDA)": "none",
        "After PCA": "pca",
        "After LDA": "lda",
    }[dimred_stage]
    return ARTIFACT_ROOT / f"{model_key}__{p_slug}__{d_slug}.joblib"


def train_and_save_bundle(
    model_key: str,
    preprocess_stage: str,
    dimred_stage: str,
    pca_n_components: float | int = 0.95,
) -> dict[str, Any]:
    """Fit stage-comparison demo preprocessor, optional PCA/LDA, and estimator without leakage; save bundle."""
    spec = MODEL_REGISTRY[model_key]
    ok, msg = validate_stage_compatibility(spec, preprocess_stage, dimred_stage)
    if not ok:
        raise ValueError(msg)

    df = load_raw_dataset() if preprocess_stage == "Before Preprocessing" else load_clean_dataset()
    X, y = get_task_features_and_target(df, spec.task, preprocess_stage)

    if spec.max_train_rows and len(X) > spec.max_train_rows:
        if spec.task == "Classification" and y is not None:
            X, _, y, _ = train_test_split(
                X, y, train_size=spec.max_train_rows, stratify=y, random_state=RANDOM_STATE
            )
        else:
            idx = np.random.default_rng(RANDOM_STATE).choice(len(X), size=spec.max_train_rows, replace=False)
            X = X.iloc[idx].reset_index(drop=True)
            y = y.iloc[idx].reset_index(drop=True) if y is not None else None

    if spec.task == "Classification":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
        )
    elif spec.task == "Regression":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=RANDOM_STATE
        )
    else:
        X_train, X_test, y_train, y_test = X, X.iloc[: min(3000, len(X))], None, None

    preprocessor = StagePreprocessor(stage=preprocess_stage).fit(X_train)
    Z_train = preprocessor.transform(X_train)
    Z_test = preprocessor.transform(X_test)

    dimred: Optional[Any] = None
    if dimred_stage == "After PCA":
        dimred = HotelPCATransformer(n_components=pca_n_components, scale=(preprocess_stage == "Before Preprocessing"))
        Z_train = dimred.fit_transform(Z_train)
        Z_test = dimred.transform(Z_test)
    elif dimred_stage == "After LDA":
        dimred = HotelLDATransformer(n_components=None, scale=(preprocess_stage == "Before Preprocessing"))
        Z_train = dimred.fit_transform(Z_train, y_train)
        Z_test = dimred.transform(Z_test)

    model = spec.builder()
    if spec.task == "Clustering":
        model.fit(Z_train.to_numpy(dtype=float))
        preds = model.predict(Z_test.to_numpy(dtype=float))
        unique = np.unique(preds[preds >= 0])
        sil = float(silhouette_score(Z_test.to_numpy(dtype=float), preds)) if len(unique) > 1 else float("nan")
        eval_metrics = {"Clusters": int(len(unique)), "Silhouette": round(sil, 4)}
    elif spec.task == "Classification":
        model.fit(Z_train.to_numpy(dtype=float), y_train)
        preds = model.predict(Z_test.to_numpy(dtype=float))
        probs = model.predict_proba(Z_test.to_numpy(dtype=float))[:, 1] if hasattr(model, "predict_proba") else None
        eval_metrics = {
            "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, probs)), 4) if probs is not None else None,
        }
    else:
        model.fit(Z_train.to_numpy(dtype=float), y_train)
        preds = model.predict(Z_test.to_numpy(dtype=float))
        eval_metrics = {
            "MAE": round(float(mean_absolute_error(y_test, preds)), 4),
            "RMSE": round(float(root_mean_squared_error(y_test, preds)), 4),
            "R2": round(float(r2_score(y_test, preds)), 4),
        }

    bundle = {
        "mode": "demo_stage_model",
        "model_key": model_key,
        "display_name": spec.display_name,
        "task": spec.task,
        "source_script": spec.source_script,
        "preprocess_stage": preprocess_stage,
        "dimred_stage": dimred_stage,
        "input_columns": list(X_train.columns),
        "preprocessed_feature_count": len(preprocessor.feature_names_out_),
        "model_input_feature_count": Z_train.shape[1],
        "preprocessor": preprocessor,
        "dimred": dimred,
        "model": model,
        "metrics": eval_metrics,
    }
    path = artifact_path(model_key, preprocess_stage, dimred_stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load_or_train_bundle(
    model_key: str,
    preprocess_stage: str,
    dimred_stage: str,
    auto_train: bool = False,
) -> Optional[dict[str, Any]]:
    path = artifact_path(model_key, preprocess_stage, dimred_stage)
    if path.is_file():
        bundle = joblib.load(path)
        bundle.setdefault("mode", "demo_stage_model")
        if model_key in MODEL_REGISTRY:
            bundle["display_name"] = MODEL_REGISTRY[model_key].display_name
            bundle["source_script"] = MODEL_REGISTRY[model_key].source_script
        return bundle
    if auto_train:
        return train_and_save_bundle(model_key, preprocess_stage, dimred_stage)
    return None


def _extract_saved_pipeline_transformed(model: Any, X_model: pd.DataFrame) -> pd.DataFrame:
    """Best-effort extraction of the saved pipeline's internal preprocessed feature table."""
    if not hasattr(model, "steps") or len(model.steps) < 2:
        return X_model.copy()
    try:
        prep_pipeline = Pipeline(model.steps[:-1])
        transformed = prep_pipeline.transform(X_model)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        if isinstance(transformed, pd.DataFrame):
            return transformed
        try:
            cols = list(prep_pipeline.get_feature_names_out())
        except Exception:
            cols = [f"feat_{i}" for i in range(transformed.shape[1])]
        return pd.DataFrame(transformed, columns=cols, index=X_model.index)
    except Exception:
        return X_model.copy()


def _predict_saved_project_model(bundle: dict[str, Any], raw_row_df: pd.DataFrame) -> dict[str, Any]:
    """Run row-preserving inference on a saved project .joblib pipeline."""
    model = bundle["model"]
    task = bundle["task"]
    feature_mode = bundle.get("feature_mode", "standard")

    if feature_mode == "hgb":
        X_model = prepare_hgb_features_for_inference(raw_row_df)
    else:
        cleaned = clean_dataframe_for_inference(raw_row_df)
        if feature_mode in {"hdbscan", "gmm", "kmeans", "dbscan"}:
            cleaned = _ensure_engineered_totals(cleaned)
        expected_cols = bundle.get("model_expected_columns") or bundle["input_columns"]
        X_model = cleaned.reindex(columns=expected_cols)

    stage_before = raw_row_df.reindex(columns=bundle["input_columns"])
    stage_after_prep = _extract_saved_pipeline_transformed(model, X_model)

    result: dict[str, Any] = {
        "stage_before_preprocessing": stage_before,
        "stage_after_preprocessing": stage_after_prep,
        "stage_after_dimred": stage_after_prep,
    }

    if task == "Classification":
        pred = model.predict(X_model)
        result["prediction"] = pred
        if hasattr(model, "predict_proba"):
            result["probabilities"] = model.predict_proba(X_model)
            result["classes"] = list(getattr(model, "classes_", [0, 1]))
    elif task == "Regression":
        result["prediction"] = model.predict(X_model)
    else:
        pred = model.predict(X_model)
        result["prediction"] = pred
        if hasattr(model, "predict_proba"):
            result["probabilities"] = model.predict_proba(X_model)
            if hasattr(model, "classes_"):
                result["classes"] = list(model.classes_)
        if hasattr(model, "transform"):
            try:
                result["centroid_distances"] = model.transform(X_model)
            except Exception:
                pass
        if hasattr(model, "nearest_distance"):
            try:
                result["nearest_distance"] = model.nearest_distance(X_model)
            except Exception:
                pass

    return result


def predict_with_trace(bundle: dict[str, Any], raw_row_df: pd.DataFrame) -> dict[str, Any]:
    """Run live prediction and return intermediate frames without dropping any rows."""
    if bundle.get("mode") == "saved_project_model":
        return _predict_saved_project_model(bundle, raw_row_df)

    stage_before = raw_row_df.copy()
    if bundle["preprocess_stage"] == "After Preprocessing":
        cleaned = clean_dataframe_for_inference(stage_before)
    else:
        cleaned = stage_before.copy()

    X_aligned = prepare_features_for_inference(
        cleaned,
        bundle["task"],
        bundle["preprocess_stage"],
        bundle["input_columns"],
    )
    stage_after_prep = bundle["preprocessor"].transform(X_aligned)

    if bundle["dimred"] is not None:
        stage_after_dimred = bundle["dimred"].transform(stage_after_prep)
    else:
        stage_after_dimred = stage_after_prep.copy()

    X_model = stage_after_dimred.to_numpy(dtype=float)
    model = bundle["model"]
    task = bundle["task"]

    result: dict[str, Any] = {
        "stage_before_preprocessing": X_aligned,
        "stage_after_preprocessing": stage_after_prep,
        "stage_after_dimred": stage_after_dimred,
    }

    if task == "Classification":
        pred = model.predict(X_model)
        result["prediction"] = pred
        if hasattr(model, "predict_proba"):
            result["probabilities"] = model.predict_proba(X_model)
            result["classes"] = list(getattr(model, "classes_", [0, 1]))
    elif task == "Regression":
        result["prediction"] = model.predict(X_model)
    else:
        pred = model.predict(X_model)
        result["prediction"] = pred
        if hasattr(model, "transform"):
            result["centroid_distances"] = model.transform(X_model)
        elif hasattr(model, "predict_proba"):
            result["probabilities"] = model.predict_proba(X_model)
        if hasattr(model, "nearest_distance"):
            result["nearest_distance"] = model.nearest_distance(X_model)

    return result
