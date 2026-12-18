"""Dedicated LDA dimensionality-reduction module for Hotel_ML."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class HotelLDATransformer:
    """Leak-free supervised LDA wrapper with safe class-count component capping."""

    def __init__(
        self,
        n_components: Optional[int] = None,
        scale: bool = True,
    ) -> None:
        self.n_components = n_components
        self.scale = scale
        self.pipeline_: Optional[Pipeline] = None
        self.input_feature_names_: list[str] = []
        self.output_feature_names_: list[str] = []
        self.classes_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def _to_array(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> "HotelLDATransformer":
        """Fit imputer, optional scaler, and LDA on training data + class labels."""
        if y is None:
            raise ValueError("LDA requires class labels 'y' during fit().")

        y_arr = np.asarray(y)
        unique_classes = np.unique(y_arr)
        n_classes = len(unique_classes)
        if n_classes < 2:
            raise ValueError(f"LDA requires at least 2 classes; found {n_classes}.")

        if isinstance(X, pd.DataFrame):
            self.input_feature_names_ = list(X.columns)
        else:
            self.input_feature_names_ = [f"f_{i}" for i in range(X.shape[1])]

        arr = self._to_array(X)
        max_components = min(arr.shape[1], n_classes - 1)
        resolved_components = (
            max_components if self.n_components is None else min(self.n_components, max_components)
        )
        resolved_components = max(1, resolved_components)

        steps = [("imputer", SimpleImputer(strategy="median"))]
        if self.scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=resolved_components)))

        self.pipeline_ = Pipeline(steps)
        self.pipeline_.fit(arr, y_arr)

        lda: LinearDiscriminantAnalysis = self.pipeline_.named_steps["lda"]
        self.classes_ = lda.classes_
        self.explained_variance_ratio_ = getattr(lda, "explained_variance_ratio_", None)
        self.output_feature_names_ = [f"LD{i + 1}" for i in range(resolved_components)]

        logger.info(
            "Fitted LDA: %d features, %d classes -> %d linear discriminant(s)",
            arr.shape[1],
            n_classes,
            resolved_components,
        )
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Project features onto fitted linear discriminants."""
        if self.pipeline_ is None:
            raise RuntimeError("HotelLDATransformer must be fitted before calling transform().")
        arr = self._to_array(X)
        transformed = self.pipeline_.transform(arr)
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(transformed, columns=self.output_feature_names_, index=index)

    def fit_transform(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def save_projection_plot(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        output_path: Union[str, Path],
    ) -> Path:
        """Save 1D histogram (binary) or 2D scatter (multi-class) of LDA projection."""
        Z = self.transform(X)
        y_arr = np.asarray(y)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 4))
        if Z.shape[1] == 1:
            for cls in np.unique(y_arr):
                ax.hist(Z.iloc[y_arr == cls, 0], bins=40, alpha=0.55, label=f"Class {cls}")
            ax.set_xlabel("LD1")
            ax.set_ylabel("Count")
            ax.set_title("LDA 1D Class Separation")
        else:
            for cls in np.unique(y_arr):
                mask = y_arr == cls
                ax.scatter(Z.iloc[mask, 0], Z.iloc[mask, 1], alpha=0.45, s=12, label=f"Class {cls}")
            ax.set_xlabel("LD1")
            ax.set_ylabel("LD2")
            ax.set_title("LDA 2D Projection")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HotelLDATransformer":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
