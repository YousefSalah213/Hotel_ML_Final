
"""PCA module for Hotel_ML."""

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
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class HotelPCATransformer:

    def __init__(
        self,
        n_components: Union[int, float, None] = 0.955,
        scale: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.scale = scale
        self.random_state = random_state
        self.pipeline_: Optional[Pipeline] = None
        self.input_feature_names_: list[str] = []
        self.output_feature_names_: list[str] = []
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.cumulative_variance_ratio_: Optional[np.ndarray] = None

    def _to_array(self, X):
        return X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)

    def fit(self, X, y=None):
        self.input_feature_names_ = list(X.columns) if isinstance(X, pd.DataFrame) else [f"f_{i}" for i in range(X.shape[1])]

        arr = self._to_array(X)
        n_samples, n_features = arr.shape
        n_comp = min(self.n_components, n_samples, n_features) if isinstance(self.n_components, int) else self.n_components

        steps = [("imputer", SimpleImputer(strategy="median"))]
        if self.scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("pca", PCA(n_components=n_comp, random_state=self.random_state)))

        self.pipeline_ = Pipeline(steps).fit(arr)

        pca = self.pipeline_.named_steps["pca"]
        self.explained_variance_ratio_ = pca.explained_variance_ratio_
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        self.output_feature_names_ = [f"PC{i+1}" for i in range(pca.n_components_)]

        logger.info("PCA: %d -> %d components (%.2f%% variance)", n_features, pca.n_components_, self.cumulative_variance_ratio_[-1] * 100)
        return self

    def transform(self, X):
        if self.pipeline_ is None:
            raise RuntimeError("PCA must be fitted first.")

        result = self.pipeline_.transform(self._to_array(X))
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(result, columns=self.output_feature_names_, index=index)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def summary(self):
        if self.explained_variance_ratio_ is None:
            raise RuntimeError("PCA has not been fitted.")

        return pd.DataFrame({
            "component": self.output_feature_names_,
            "explained_variance_ratio": self.explained_variance_ratio_,
            "cumulative_variance_ratio": self.cumulative_variance_ratio_,
        })

    def save_scree_plot(self, output_path):
        df = self.summary()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        x = np.arange(1, len(df) + 1)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(x, df["explained_variance_ratio"], label="Individual")
        ax.plot(x, df["cumulative_variance_ratio"], marker="o", color="crimson", label="Cumulative")
        ax.set(xlabel="Principal Component", ylabel="Explained Variance Ratio", ylim=(0, 1.05))
        ax.set_title(f"PCA Explained Variance ({len(df)} components)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path):
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
