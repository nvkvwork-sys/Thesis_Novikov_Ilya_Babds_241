import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from lightgbm import LGBMRegressor


class SegmentAverageBaseline:

    def __init__(self):
        self._segment_means = {}
        self._global_mean = 0.0

    def _segment_key(self, row: pd.Series) -> tuple:
        parts = []
        for prefix in ["channel_", "country_", "platform_"]:
            active = [c for c in row.index if c.startswith(prefix) and row[c] == 1]
            parts.append(active[0] if active else f"{prefix}UNKNOWN")
        return tuple(parts)

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self._global_mean = float(np.mean(y))
        self._segment_means = {}
        for i in range(len(X)):
            key = self._segment_key(X.iloc[i])
            if key not in self._segment_means:
                self._segment_means[key] = []
            self._segment_means[key].append(y[i])
        self._segment_means = {k: np.mean(v) for k, v in self._segment_means.items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = []
        for i in range(len(X)):
            key = self._segment_key(X.iloc[i])
            preds.append(self._segment_means.get(key, self._global_mean))
        return np.array(preds)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self


AVAILABLE_MODELS = {
    "segment_avg": lambda: SegmentAverageBaseline(),
    "ols": lambda: LinearRegression(),
    "ridge": lambda: RidgeCV(
        alphas=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
        scoring="neg_mean_squared_error",
    ),
    "lightgbm": lambda: LGBMRegressor(
        num_leaves=63, learning_rate=0.05, n_estimators=500,
        random_state=42, verbose=-1,
    ),
}

def get_model(name: str):
    if name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model: {name}. Choose from {list(AVAILABLE_MODELS.keys())}")
    return AVAILABLE_MODELS[name]()
