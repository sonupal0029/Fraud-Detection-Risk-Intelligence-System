"""Input preparation for neural anomaly models (framework-independent, so it is easy to test).

Neural networks are sensitive to feature scale and heavy tails. Two steps handle that:
  1. log1p on skewed, non-negative columns (amounts, counts, gaps)
  2. standardise (mean 0, std 1) using statistics from NORMAL TRAINING rows only
Then values are clipped to +/- `clip` so one extreme input cannot dominate the loss.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.common.exceptions import DataValidationError

LOG_COLUMNS = {"amount_inr", "cust_avg_amount_prior", "time_since_last_txn_sec", "amount_sum_last_24h",
               "cust_txn_count_prior", "txn_count_last_1h", "txn_count_last_24h"}


class AEPreprocessor:
    def __init__(self, clip: float = 10.0) -> None:
        self.clip = clip
        self.scaler = StandardScaler()
        self.columns_: list[str] = []
        self.log_cols_: list[str] = []

    def _logged(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns_].copy()
        for col in self.log_cols_:
            X[col] = np.log1p(X[col].clip(lower=0))
        return X.to_numpy(dtype=float)

    def fit(self, X_normal: pd.DataFrame) -> "AEPreprocessor":
        if X_normal.empty:
            raise DataValidationError("Cannot fit the preprocessor on zero rows.")
        self.columns_ = list(X_normal.columns)
        self.log_cols_ = [c for c in self.columns_ if c in LOG_COLUMNS]
        self.scaler.fit(self._logged(X_normal))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise DataValidationError(f"Missing columns at transform time: {missing}")
        Z = self.scaler.transform(self._logged(X))
        return np.clip(Z, -self.clip, self.clip).astype(np.float32)
