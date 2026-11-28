"""Dataset adapters: each returns the same SplitData so training code is dataset-agnostic."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common.exceptions import DataValidationError
from src.common.logger import get_logger
from src.features.engineering import FEATURE_COLUMNS

logger = get_logger(__name__)
SPLITS = ("train", "val", "test")


@dataclass
class SplitData:
    name: str
    feature_names: list[str]
    X: dict[str, pd.DataFrame]
    y: dict[str, np.ndarray]
    amount: dict[str, np.ndarray]   # used for cost-based thresholds


def load_upi(cfg: dict) -> SplitData:
    """Simulated UPI data produced in Phase 2 (already time-split and feature-engineered)."""
    X, y, amt = {}, {}, {}
    for part in SPLITS:
        path = cfg["paths"]["processed_dir"] / f"{part}.csv"
        if not path.exists():
            raise DataValidationError(f"{path} missing. Run: python -m src.data.build_dataset")
        df = pd.read_csv(path)
        X[part], y[part], amt[part] = df[FEATURE_COLUMNS], df["is_fraud"].to_numpy(), df["amount_inr"].to_numpy()
    return SplitData("upi", FEATURE_COLUMNS, X, y, amt)


def load_creditcard(cfg: dict) -> SplitData:
    """ULB/Kaggle credit-card data (real but anonymised). Time-ordered split by the Time column."""
    path = cfg["models"]["creditcard_csv"]
    if not path.exists():
        raise DataValidationError(
            f"{path} not found. Download creditcard.csv from Kaggle (ULB 'Credit Card Fraud Detection') "
            "and place it in data/raw/.")
    df = pd.read_csv(path)
    needed = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise DataValidationError(f"creditcard.csv is missing columns: {missing}")

    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    logger.info("creditcard: %d rows, %d exact duplicates dropped, %d frauds", len(df), n_dupes, int(df["Class"].sum()))

    df["log_amount"] = np.log1p(df["Amount"])        # 'Time' is elapsed seconds, not used as a feature
    features = [f"V{i}" for i in range(1, 29)] + ["log_amount"]
    n = len(df)
    bounds = {"train": (0, int(n * 0.70)), "val": (int(n * 0.70), int(n * 0.85)), "test": (int(n * 0.85), n)}
    X, y, amt = {}, {}, {}
    for part, (lo, hi) in bounds.items():
        chunk = df.iloc[lo:hi]
        X[part], y[part], amt[part] = chunk[features], chunk["Class"].to_numpy(), chunk["Amount"].to_numpy()
    return SplitData("creditcard", features, X, y, amt)


def load_dataset(name: str, cfg: dict) -> SplitData:
    loaders = {"upi": load_upi, "creditcard": load_creditcard}
    if name not in loaders:
        raise DataValidationError(f"Unknown dataset '{name}'. Choose from {list(loaders)}")
    data = loaders[name](cfg)
    for part in SPLITS:
        logger.info("%s/%s: %d rows, %d frauds", name, part, len(data.y[part]), int(data.y[part].sum()))
    return data
