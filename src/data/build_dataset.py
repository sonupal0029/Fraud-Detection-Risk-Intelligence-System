"""End-to-end, reproducible data pipeline: raw CSV -> clean -> features -> time-based split.

Run:  python -m src.data.build_dataset            (generates raw data if missing)
      python -m src.data.build_dataset --regenerate
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.common.config import load_config
from src.common.exceptions import DataValidationError
from src.common.logger import get_logger
from src.data.generate_upi_data import generate_transactions
from src.data.validate import clean_transactions
from src.features.engineering import (ANALYSIS_ONLY_COLUMNS, FEATURE_COLUMNS, ID_COLUMNS,
                                      LABEL_COLUMN, build_features)

logger = get_logger(__name__)
RAW_FILENAME = "synthetic_upi_transactions.csv"


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float):
    """Split by TIME, never randomly: train on the past, validate and test on the future.

    A random split would let the model see tomorrow's fraud patterns while training,
    which overstates performance. Rows sharing a timestamp always stay together.
    """
    if not 0 < train_frac + val_frac < 1:
        raise DataValidationError("train_frac + val_frac must be between 0 and 1.")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(df)
    cut_train = df["timestamp"].iloc[int(n * train_frac)]
    cut_val = df["timestamp"].iloc[int(n * (train_frac + val_frac))]
    train = df[df["timestamp"] < cut_train]
    val = df[(df["timestamp"] >= cut_train) & (df["timestamp"] < cut_val)]
    test = df[df["timestamp"] >= cut_val]
    return train, val, test, cut_train, cut_val


def run(config_path: str | None = None, regenerate: bool = False) -> dict:
    cfg = load_config(config_path)
    paths, syn = cfg["paths"], cfg["synthetic"]
    raw_path = paths["raw_dir"] / RAW_FILENAME
    paths["raw_dir"].mkdir(parents=True, exist_ok=True)
    paths["processed_dir"].mkdir(parents=True, exist_ok=True)

    if regenerate or not raw_path.exists():
        logger.info("Generating simulated raw data (seed=%s)", syn["seed"])
        generate_transactions(syn["n_customers"], syn["n_days"], syn["start_date"], syn["fraud_rate"],
                              syn["seed"], syn["inject_quality_issues"]).to_csv(raw_path, index=False)

    raw = pd.read_csv(raw_path)
    clean, cleaning_report = clean_transactions(raw)
    featured = build_features(clean, cfg["features"]["min_history_txns"], cfg["features"]["max_gap_seconds"])

    train, val, test, cut_train, cut_val = time_split(featured, cfg["split"]["train_frac"], cfg["split"]["val_frac"])

    columns = ID_COLUMNS + ANALYSIS_ONLY_COLUMNS + FEATURE_COLUMNS + [LABEL_COLUMN]
    meta = {"data_source": "SIMULATED (synthetic) - not real bank or UPI transactions",
            "cleaning_report": cleaning_report, "feature_columns": FEATURE_COLUMNS,
            "cutoff_train_val": str(cut_train), "cutoff_val_test": str(cut_val), "splits": {}}
    for name, part in {"train": train, "val": val, "test": test}.items():
        part[columns].to_csv(paths["processed_dir"] / f"{name}.csv", index=False)
        n_fraud = int(part[LABEL_COLUMN].sum())
        meta["splits"][name] = {"rows": len(part), "frauds": n_fraud,
                                "fraud_rate_pct": round(100 * n_fraud / max(len(part), 1), 4)}
        if n_fraud < cfg["split"]["min_frauds_per_split"]:
            logger.warning("Split '%s' has only %d fraud rows; metrics will be unstable.", name, n_fraud)

    with (paths["processed_dir"] / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    logger.info("Split summary: %s", meta["splits"])
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/val/test datasets.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--regenerate", action="store_true", help="Regenerate the raw simulated data.")
    args = parser.parse_args()
    try:
        run(args.config, args.regenerate)
    except Exception:
        logger.exception("Dataset build failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
