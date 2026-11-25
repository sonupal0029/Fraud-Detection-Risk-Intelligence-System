"""Exploratory data analysis on the TRAINING split only.

We never explore validation/test data to make modelling decisions, otherwise their
information leaks into our choices.

Run:  python -m src.analysis.eda
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.exceptions import DataValidationError
from src.common.logger import get_logger

logger = get_logger(__name__)


def run_eda() -> None:
    cfg = load_config()
    train_path = cfg["paths"]["processed_dir"] / "train.csv"
    if not train_path.exists():
        raise DataValidationError(f"{train_path} not found. Run: python -m src.data.build_dataset")
    fig_dir = cfg["paths"]["reports_dir"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_path, parse_dates=["timestamp"])
    fraud, legit = df[df["is_fraud"] == 1], df[df["is_fraud"] == 0]

    logger.info("Shape: %s | customers: %d", df.shape, df["customer_id"].nunique())
    logger.info("Missing values per column (should be 0 after cleaning):\n%s",
                df.isna().sum()[lambda s: s > 0].to_string() or "none")
    logger.info("Class balance:\n%s", df["is_fraud"].value_counts().to_string())
    logger.info("Fraud rate: %.3f%%  | 'always predict legit' accuracy would be %.3f%%",
                100 * df["is_fraud"].mean(), 100 * (1 - df["is_fraud"].mean()))
    logger.info("Amount (INR) summary by class:\n%s",
                df.groupby("is_fraud")["amount_inr"].describe().round(2).to_string())

    signals = ["is_new_device", "is_new_payee", "is_new_city", "is_night", "is_cold_start"]
    rates = pd.DataFrame({s: df.groupby(s)["is_fraud"].mean().mul(100) for s in signals}).T
    rates.columns = [f"fraud_rate_pct_when_{c}" for c in rates.columns]
    logger.info("Fraud rate (%%) by behavioural flag:\n%s", rates.round(3).to_string())
    logger.info("Fraud rows by simulated scenario:\n%s", fraud["fraud_scenario"].value_counts().to_string())

    corr = df[["amount_to_avg_ratio", "txn_count_last_1h", "time_since_last_txn_sec",
               "log_amount", "is_fraud"]].corr()["is_fraud"].drop("is_fraud").round(3)
    logger.info("Correlation with is_fraud:\n%s", corr.to_string())

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    counts = df["is_fraud"].value_counts().sort_index()
    ax[0, 0].bar(["Legitimate", "Fraud"], counts.values, color=["#4C78A8", "#E45756"])
    ax[0, 0].set_yscale("log"); ax[0, 0].set_title("Class balance (log scale)")
    for x, v in enumerate(counts.values):
        ax[0, 0].text(x, v, f"{v:,}", ha="center", va="bottom")

    bins = np.logspace(0, np.log10(df["amount_inr"].max() + 1), 40)
    ax[0, 1].hist(legit["amount_inr"], bins=bins, alpha=0.6, density=True, label="Legitimate")
    ax[0, 1].hist(fraud["amount_inr"], bins=bins, alpha=0.6, density=True, label="Fraud", color="#E45756")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_title("Amount distribution (INR, log x)"); ax[0, 1].legend()

    by_hour = df.groupby("hour")["is_fraud"].mean() * 100
    ax[1, 0].bar(by_hour.index, by_hour.values, color="#F58518")
    ax[1, 0].set_title("Fraud rate by hour (%)"); ax[1, 0].set_xlabel("Hour of day")

    ratio_clip = df["amount_to_avg_ratio"].clip(upper=20)
    ax[1, 1].hist(ratio_clip[df["is_fraud"] == 0], bins=40, alpha=0.6, density=True, label="Legitimate")
    ax[1, 1].hist(ratio_clip[df["is_fraud"] == 1], bins=40, alpha=0.6, density=True, label="Fraud", color="#E45756")
    ax[1, 1].set_title("Amount / customer's prior average (clipped at 20)"); ax[1, 1].legend()

    fig.tight_layout()
    out = fig_dir / "eda_overview.png"
    fig.savefig(out, dpi=120)
    logger.info("Saved figure: %s", out)


if __name__ == "__main__":
    run_eda()
