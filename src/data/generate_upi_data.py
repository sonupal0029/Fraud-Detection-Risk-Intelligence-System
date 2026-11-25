"""Synthetic UPI-style transaction generator.

IMPORTANT: everything produced here is SIMULATED. These are not real bank or UPI
transactions. Fraud patterns are injected by rules we wrote ourselves, so model
scores on this data say little about real-world performance.

Run:  python -m src.data.generate_upi_data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.logger import get_logger

logger = get_logger(__name__)

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
          "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow"]
TXN_TYPES = ["P2P", "P2M", "BILL_PAY"]
MERCHANT_CATEGORIES = ["grocery", "food", "fuel", "shopping", "travel", "entertainment"]
N_PAYEES = 5000
FRAUD_SCENARIOS = ["account_takeover", "social_engineering", "rapid_small_payments"]
FRAUD_SCENARIO_PROBS = [0.35, 0.45, 0.20]
AVG_ROWS_PER_EPISODE = 4.05  # 0.35*4.5 + 0.45*1.5 + 0.20*9 (used to size the fraud volume)
OUTPUT_COLUMNS = ["transaction_id", "customer_id", "timestamp", "amount_inr", "txn_type",
                  "merchant_category", "payee_id", "device_id", "city", "is_fraud", "fraud_scenario"]


def _make_customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Each customer gets a stable 'normal behaviour' profile."""
    return pd.DataFrame({
        "customer_id": [f"CUST{i:05d}" for i in range(n)],
        "avg_amount": np.clip(rng.lognormal(np.log(600), 0.8, n), 50, 8000),  # typical spend in INR
        "daily_rate": np.clip(rng.gamma(2.0, 0.75, n), 0.3, 6.0),            # txns per day
        "pref_hour": rng.choice([10, 13, 19, 21], n),                          # usual time of day
        "home_city": rng.choice(CITIES, n),
    })


def _legit_transactions(rng, i, cust, start64, n_days, payees, known_payees) -> pd.DataFrame | None:
    """Generate one customer's genuine history, with realistic variety (big purchases, travel)."""
    n = int(rng.poisson(cust.daily_rate * n_days))
    if n == 0:
        return None
    day = rng.integers(0, n_days, n)
    hour_sec = (rng.normal(cust.pref_hour, 3.0, n) % 24) * 3600
    offset = (day * 86_400 + hour_sec).astype("int64")
    timestamp = start64 + offset.astype("timedelta64[s]")

    amount = rng.lognormal(np.log(cust.avg_amount), 0.6, n)
    big = rng.random(n) < 0.02                       # genuine large purchases (hard negatives)
    amount[big] *= rng.uniform(5, 15, big.sum())
    amount = np.round(np.clip(amount, 1, None), 2)

    txn_type = rng.choice(TXN_TYPES, n, p=[0.45, 0.45, 0.10])
    category = np.where(txn_type == "P2P", "p2p_transfer",
                        np.where(txn_type == "BILL_PAY", "utilities",
                                 rng.choice(MERCHANT_CATEGORIES, n)))
    payee = np.where(rng.random(n) < 0.75, rng.choice(known_payees, n), rng.choice(payees, n))
    device = np.where(rng.random(n) < 0.97, f"DEV{i:05d}-A", f"DEV{i:05d}-B")
    city = np.where(rng.random(n) < 0.95, cust.home_city, rng.choice(CITIES, n))  # genuine travel

    return pd.DataFrame({
        "customer_id": cust.customer_id, "timestamp": timestamp, "amount_inr": amount,
        "txn_type": txn_type, "merchant_category": category, "payee_id": payee,
        "device_id": device, "city": city, "is_fraud": 0, "fraud_scenario": "none",
    })


def _fraud_episode(rng, scenario, i, cust, start64, n_days, payees, mule_pool) -> pd.DataFrame:
    """One burst of fraudulent activity against one customer."""
    day = int(rng.integers(3, n_days))               # leave a few days of genuine history first
    main_device = f"DEV{i:05d}-A"

    if scenario == "account_takeover":               # attacker logs in from a new device and city
        n = int(rng.integers(3, 7))
        hour = int(rng.choice([0, 1, 2, 3, 4, 5])) if rng.random() < 0.5 else int(rng.integers(0, 24))
        gaps = rng.integers(30, 300, n).cumsum()
        amount = cust.avg_amount * rng.uniform(3, 12, n)
        device = f"DEV{int(rng.integers(10_000, 99_999))}-Z"
        city = str(rng.choice([c for c in CITIES if c != cust.home_city]))
        payee = rng.choice(payees, n)
        txn_type, category = "P2P", "p2p_transfer"
    elif scenario == "social_engineering":           # victim is tricked; device and city look normal
        n = int(rng.integers(1, 3))
        hour = int(rng.normal(cust.pref_hour, 3)) % 24
        gaps = rng.integers(60, 900, n).cumsum()
        amount = cust.avg_amount * rng.uniform(4, 15, n)
        device, city = main_device, cust.home_city
        payee = rng.choice(mule_pool, n)
        txn_type, category = "P2P", "p2p_transfer"
    else:                                            # rapid_small_payments: card-testing style burst
        n = int(rng.integers(6, 13))
        hour = int(rng.integers(0, 24))
        gaps = rng.integers(5, 60, n).cumsum()
        amount = rng.uniform(10, 200, n)
        device, city = main_device, cust.home_city
        payee = rng.choice(payees, n)
        txn_type, category = "P2M", str(rng.choice(MERCHANT_CATEGORIES))

    offset = (day * 86_400 + hour * 3600 + gaps).astype("int64")
    return pd.DataFrame({
        "customer_id": cust.customer_id,
        "timestamp": start64 + offset.astype("timedelta64[s]"),
        "amount_inr": np.round(np.clip(amount, 1, None), 2),
        "txn_type": txn_type, "merchant_category": category, "payee_id": payee,
        "device_id": device, "city": city, "is_fraud": 1, "fraud_scenario": scenario,
    })


def _inject_quality_issues(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Mimic messy real feeds: missing values, duplicate events, unordered arrival."""
    df = df.copy()
    n = len(df)
    for col, frac in [("city", 0.003), ("device_id", 0.002), ("amount_inr", 0.0005)]:
        idx = rng.choice(n, int(n * frac), replace=False)
        df.loc[df.index[idx], col] = np.nan
    dup = df.iloc[rng.choice(n, int(n * 0.002), replace=False)]
    out = pd.concat([df, dup], ignore_index=True)
    return out.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)


def generate_transactions(n_customers: int, n_days: int, start_date: str, fraud_rate: float,
                          seed: int, inject_quality_issues: bool = True) -> pd.DataFrame:
    """Build the full simulated dataset (genuine behaviour first, then injected fraud)."""
    rng = np.random.default_rng(seed)
    start64 = np.datetime64(start_date, "s")
    customers = _make_customers(rng, n_customers)
    payees = np.array([f"PAY{i:05d}" for i in range(N_PAYEES)])
    known = {i: rng.choice(payees, 10, replace=False) for i in range(n_customers)}
    mule_pool = rng.choice(payees, 60, replace=False)

    frames = []
    for i, cust in enumerate(customers.itertuples(index=False)):
        frame = _legit_transactions(rng, i, cust, start64, n_days, payees, known[i])
        if frame is not None:
            frames.append(frame)
    n_legit = sum(len(f) for f in frames)

    n_episodes = max(1, int(np.ceil(fraud_rate * n_legit / AVG_ROWS_PER_EPISODE)))
    scenarios = rng.choice(FRAUD_SCENARIOS, n_episodes, p=FRAUD_SCENARIO_PROBS)
    for scenario in scenarios:
        i = int(rng.integers(0, n_customers))
        cust = next(customers.iloc[[i]].itertuples(index=False))
        frames.append(_fraud_episode(rng, scenario, i, cust, start64, n_days, payees, mule_pool))

    df = pd.concat(frames, ignore_index=True).sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", "TXN" + pd.Series(np.arange(1, len(df) + 1)).astype(str).str.zfill(7))
    df = df[OUTPUT_COLUMNS]

    if inject_quality_issues:
        df = _inject_quality_issues(df, rng)
    logger.info("Generated %d rows, fraud rate %.3f%%", len(df), 100 * df["is_fraud"].mean())
    return df


def main() -> Path:
    parser = argparse.ArgumentParser(description="Generate simulated UPI-style transactions.")
    parser.add_argument("--config", default=None, help="Path to a config YAML (optional).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    syn = cfg["synthetic"]
    df = generate_transactions(syn["n_customers"], syn["n_days"], syn["start_date"],
                               syn["fraud_rate"], syn["seed"], syn["inject_quality_issues"])
    raw_dir: Path = cfg["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "synthetic_upi_transactions.csv"
    df.to_csv(out_path, index=False)
    logger.info("Saved raw synthetic data to %s", out_path)
    return out_path


if __name__ == "__main__":
    main()
