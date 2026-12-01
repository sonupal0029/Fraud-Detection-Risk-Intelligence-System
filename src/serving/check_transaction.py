"""Check ONE transaction from the command line (no web server, no database needed).

It uses exactly the same code path as the API: validation -> online features -> ML model -> risk engine ->
safety rules. Customer history comes from the SIMULATED dataset, so use customer ids from that data
(run with --examples to get ready-to-copy commands).

    python -m src.serving.check_transaction --examples
    python -m src.serving.check_transaction --customer CUST00657 --payee PAY00001 --amount 4500 --type P2P

The result is a RECOMMENDATION. Software never blocks a payment; a human analyst decides.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

import pandas as pd

VERDICTS = {
    "Low": "LOOKS LEGITIMATE (low risk)",
    "Medium": "SOME RISK (extra verification suggested)",
    "High": "SUSPICIOUS (analyst review needed)",
    "Critical": "VERY SUSPICIOUS (analyst review, hold recommended)",
}


def format_report(record: dict, simulated_clock: str | None = None) -> str:
    """Plain-language report for one scored record (pure function, easy to test)."""
    cat = record["risk_category"]
    lines = [
        f"Transaction {record['transaction_id']}  |  customer {record['customer_id']}  |  "
        f"INR {record['amount_inr']:,.2f}  |  {record['txn_type']}",
        "",
        f"  Verdict           : {VERDICTS[cat]}",
        f"  Risk category     : {cat}   (score {record['risk_score']:.0f} / 100)",
        f"  ML fraud probability: {record['fraud_probability'] * 100:.1f}%",
        f"  Recommended action: {record['recommended_action']}",
        f"  Confidence        : {record['confidence']}" + (f"  ({record['confidence_notes']})" if record["confidence_notes"] else ""),
        "  Why:",
    ]
    lines += [f"    - {s}" for s in record["top_signals"]] or ["    - (no unusual signals)"]
    if simulated_clock:
        lines.append(f"  (time used: {simulated_clock}; history is SIMULATED data)")
    lines += ["", "This is a recommendation from a model trained on simulated data. A human analyst makes the decision."]
    return "\n".join(lines)


def build_checker():
    """Load the trained engine and warm the in-memory feature store with SIMULATED customer history."""
    import joblib

    from src.common.config import load_config
    from src.dashboard.backends import ensure_demo_data
    from src.serving.online_features import InMemoryFeatureStore
    from src.serving.replay import load_history_and_stream, warm_up
    from src.serving.repository_memory import InMemoryRepository
    from src.serving.service import ScoringService

    ensure_demo_data()
    cfg = load_config()
    engine_path = cfg["paths"]["models_dir"] / "upi" / "risk_engine.joblib"
    if not engine_path.exists():
        sys.exit("Model not found. Run: python -m src.models.train --dataset upi ; python -m src.risk.build_engine --dataset upi")
    engine = joblib.load(engine_path)
    history, _ = load_history_and_stream()
    store, repo = InMemoryFeatureStore(), InMemoryRepository()
    warm_up(store, history)
    service = ScoringService(engine, store, repo, "High", "cli", cfg["features"]["min_history_txns"],
                             cfg["features"]["max_gap_seconds"], safety_rules=cfg.get("safety_rules"))
    return service, history


def check(service, history_end: pd.Timestamp, customer: str, payee: str, amount: float, txn_type: str,
          device: str | None = None, city: str | None = None, merchant_category: str | None = None,
          timestamp: str | None = None, transaction_id: str = "CHECK0001") -> tuple[dict, str]:
    from src.serving.schemas import TransactionIn

    ts = timestamp or history_end.isoformat()
    txn = TransactionIn(transaction_id=transaction_id, customer_id=customer, payee_id=payee, amount_inr=amount,
                        txn_type=txn_type, timestamp=ts, device_id=device, city=city,
                        merchant_category=merchant_category).to_txn()
    return service.process(txn), ts


def example_payloads(history: pd.DataFrame) -> list[dict]:
    """Two ready-made transactions built from one busy customer's own habits: a normal one and a deliberately odd one."""
    counts = history.groupby("customer_id").size()
    cust = counts[counts >= 20].index[0]
    h = history[history["customer_id"] == cust]
    amt = float(h["amount_inr"].median())
    dev, city = h["device_id"].mode().iloc[0], h["city"].mode().iloc[0]
    day = history["timestamp"].max().normalize() + pd.Timedelta(days=1)      # the day after the history ends
    return [
        {"label": "Normal payment", "description": "Usual amount, usual device and city, afternoon.",
         "customer_id": cust, "payee_id": "PAY00001", "amount_inr": round(amt), "txn_type": "P2P",
         "device_id": dev, "city": city, "timestamp": (day + pd.Timedelta(hours=14)).isoformat()},
        {"label": "Suspicious payment", "description": "Very large amount at 3 AM, new device, new payee, unknown city.",
         "customer_id": cust, "payee_id": "PAY_NEW_9", "amount_inr": round(max(amt * 40, 60000)), "txn_type": "P2P",
         "device_id": "DEV-UNSEEN-1", "city": "Nowhere", "timestamp": (day + pd.Timedelta(hours=3, minutes=10)).isoformat()},
    ]


def example_commands(history: pd.DataFrame) -> list[str]:
    """Ready-to-copy command lines for the examples above."""
    base = "python -m src.serving.check_transaction"
    out = []
    for i, e in enumerate(example_payloads(history), 1):
        out.append(f"# {i}) {e['label']}: {e['description']}\n{base} --customer {e['customer_id']} --payee {e['payee_id']} "
                   f"--amount {e['amount_inr']} --type {e['txn_type']} --device {e['device_id']} --city {e['city']} "
                   f"--timestamp {e['timestamp']}")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--examples", action="store_true", help="print ready-to-copy example commands and exit")
    p.add_argument("--customer"); p.add_argument("--payee"); p.add_argument("--amount", type=float)
    p.add_argument("--type", choices=["P2P", "P2M", "BILL_PAY"], dest="txn_type")
    p.add_argument("--device"); p.add_argument("--city"); p.add_argument("--merchant-category")
    p.add_argument("--timestamp", help="ISO time, e.g. 2026-03-01T03:10:00 (default: end of the simulated history)")
    p.add_argument("--verbose", action="store_true", help="show loading logs")
    a = p.parse_args(argv)
    if not a.verbose:
        logging.disable(logging.INFO)

    service, history = build_checker()
    if a.examples:
        print("\n\n".join(example_commands(history)))
        return
    missing = [n for n, v in [("--customer", a.customer), ("--payee", a.payee), ("--amount", a.amount), ("--type", a.txn_type)] if v is None]
    if missing:
        p.error("required: " + ", ".join(missing) + " (or use --examples)")
    from pydantic import ValidationError
    try:
        record, ts = check(service, history["timestamp"].max(), a.customer, a.payee, a.amount, a.txn_type,
                           a.device, a.city, a.merchant_category, a.timestamp)
    except ValidationError as e:
        sys.exit("Invalid transaction: " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
    known = a.customer in set(history["customer_id"])
    print(format_report(record, ts))
    if not known:
        print(f"\nNote: {a.customer} has no history in the simulated data, so behaviour features are based on 'new customer'.")


if __name__ == "__main__":
    main()
