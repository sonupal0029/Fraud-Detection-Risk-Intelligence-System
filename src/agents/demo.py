"""Offline demo: score a slice of simulated traffic, then investigate the highest-risk alerts.

Run:  python -m src.agents.demo
      python -m src.agents.demo --n 2500 --cases 3 --force-llm-env

Uses the in-memory repository, so it needs no database, Redis or API server. Data is SIMULATED.
Set FRAUD_LLM_PROVIDER and FRAUD_LLM_MODEL (plus the provider API key) to use a real language model.
"""
from __future__ import annotations

import argparse
import json

import joblib

from src.agents.narrator import narrator_from_env
from src.agents.pipeline import InvestigationPipeline
from src.common.config import load_config
from src.common.logger import get_logger
from src.serving.online_features import InMemoryFeatureStore
from src.serving.replay import load_history_and_stream, row_to_txn, warm_up
from src.serving.repository_memory import InMemoryRepository
from src.serving.service import ScoringService

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Investigate top alerts from a simulated replay.")
    parser.add_argument("--dataset", default="upi")
    parser.add_argument("--n", type=int, default=2500, help="Stream transactions to score.")
    parser.add_argument("--cases", type=int, default=3, help="How many alerts to investigate.")
    args = parser.parse_args()

    cfg = load_config()
    engine = joblib.load(cfg["paths"]["models_dir"] / args.dataset / "risk_engine.joblib")
    history, stream = load_history_and_stream()
    store, repo = InMemoryFeatureStore(), InMemoryRepository()
    warm_up(store, history)
    service = ScoringService(engine, store, repo, "High", "demo", cfg["features"]["min_history_txns"],
                             cfg["features"]["max_gap_seconds"], safety_rules=cfg.get("safety_rules"))
    start = max(int(stream.index[stream["is_fraud"] == 1][0]) - 200, 0)
    labels = {}
    for row in stream.iloc[start:start + args.n].itertuples(index=False):
        service.process(row_to_txn(row))
        labels[row.transaction_id] = int(row.is_fraud)

    pipeline = InvestigationPipeline(repo, narrator=narrator_from_env())
    best_per_customer: dict[str, dict] = {}                  # show different customers, not one burst three times
    for a in sorted(repo.alerts.values(), key=lambda a: -a["risk_score"]):
        best_per_customer.setdefault(repo.rows[a["transaction_id"]]["customer_id"], a)
    top = list(best_per_customer.values())[: args.cases]
    for alert in top:
        report = pipeline.run(alert["transaction_id"])
        print("=" * 100)
        print(f"{report.investigation_id} | simulated ground-truth label (NOT visible to agents): "
              f"{'fraud' if labels[report.transaction_id] else 'legitimate'}")
        print(report.summary)
        print("\nEXPLANATION (" + report.explanation_source + "):\n" + report.explanation)
        print("\nNEXT STEPS:", *[f"\n  - {s}" for s in report.recommendation.next_steps])
        print("\nPOLICY:", [p.id for p in report.recommendation.policy_references])
        print("AGENT LOG:", json.dumps([{"agent": e.agent, "ms": e.duration_ms, "tools": [t.name for t in e.tool_calls]}
                                         for e in report.agent_log]))


if __name__ == "__main__":
    main()
