"""The scoring pipeline: validate -> features -> model -> risk engine -> store -> alert.

Order matters:
  1. read the customer's PAST state          4. save the result (duplicate IDs stop here)
  2. compute features from past + current    5. ONLY THEN fold this transaction into the state
  3. score with the risk engine
Updating state last means a rejected duplicate can never corrupt a customer's history.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

import joblib
import pandas as pd

from src.common.config import load_config
from src.common.exceptions import DuplicateTransactionError, FraudPlatformError
from src.common.logger import get_logger
from src.agents.models import mask_id
from src.risk.engine import ACTIONS, CATEGORIES
from src.risk.safety_rules import apply_safety_rules
from src.security.integrity import verify_file
from src.serving.online_features import (IST_OFFSET, FeatureStore, InMemoryFeatureStore, RedisFeatureStore,
                                         compute_features, epoch_seconds)
from src.serving.settings import Settings

logger = get_logger(__name__)
_N_LOCKS = 64


class ScoringService:
    def __init__(self, engine, store: FeatureStore, repo, alert_min_category: str, model_version: str,
                 min_history_txns: int = 3, max_gap_seconds: float = 604_800, safety_rules: dict | None = None) -> None:
        self.engine, self.store, self.repo = engine, store, repo
        self.safety_rules = safety_rules
        self.alert_min_idx = CATEGORIES.index(alert_min_category)
        self.model_version = model_version
        self.min_history, self.max_gap = min_history_txns, max_gap_seconds
        self._locks = [threading.Lock() for _ in range(_N_LOCKS)]
        for model in (engine.sup_model, engine.anomaly_model):     # parallel inference is slower for 1-row calls
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1

    def _lock_for(self, customer_id: str) -> threading.Lock:
        """Same customer -> same lock, so two simultaneous payments can't read stale history.
        (Single-process safety. At scale this job moves to Kafka partitions keyed by customer.)"""
        return self._locks[hash(customer_id) % _N_LOCKS]

    def process(self, txn: dict) -> dict:
        """Score one validated transaction and persist it. Returns the stored record."""
        t0 = time.perf_counter()
        with self._lock_for(txn["customer_id"]):
            if self.repo.exists(txn["transaction_id"]):
                raise DuplicateTransactionError(f"Transaction {txn['transaction_id']} already exists")
            state = self.store.get_state(txn["customer_id"], epoch_seconds(txn["timestamp"]))
            feats = compute_features(txn, state, self.min_history, self.max_gap)
            X = pd.DataFrame([feats])[self.engine.feature_names]
            out = self.engine.score(X, [txn["amount_inr"]]).iloc[0]

            category = str(out["risk_category"])
            risk_score = float(out["risk_score"])
            signals = list(out["top_signals"])
            action = str(out["recommended_action"])
            # Deterministic policy layer AFTER the model: it can raise the category, never edits the ML probability.
            risk_score, category, rule_reasons = apply_safety_rules(feats, risk_score, category, self.safety_rules,
                                                                    list(self.engine.category_cuts))
            if rule_reasons:
                signals, action = rule_reasons + signals, ACTIONS[category]
            record = {
                "transaction_id": txn["transaction_id"], "customer_id": txn["customer_id"],
                "txn_timestamp": txn["timestamp"], "amount_inr": txn["amount_inr"], "txn_type": txn["txn_type"],
                "payee_id": txn["payee_id"], "device_id": txn["device_id"], "city": txn["city"],
                "merchant_category": txn["merchant_category"], "features": {k: float(v) for k, v in feats.items()},
                "fraud_probability": float(out["fraud_probability"]), "anomaly_percentile": float(out["anomaly_percentile"]),
                "risk_score": risk_score, "risk_category": category,
                "confidence": str(out["confidence"]), "confidence_notes": str(out["confidence_notes"]),
                "top_signals": signals, "recommended_action": action,
                "expected_loss": float(out["expected_loss"]), "review_worthwhile": bool(out["review_worthwhile"]),
                "model_version": self.model_version,
                "scored_at": (datetime.now(timezone.utc) + IST_OFFSET).replace(tzinfo=None),
                "latency_ms": 0.0,
            }
            record["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            is_alert = CATEGORIES.index(category) >= self.alert_min_idx
            self.repo.save(record, create_alert=is_alert)          # duplicate -> raises, state untouched
            try:
                self.store.update(txn["customer_id"], txn)
            except Exception:                                      # scoring succeeded; history is now stale
                logger.exception("Feature store update failed for %s (degraded)", mask_id(txn["customer_id"]))
        record["is_alert"] = is_alert
        return record


# --------------------------------------------------------------------------- wiring
def build_service(settings: Settings, engine=None, store: FeatureStore | None = None, repo=None) -> ScoringService:
    cfg = load_config()
    model_dir = cfg["paths"]["models_dir"] / settings.dataset
    if engine is None:
        engine_path = model_dir / "risk_engine.joblib"
        if not engine_path.exists():
            raise FraudPlatformError(f"{engine_path} not found. Run: python -m src.risk.build_engine --dataset {settings.dataset}")
        if settings.model_sha256:                              # joblib loads can execute code: only load the approved file
            verify_file(engine_path, settings.model_sha256)
        elif settings.is_production:
            raise FraudPlatformError("Production requires FRAUD_MODEL_SHA256 to pin the model file.")
        engine = joblib.load(engine_path)
    selected = "unknown"
    sel = model_dir / "selection.json"
    if sel.exists():
        selected = json.loads(sel.read_text())["selected_model"]
    if store is None:
        store = RedisFeatureStore(settings.redis_url) if settings.redis_url else InMemoryFeatureStore()
    if repo is None:
        from src.serving.repository import TransactionRepository   # lazy: needs SQLAlchemy
        repo = TransactionRepository(settings.database_url)
    logger.info("Service ready | features: %s | database: %s | alert >= %s",
                type(store).__name__, settings.database_url.split("@")[-1], settings.alert_min_category)
    return ScoringService(engine, store, repo, settings.alert_min_category,
                          f"{selected}+{engine.prob_model_name}", cfg["features"]["min_history_txns"],
                          cfg["features"]["max_gap_seconds"], safety_rules=cfg.get("safety_rules"))
