"""Where the dashboard gets its data.

LocalBackend  - works on a repository + investigation pipeline in the same process (demo mode and tests).
ApiBackend    - talks to the FastAPI service from Phase 6/7 over HTTP (set DASHBOARD_API_URL).
Both expose the same methods, so the UI does not care which one it has.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from src.agents.models import ReviewDecision
from src.agents.narrator import narrator_from_env
from src.agents.pipeline import InvestigationPipeline
from src.common.exceptions import FraudPlatformError
from src.common.http import validate_http_url
from src.explain.shapley import ShapleyExplainer, top_contributions


class BackendError(FraudPlatformError):
    """A problem the analyst can be shown (not a stack trace)."""


class LocalBackend:
    label = "In-process demo (SIMULATED data)"

    def __init__(self, repo, pipeline: InvestigationPipeline, explainer: ShapleyExplainer | None = None,
                 service=None, history=None) -> None:
        self.repo, self.pipeline, self.explainer = repo, pipeline, explainer
        self.service, self.history = service, history          # service: live scoring; history: SIMULATED past transactions
        self._seq = 0

    def examples(self) -> list[dict]:
        from src.serving.check_transaction import example_payloads
        return example_payloads(self.history) if self.history is not None else []

    def check(self, payload: dict) -> dict:
        """Validate and score ONE transaction with the real engine (same path as the API), and store it."""
        from pydantic import ValidationError

        from src.common.exceptions import DuplicateTransactionError
        from src.serving.schemas import TransactionIn
        if self.service is None:
            raise BackendError("Live scoring is not available in this mode.")
        payload = dict(payload)
        if not payload.get("transaction_id"):
            self._seq += 1
            payload["transaction_id"] = f"WEB{pd.Timestamp.now().strftime('%H%M%S')}{self._seq:04d}"
        if not payload.get("timestamp") and self.history is not None:
            payload["timestamp"] = (self.history["timestamp"].max() + pd.Timedelta(days=1, hours=14)).isoformat()
        try:
            txn = TransactionIn(**{k: v for k, v in payload.items() if v not in (None, "")}).to_txn()
        except ValidationError as exc:
            raise BackendError("Invalid transaction: " + "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())) from exc
        try:
            return self.service.process(txn)
        except DuplicateTransactionError as exc:
            raise BackendError(str(exc)) from exc

    def stats(self) -> dict:
        return self.repo.stats()

    def alerts(self, limit: int = 200, status: str | None = "open") -> list[dict]:
        return self.repo.list_alerts(limit, status)

    def transaction(self, transaction_id: str) -> dict:
        row = self.repo.get(transaction_id)
        if row is None:
            raise BackendError(f"Transaction {transaction_id} not found")
        return row

    def investigation(self, transaction_id: str) -> dict | None:
        return self.repo.get_investigation(f"INV-{transaction_id}")

    def investigate(self, transaction_id: str) -> dict:
        try:
            return self.pipeline.run(transaction_id).model_dump(mode="json")
        except FraudPlatformError as exc:
            raise BackendError(str(exc)) from exc

    def explanation(self, transaction_id: str) -> dict | None:
        row = self.transaction(transaction_id)
        if self.explainer is None or not row.get("features"):
            return None
        X = pd.DataFrame([row["features"]])[self.explainer.feature_names]
        e = self.explainer.explain(X)
        return {"explained_quantity": "raw supervised fraud probability", "background_average": float(e.base_values[0]),
                "model_probability": float(e.predictions[0]), "top_contributions": top_contributions(e, 0, X, k=6)}

    def decide(self, transaction_id: str, decision: ReviewDecision) -> dict:
        try:
            return self.pipeline.apply_decision(transaction_id, decision).model_dump(mode="json")
        except FraudPlatformError as exc:
            raise BackendError(str(exc)) from exc


class ApiBackend:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 30.0) -> None:
        self.base, self.key, self.timeout = base_url.rstrip("/"), api_key, timeout
        validate_http_url(self.base)
        self.label = f"API at {self.base}"

    def _request(self, method: str, path: str, body: dict | None = None):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["X-API-Key"] = self.key
        url = self.base + path
        validate_http_url(url)
        req = urllib.request.Request(url, method=method, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        try:
            # URL is restricted to valid HTTP(S) schemes above.
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # nosec B310
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode()).get("detail", "")
            except Exception:
                detail = ""
            if exc.code == 404:
                return None
            raise BackendError(f"API returned {exc.code}: {detail or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise BackendError(f"Cannot reach the API at {self.base}. Is it running? ({exc})") from exc

    def examples(self) -> list[dict]:
        return []

    def check(self, payload: dict) -> dict:
        body = {k: v for k, v in payload.items() if v not in (None, "")}
        body.setdefault("transaction_id", "WEB" + pd.Timestamp.now().strftime("%H%M%S%f"))
        return self._request("POST", "/v1/transactions", body)

    def stats(self) -> dict:
        return self._request("GET", "/v1/stats")

    def alerts(self, limit: int = 200, status: str | None = "open") -> list[dict]:
        q = f"?limit={int(limit)}" + (f"&status={status}" if status else "")
        return self._request("GET", "/v1/alerts" + q) or []

    def transaction(self, transaction_id: str) -> dict:
        row = self._request("GET", f"/v1/transactions/{transaction_id}")
        if row is None:
            raise BackendError(f"Transaction {transaction_id} not found")
        return row

    def investigation(self, transaction_id: str) -> dict | None:
        return self._request("GET", f"/v1/investigations/{transaction_id}")

    def investigate(self, transaction_id: str) -> dict:
        return self._request("POST", f"/v1/investigations/{transaction_id}")

    def explanation(self, transaction_id: str) -> dict | None:
        return self._request("GET", f"/v1/transactions/{transaction_id}/explanation")

    def decide(self, transaction_id: str, decision: ReviewDecision) -> dict:
        return self._request("POST", f"/v1/investigations/{transaction_id}/decision", decision.model_dump(mode="json"))


def ensure_demo_data() -> bool:
    """Demo mode needs the SIMULATED dataset on disk. It is deterministic (fixed seed), so if it is missing, regenerate it
    (a few seconds) instead of failing. This is what lets a fresh deployment start with only the code and trained models.
    Returns True if it had to build the data."""
    from src.common.config import load_config
    from src.data import build_dataset
    cfg = load_config()
    needed = [cfg["paths"]["raw_dir"] / build_dataset.RAW_FILENAME, cfg["paths"]["processed_dir"] / "metadata.json",
              *[cfg["paths"]["processed_dir"] / f"{p}.csv" for p in ("train", "val", "test")]]
    if all(p.exists() for p in needed):
        return False
    build_dataset.run()
    return True


def build_demo_backend(dataset: str = "upi", n: int = 1500) -> LocalBackend:
    """Replay a slice of SIMULATED traffic through the real engine into an in-memory repository."""
    import joblib

    from src.common.config import load_config
    from src.models.data import load_dataset
    from src.serving.online_features import InMemoryFeatureStore
    from src.serving.replay import load_history_and_stream, row_to_txn, warm_up
    from src.serving.repository_memory import InMemoryRepository
    from src.serving.service import ScoringService

    ensure_demo_data()
    cfg = load_config()
    engine = joblib.load(cfg["paths"]["models_dir"] / dataset / "risk_engine.joblib")
    history, stream = load_history_and_stream()
    store, repo = InMemoryFeatureStore(), InMemoryRepository()
    warm_up(store, history)
    service = ScoringService(engine, store, repo, "High", "demo", cfg["features"]["min_history_txns"],
                             cfg["features"]["max_gap_seconds"], safety_rules=cfg.get("safety_rules"))
    frauds = stream.index[stream["is_fraud"] == 1]
    start = max(int(frauds[0]) - 200, 0) if len(frauds) else 0
    for row in stream.iloc[start:start + n].itertuples(index=False):
        service.process(row_to_txn(row))                 # ground-truth labels are NOT stored in the repository
    data = load_dataset(dataset, cfg)
    names = engine.feature_names
    normal = data.X["train"][names][data.y["train"] == 0]
    bg = normal.iloc[np.random.default_rng(0).choice(len(normal), size=min(150, len(normal)), replace=False)]
    explainer = ShapleyExplainer(lambda X: engine.sup_model.predict_proba(X[names])[:, 1], bg, n_permutations=32, seed=0)
    return LocalBackend(repo, InvestigationPipeline(repo, narrator=narrator_from_env()), explainer,
                        service=service, history=history)


def backend_from_env():
    url = os.getenv("DASHBOARD_API_URL")
    if url:
        return ApiBackend(url, os.getenv("FRAUD_API_KEY"))
    return build_demo_backend()
