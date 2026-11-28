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
from src.explain.shapley import ShapleyExplainer, top_contributions


class BackendError(FraudPlatformError):
    """A problem the analyst can be shown (not a stack trace)."""


class LocalBackend:
    label = "In-process demo (SIMULATED data)"

    def __init__(self, repo, pipeline: InvestigationPipeline, explainer: ShapleyExplainer | None = None) -> None:
        self.repo, self.pipeline, self.explainer = repo, pipeline, explainer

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
        self.label = f"API at {self.base}"

    def _request(self, method: str, path: str, body: dict | None = None):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["X-API-Key"] = self.key
        req = urllib.request.Request(self.base + path, method=method, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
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


def build_demo_backend(dataset: str = "upi", n: int = 1500) -> LocalBackend:
    """Replay a slice of SIMULATED traffic through the real engine into an in-memory repository."""
    import joblib

    from src.common.config import load_config
    from src.models.data import load_dataset
    from src.serving.online_features import InMemoryFeatureStore
    from src.serving.replay import load_history_and_stream, row_to_txn, warm_up
    from src.serving.repository_memory import InMemoryRepository
    from src.serving.service import ScoringService

    cfg = load_config()
    engine = joblib.load(cfg["paths"]["models_dir"] / dataset / "risk_engine.joblib")
    history, stream = load_history_and_stream()
    store, repo = InMemoryFeatureStore(), InMemoryRepository()
    warm_up(store, history)
    service = ScoringService(engine, store, repo, "High", "demo", cfg["features"]["min_history_txns"],
                             cfg["features"]["max_gap_seconds"])
    frauds = stream.index[stream["is_fraud"] == 1]
    start = max(int(frauds[0]) - 200, 0) if len(frauds) else 0
    for row in stream.iloc[start:start + n].itertuples(index=False):
        service.process(row_to_txn(row))                 # ground-truth labels are NOT stored in the repository
    data = load_dataset(dataset, cfg)
    names = engine.feature_names
    normal = data.X["train"][names][data.y["train"] == 0]
    bg = normal.iloc[np.random.default_rng(0).choice(len(normal), size=min(150, len(normal)), replace=False)]
    explainer = ShapleyExplainer(lambda X: engine.sup_model.predict_proba(X[names])[:, 1], bg, n_permutations=32, seed=0)
    return LocalBackend(repo, InvestigationPipeline(repo, narrator=narrator_from_env()), explainer)


def backend_from_env():
    url = os.getenv("DASHBOARD_API_URL")
    if url:
        return ApiBackend(url, os.getenv("FRAUD_API_KEY"))
    return build_demo_backend()
