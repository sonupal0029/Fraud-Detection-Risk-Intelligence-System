"""FastAPI application.

Run (development):   uvicorn --factory src.serving.app:create_app --reload
Interactive docs:    http://localhost:8000/docs

The API recommends actions; it never blocks money. Every response comes from the ML pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from src.explain.shapley import ShapleyExplainer, top_contributions
from src.agents.models import InvestigationReport, ReviewDecision
from src.agents.narrator import narrator_from_env
from src.agents.pipeline import ConflictError, InvestigationError, InvestigationPipeline
from src.common.exceptions import DuplicateTransactionError, FraudPlatformError, NotFoundError
from src.common.logger import get_logger
from src.serving.replay import load_history_and_stream, warm_up
from src.serving.schemas import RiskAssessment, TransactionIn
from src.serving.service import ScoringService, build_service
from src.security.access import AccessController, AccessDenied
from src.security.audit import AuditError, AuditLog
from src.security.auth import KeyStore, Principal, bind_reviewer
from src.security.middleware import SecurityMiddleware, client_ip
from src.security.ratelimit import TokenBucketLimiter
from src.serving.settings import Settings

logger = get_logger(__name__)


class AlertBroadcaster:
    """Keeps the open WebSocket connections and pushes new alerts to all of them."""

    def __init__(self) -> None:
        self.connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.connections.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.connections:
            self.connections.remove(ws)

    async def broadcast(self, message: dict) -> None:
        for ws in list(self.connections):
            try:
                await ws.send_json(message)
            except Exception:                       # a dead client must not break scoring
                self.disconnect(ws)


def create_app(settings: Settings | None = None, *, engine=None, store=None, repo=None) -> FastAPI:
    settings = settings or Settings.from_env()
    if settings.is_production:
        settings.validate_for_production()                       # fail closed: weak security config = no start
    broadcaster = AlertBroadcaster()

    # ---- access control: named keys with roles; the old single key is accepted in development only
    keystore = KeyStore.parse(settings.api_keys) if settings.api_keys else (KeyStore.legacy(settings.api_key) if settings.api_key else None)
    audit = AuditLog(settings.audit_log_path, settings.audit_hmac_key) if (keystore or settings.is_production) else None
    access = AccessController(keystore, TokenBucketLimiter(settings.rate_limit_per_minute),
                              TokenBucketLimiter(settings.auth_failures_per_minute, burst=max(3, settings.auth_failures_per_minute // 2)),
                              audit, heavy_cost=settings.heavy_cost)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = build_service(settings, engine=engine, store=store, repo=repo)
        if settings.warmup and not service.store.is_warmed():
            history, _ = load_history_and_stream()
            await run_in_threadpool(warm_up, service.store, history)
            service.store.mark_warmed()
        elif settings.warmup:
            logger.info("Feature store already warmed up; skipping history load")
        app.state.service = service
        app.state.pipeline = InvestigationPipeline(service.repo, narrator=narrator_from_env())
        eng = service.engine
        # The engine stores each feature's normal values SORTED and separately, so rows cannot be rebuilt.
        # Background = each feature sampled independently from its normal distribution (correlations are lost;
        # the offline Phase 8 report uses real normal rows instead).
        rng = np.random.default_rng(0)
        bg = pd.DataFrame({n: rng.choice(eng.feature_ref[n], size=200) for n in eng.feature_names})
        app.state.explainer = ShapleyExplainer(lambda X: eng.sup_model.predict_proba(X[eng.feature_names])[:, 1],
                                               bg, n_permutations=32, seed=0)
        yield

    docs = {} if not settings.is_production else {"docs_url": None, "redoc_url": None, "openapi_url": None}   # no API map for attackers
    app = FastAPI(title="Fraud Risk Intelligence API", version="0.11.0", lifespan=lifespan,
                  description="Simulated-data portfolio project. Recommends actions; never blocks real payments.", **docs)
    app.add_middleware(SecurityMiddleware, limiter=TokenBucketLimiter(settings.rate_limit_per_minute * 2, burst=100),
                       max_body_bytes=settings.max_body_bytes, trust_proxy=settings.trust_proxy)

    def require(permission: str, heavy: bool = False):
        """FastAPI dependency: authenticate, authorise and rate-limit; returns the Principal."""
        def dependency(request: Request, x_api_key: str | None = Header(default=None)) -> Principal:
            try:
                return access.check(x_api_key, permission, client_ip(request.scope, settings.trust_proxy), heavy)
            except AccessDenied as exc:
                headers = {"Retry-After": str(int(exc.retry_after) + 1)} if exc.retry_after not in (None, float("inf")) else None
                raise HTTPException(exc.status, exc.detail, headers=headers) from exc
        return dependency

    def audit_event(action: str, principal: Principal, outcome: str, resource: str | None = None, **detail) -> None:
        if audit:
            audit.record(action, principal.name, outcome, role=principal.role, resource=resource, **detail)

    def audit_best_effort(*args, **kwargs) -> None:
        """For records written AFTER the action succeeded: a logging failure must not turn success into an error."""
        try:
            audit_event(*args, **kwargs)
        except AuditError:
            logger.exception("Audit write failed after the action completed (check the audit log disk)")

    def svc(request: Request) -> ScoringService:
        return request.app.state.service

    @app.exception_handler(DuplicateTransactionError)
    async def duplicate_handler(request: Request, exc: DuplicateTransactionError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(NotFoundError)
    async def not_found_handler(request: Request, exc: NotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def conflict_handler(request: Request, exc: ConflictError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(InvestigationError)
    async def investigation_handler(request: Request, exc: InvestigationError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal error. See server logs."})

    # ------------------------------------------------------------------ health
    @app.get("/health", tags=["ops"])
    async def health() -> dict:
        return {"status": "ok"}                                  # liveness: the process is up

    @app.get("/ready", tags=["ops"])
    async def ready(request: Request):
        service: ScoringService = request.app.state.service
        checks = {"model": service.engine is not None}
        for name, target in (("database", service.repo), ("feature_store", service.store)):
            ping = getattr(target, "ping", None)
            try:
                checks[name] = bool(await run_in_threadpool(ping)) if ping else True
            except Exception:
                checks[name] = False
        code = 200 if all(checks.values()) else 503
        return JSONResponse(status_code=code, content={"ready": code == 200, "checks": checks,
                                                       "model_version": service.model_version})

    # ------------------------------------------------------------------ transactions
    @app.post("/v1/transactions", response_model=RiskAssessment, tags=["transactions"],
              dependencies=[Depends(require("score"))])
    async def score_transaction(payload: TransactionIn, service: ScoringService = Depends(svc)):
        record = await run_in_threadpool(service.process, payload.to_txn())    # CPU-bound work off the event loop
        if record["is_alert"]:
            await broadcaster.broadcast({"type": "alert", "transaction_id": record["transaction_id"],
                                         "risk_category": record["risk_category"], "risk_score": record["risk_score"],
                                         "amount_inr": record["amount_inr"], "top_signals": record["top_signals"],
                                         "recommended_action": record["recommended_action"]})
        return record

    @app.get("/v1/transactions/{transaction_id}", response_model=RiskAssessment, tags=["transactions"],
             dependencies=[Depends(require("read"))])
    async def get_transaction(transaction_id: str, service: ScoringService = Depends(svc)):
        record = await run_in_threadpool(service.repo.get, transaction_id)
        if record is None:
            raise HTTPException(404, "Transaction not found")
        return record

    @app.get("/v1/alerts", tags=["alerts"], dependencies=[Depends(require("read"))])
    async def list_alerts(limit: int = Query(50, ge=1, le=500), status_filter: str | None = Query("open", alias="status"),
                          service: ScoringService = Depends(svc)):
        return await run_in_threadpool(service.repo.list_alerts, limit, status_filter)

    @app.get("/v1/stats", tags=["alerts"], dependencies=[Depends(require("read"))])
    async def stats(service: ScoringService = Depends(svc)):
        return await run_in_threadpool(service.repo.stats)

    # ------------------------------------------------------------------ agentic investigations
    def pipeline_of(request: Request) -> InvestigationPipeline:
        return request.app.state.pipeline

    @app.post("/v1/investigations/{transaction_id}", response_model=InvestigationReport, tags=["investigations"])
    async def investigate(transaction_id: str, force: bool = False, pipeline: InvestigationPipeline = Depends(pipeline_of),
                          principal: Principal = Depends(require("investigate", heavy=True))):
        """Run the five investigation agents. The report always starts as 'pending_human_review'."""
        report = await run_in_threadpool(pipeline.run, transaction_id, force)
        audit_best_effort("investigation_run", principal, "ok", transaction_id, force=str(force))
        return report

    @app.get("/v1/investigations/{transaction_id}", response_model=InvestigationReport, tags=["investigations"],
             dependencies=[Depends(require("read"))])
    async def get_investigation(transaction_id: str, pipeline: InvestigationPipeline = Depends(pipeline_of)):
        raw = await run_in_threadpool(pipeline.repo.get_investigation, f"INV-{transaction_id}")
        if raw is None:
            raise NotFoundError("No investigation for this transaction")
        return raw

    @app.post("/v1/investigations/{transaction_id}/decision", response_model=InvestigationReport, tags=["investigations"])
    async def decide(transaction_id: str, decision: ReviewDecision, pipeline: InvestigationPipeline = Depends(pipeline_of),
                     principal: Principal = Depends(require("decide"))):
        """Human-in-the-loop: only an authenticated person records the final decision (agents cannot call this).
        The reviewer name comes from the API key, never from the request body."""
        decision, claimed_other_name = bind_reviewer(decision, principal)
        try:
            audit_event("decision_submitted", principal, "attempt", transaction_id, decision=decision.decision,
                        body_named_other_reviewer=str(claimed_other_name))        # fail closed: no audit record, no decision
        except AuditError:
            logger.exception("Audit log unavailable; refusing to record a decision")
            raise HTTPException(503, "Audit log unavailable; decision not recorded")
        try:
            report = await run_in_threadpool(pipeline.apply_decision, transaction_id, decision)
        except Exception as exc:
            audit_best_effort("decision_recorded", principal, "rejected", transaction_id, error=type(exc).__name__)
            raise
        audit_best_effort("decision_recorded", principal, "ok", transaction_id, decision=decision.decision)
        return report

    @app.get("/v1/transactions/{transaction_id}/explanation", tags=["investigations"])
    async def explain_transaction(transaction_id: str, request: Request,
                                  principal: Principal = Depends(require("investigate", heavy=True))):
        """Feature contributions to the SUPERVISED model's raw fraud probability for one stored transaction."""
        row = await run_in_threadpool(request.app.state.pipeline.repo.get, transaction_id)
        if row is None:
            raise NotFoundError(f"Transaction {transaction_id} not found")
        explainer = request.app.state.explainer
        if explainer is None or not row.get("features"):
            raise InvestigationError("No stored features or background data to explain this transaction")
        X = pd.DataFrame([row["features"]])[explainer.feature_names]
        expl = await run_in_threadpool(explainer.explain, X)
        return {"transaction_id": transaction_id, "explained_quantity": "raw supervised fraud probability",
                "background_average": round(float(expl.base_values[0]), 4),
                "model_probability": round(float(expl.predictions[0]), 4),
                "top_contributions": top_contributions(expl, 0, X, k=5),
                "note": "Attributions describe the model, not causes. Approximate (Monte Carlo)."}

    # ------------------------------------------------------------------ real-time alerts
    @app.websocket("/ws/alerts")
    async def alerts_socket(ws: WebSocket, api_key: str | None = None):
        # Prefer the X-API-Key header (not logged in URLs). The ?api_key= form exists because browsers cannot set
        # headers on WebSockets; it can end up in proxy logs, so treat that key as lower-trust and rotate it.
        try:
            access.check(ws.headers.get("x-api-key") or api_key, "read", client_ip(ws.scope, settings.trust_proxy))
        except AccessDenied:
            await ws.close(code=1008)                            # policy violation
            return
        await broadcaster.connect(ws)
        try:
            while True:
                await ws.receive_text()                          # keep the connection open; clients send nothing
        except WebSocketDisconnect:
            broadcaster.disconnect(ws)

    return app
