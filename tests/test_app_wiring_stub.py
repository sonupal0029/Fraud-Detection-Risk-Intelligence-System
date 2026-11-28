"""Runs the REAL `create_app` against a minimal stand-in for FastAPI, then calls the real dependency and endpoint
functions directly. This proves the wiring logic (roles, reviewer binding, fail-closed audit, production start-up)
where FastAPI is not installed. It does NOT test HTTP parsing, serialisation or routing: tests/test_api.py does that
wherever FastAPI is available, and this module steps aside there.
"""
import asyncio
import importlib
import sys
import types
from datetime import datetime, timedelta

import pytest

try:
    import fastapi  # noqa: F401
    pytest.skip("real FastAPI is installed: tests/test_api.py covers this", allow_module_level=True)
except ImportError:
    pass

from src.common.exceptions import ConfigError  # noqa: E402
from src.security.audit import AuditError, verify  # noqa: E402
from src.security.auth import generate_key  # noqa: E402
from src.serving.online_features import InMemoryFeatureStore  # noqa: E402
from src.serving.repository_memory import InMemoryRepository  # noqa: E402
from src.serving.settings import Settings  # noqa: E402


class FakeHTTPException(Exception):
    def __init__(self, status_code, detail=None, headers=None):
        super().__init__(detail)
        self.status_code, self.detail, self.headers = status_code, detail, headers


class FakeFastAPI:
    def __init__(self, **kw):
        self.kw, self.routes, self.middleware, self.handlers = kw, {}, [], {}
        self.state = types.SimpleNamespace()

    def add_middleware(self, cls, **kw): self.middleware.append((cls, kw))

    def exception_handler(self, exc):
        return lambda fn: self.handlers.setdefault(exc, fn) and fn

    def _route(self, method):
        def deco(path, **kw):
            def register(fn):
                self.routes[(method, path)] = (fn, kw)
                return fn
            return register
        return deco

    def __getattr__(self, name):
        if name in {"get", "post", "put", "delete", "websocket"}:
            return self._route(name)
        raise AttributeError(name)


@pytest.fixture
def app_module(monkeypatch):
    fa = types.ModuleType("fastapi")
    fa.FastAPI, fa.HTTPException = FakeFastAPI, FakeHTTPException
    fa.Depends = lambda dep=None: types.SimpleNamespace(dependency=dep)
    fa.Header = lambda default=None, **k: default
    fa.Query = lambda default=None, *a, **k: default
    fa.Request = fa.WebSocket = type("Placeholder", (), {})
    fa.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
    conc, resp = types.ModuleType("fastapi.concurrency"), types.ModuleType("fastapi.responses")

    async def run_in_threadpool(fn, *a, **k): return fn(*a, **k)
    conc.run_in_threadpool = run_in_threadpool
    resp.JSONResponse = lambda status_code=200, content=None: types.SimpleNamespace(status_code=status_code, content=content)
    for name, mod in (("fastapi", fa), ("fastapi.concurrency", conc), ("fastapi.responses", resp)):
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules.pop("src.serving.app", None)
    module = importlib.import_module("src.serving.app")
    yield module
    sys.modules.pop("src.serving.app", None)


def build(app_module, toy_engine, tmp_path, **overrides):
    k_an, e_an = generate_key("asha", "analyst")
    k_sc, e_sc = generate_key("gateway", "scorer")
    kw = dict(api_keys=f"{e_an};{e_sc}", audit_log_path=str(tmp_path / "audit.jsonl"), audit_hmac_key="hmac-key-0123456789")
    kw.update(overrides)
    app = app_module.create_app(Settings(**kw), engine=toy_engine, store=InMemoryFeatureStore(), repo=InMemoryRepository())

    async def start():
        cm = app.kw["lifespan"](app)
        await cm.__aenter__()
    asyncio.run(start())
    return app, {"analyst": k_an, "scorer": k_sc}


def dep(app, method, path, key, ip="1.2.3.4"):
    """Resolve the permission dependency of a route, the way FastAPI would, then return what it yields."""
    fn, kw = app.routes[(method, path)]
    deps = [d.dependency for d in kw.get("dependencies", [])]
    deps += [d.dependency for d in fn.__defaults__ or () if hasattr(d, "dependency") and getattr(d.dependency, "__name__", "") == "dependency"]
    request = types.SimpleNamespace(scope={"client": (ip, 1), "headers": []})
    return [d(request=request, x_api_key=key) for d in deps]


def run(coro): return asyncio.run(coro)


def seed_alert(app):
    svc = app.state.service
    for i in range(6):
        svc.process({"transaction_id": f"S{i}", "customer_id": "C1", "timestamp": datetime(2026, 3, 2, 10) + timedelta(hours=i),
                     "amount_inr": 300.0, "txn_type": "P2P", "payee_id": "P1", "merchant_category": "p2p_transfer", "device_id": "D1", "city": "Pune"})
    rec = svc.process({"transaction_id": "ALERT1", "customer_id": "C1", "timestamp": datetime(2026, 3, 2, 18), "amount_inr": 90_000.0,
                       "txn_type": "P2P", "payee_id": "NEWP", "merchant_category": "p2p_transfer", "device_id": "DX", "city": "Delhi"})
    return rec["transaction_id"]


def test_production_start_refuses_weak_settings(app_module, toy_engine, tmp_path):
    with pytest.raises(ConfigError, match="Refusing to start"):
        app_module.create_app(Settings(env="production", api_key="old"), engine=toy_engine, store=InMemoryFeatureStore(), repo=InMemoryRepository())


def test_production_disables_docs_and_dev_keeps_them(app_module, toy_engine, tmp_path):
    _, e = generate_key("asha", "analyst")
    prod = app_module.create_app(Settings(env="production", api_keys=e, audit_hmac_key="x" * 20, model_sha256="a" * 64,
                                          audit_log_path=str(tmp_path / "p.jsonl")), engine=toy_engine, store=InMemoryFeatureStore(), repo=InMemoryRepository())
    assert prod.kw["docs_url"] is None and prod.kw["openapi_url"] is None
    dev, _ = build(app_module, toy_engine, tmp_path)
    assert "docs_url" not in dev.kw
    assert dev.middleware and dev.middleware[0][0].__name__ == "SecurityMiddleware"


def test_roles_decide_who_reaches_which_endpoint(app_module, toy_engine, tmp_path):
    app, keys = build(app_module, toy_engine, tmp_path)
    assert dep(app, "post", "/v1/transactions", keys["scorer"])[0].name == "gateway"
    with pytest.raises(FakeHTTPException) as e:
        dep(app, "post", "/v1/transactions", keys["analyst"])                   # an analyst cannot submit payments
    assert e.value.status_code == 403
    with pytest.raises(FakeHTTPException) as e:
        dep(app, "get", "/v1/alerts", keys["scorer"])                            # the payment system cannot read alerts
    assert e.value.status_code == 403
    with pytest.raises(FakeHTTPException) as e:
        dep(app, "get", "/v1/alerts", "wrong-key")
    assert e.value.status_code == 401
    with pytest.raises(FakeHTTPException) as e:
        dep(app, "post", "/v1/investigations/{transaction_id}/decision", keys["scorer"])
    assert e.value.status_code == 403
    assert verify(tmp_path / "audit.jsonl", "hmac-key-0123456789")[0]           # refusals were audited and the chain is intact


def test_failed_logins_lock_out_and_return_retry_after(app_module, toy_engine, tmp_path):
    app, keys = build(app_module, toy_engine, tmp_path, auth_failures_per_minute=6)
    codes = []
    for _ in range(8):
        try:
            dep(app, "get", "/v1/alerts", "guess", ip="6.6.6.6")
        except FakeHTTPException as e:
            codes.append((e.status_code, bool(e.headers)))
    assert codes[0] == (401, False) and codes[-1] == (429, True)               # locked out, with a Retry-After header
    with pytest.raises(FakeHTTPException) as e:
        dep(app, "get", "/v1/alerts", keys["analyst"], ip="6.6.6.6")
    assert e.value.status_code == 429


def test_decision_uses_the_authenticated_name_and_is_audited(app_module, toy_engine, tmp_path):
    from src.agents.models import ReviewDecision
    app, keys = build(app_module, toy_engine, tmp_path)
    tid = seed_alert(app)
    (principal,) = dep(app, "post", "/v1/investigations/{transaction_id}", keys["analyst"])
    investigate = app.routes[("post", "/v1/investigations/{transaction_id}")][0]
    decide = app.routes[("post", "/v1/investigations/{transaction_id}/decision")][0]
    run(investigate(tid, False, app.state.pipeline, principal))
    claim = ReviewDecision(decision="escalate", reviewer="Somebody Else", notes="needs a senior look")
    report = run(decide(tid, claim, app.state.pipeline, principal))
    assert report.review.reviewer == "asha" and report.status == "reviewed"
    import json
    events = [json.loads(l) for l in (tmp_path / "audit.jsonl").read_text().splitlines()]
    submitted = next(e for e in events if e["action"] == "decision_submitted")
    assert submitted["actor"] == "asha" and submitted["detail"]["body_named_other_reviewer"] == "True"
    assert [e["action"] for e in events if e["action"].startswith(("investigation", "decision"))] == [
        "investigation_run", "decision_submitted", "decision_recorded"]
    assert verify(tmp_path / "audit.jsonl", "hmac-key-0123456789")[0]


def test_no_decision_is_recorded_if_the_audit_log_is_down(app_module, toy_engine, tmp_path):
    from src.agents.models import ReviewDecision
    app, keys = build(app_module, toy_engine, tmp_path)
    tid = seed_alert(app)
    (principal,) = dep(app, "post", "/v1/investigations/{transaction_id}", keys["analyst"])
    run(app.routes[("post", "/v1/investigations/{transaction_id}")][0](tid, False, app.state.pipeline, principal))
    # make every audit write fail: point the log at a path that cannot be written
    import src.security.audit as audit_mod
    original = audit_mod.AuditLog.record

    def broken(self, *a, **k): raise AuditError("disk full")
    audit_mod.AuditLog.record = broken
    try:
        decide = app.routes[("post", "/v1/investigations/{transaction_id}/decision")][0]
        with pytest.raises(FakeHTTPException) as e:
            run(decide(tid, ReviewDecision(decision="escalate", reviewer="asha", notes="needs a senior look"), app.state.pipeline, principal))
        assert e.value.status_code == 503
    finally:
        audit_mod.AuditLog.record = original
    assert app.state.pipeline.repo.get_investigation(f"INV-{tid}")["status"] == "pending_human_review"   # fail closed: nothing applied
