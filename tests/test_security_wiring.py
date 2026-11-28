"""Checks on the wiring that run WITHOUT FastAPI: settings, model-file integrity, and a static route-protection audit."""
import ast
from pathlib import Path

import pytest

from src.common.exceptions import ConfigError, FraudPlatformError
from src.security.auth import digest, generate_key
from src.security.integrity import IntegrityError, file_sha256
from src.serving.settings import Settings

APP = Path("src/serving/app.py")
PUBLIC_PATHS = {"/health", "/ready"}


def _routes():
    """(method, path, function node) for every @app.<verb>(...) route inside create_app."""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and isinstance(dec.func.value, ast.Name)
                        and dec.func.value.id == "app" and dec.func.attr in {"get", "post", "put", "patch", "delete", "websocket"}):
                    out.append((dec.func.attr, dec.args[0].value, node, dec))
    return out


def _calls_require(tree_part) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "require" for n in ast.walk(tree_part))


def test_every_route_is_protected_or_explicitly_public():
    """Regression guard: adding an endpoint without authentication fails this test."""
    routes = _routes()
    assert len(routes) >= 10, "route discovery broke"
    unprotected = []
    for verb, path, fn, dec in routes:
        if path in PUBLIC_PATHS:
            continue
        in_decorator = _calls_require(dec)                                           # dependencies=[Depends(require(...))]
        in_params = any(_calls_require(d) for d in fn.args.defaults + fn.args.kw_defaults if d is not None)
        in_body = verb == "websocket" and "access.check" in ast.unparse(fn)           # websockets authenticate in the body
        if not (in_decorator or in_params or in_body):
            unprotected.append(f"{verb.upper()} {path}")
    assert not unprotected, f"unauthenticated endpoints: {unprotected}"


def test_the_public_allowlist_is_still_accurate():
    paths = {p for _, p, _, _ in _routes()}
    assert PUBLIC_PATHS <= paths
    assert "require_api_key" not in APP.read_text(encoding="utf-8"), "old shared-key dependency is still referenced"


def test_decision_endpoint_binds_reviewer_and_fails_closed():
    src = APP.read_text(encoding="utf-8")
    fn = next(n for _, p, n, _ in _routes() if p.endswith("/decision"))
    body = ast.unparse(fn)
    assert "bind_reviewer" in body and "AuditError" in body and "require('decide')" in body


# ------------------------------------------------------------------ settings
def test_production_validation_lists_every_problem():
    with pytest.raises(ConfigError) as e:
        Settings(env="production", api_key="legacy").validate_for_production()
    msg = str(e.value)
    for needle in ("FRAUD_API_KEYS", "legacy", "FRAUD_AUDIT_HMAC_KEY", "FRAUD_MODEL_SHA256"):
        assert needle in msg
    _, entry = generate_key("asha", "analyst")
    Settings(env="production", api_keys=entry, audit_hmac_key="x" * 20, model_sha256="a" * 64).validate_for_production()
    with pytest.raises(ConfigError):
        Settings(env="production", api_keys=entry, audit_hmac_key="short", model_sha256="a" * 64).validate_for_production()


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("FRAUD_ENV", "Production")
    monkeypatch.setenv("FRAUD_MODEL_SHA256", " ABCDEF ")
    monkeypatch.setenv("FRAUD_TRUST_PROXY", "yes")
    s = Settings.from_env()
    assert s.is_production and s.model_sha256 == "abcdef" and s.trust_proxy is True
    monkeypatch.setenv("FRAUD_ENV", "staging")
    with pytest.raises(ConfigError):
        Settings.from_env()


# ------------------------------------------------------------------ model file pinning in build_service
@pytest.fixture
def fake_models(tmp_path, monkeypatch):
    d = tmp_path / "models" / "upi"
    d.mkdir(parents=True)
    (d / "risk_engine.joblib").write_bytes(b"not-really-a-model")
    import src.serving.service as service
    real = service.load_config()
    monkeypatch.setattr(service, "load_config", lambda: {**real, "paths": {**real["paths"], "models_dir": tmp_path / "models"}})
    monkeypatch.setattr(service.joblib, "load", lambda p: (_ for _ in ()).throw(AssertionError("joblib.load must not run")))
    return service, d / "risk_engine.joblib"


def test_wrong_pinned_digest_blocks_loading_before_joblib_runs(fake_models):
    service, _ = fake_models
    with pytest.raises(IntegrityError):
        service.build_service(Settings(model_sha256=digest("some other file")), store=object(), repo=object())


def test_production_without_pin_refuses_to_load(fake_models):
    service, _ = fake_models
    with pytest.raises(FraudPlatformError, match="FRAUD_MODEL_SHA256"):
        service.build_service(Settings(env="production"), store=object(), repo=object())


def test_correct_pin_reaches_joblib(fake_models):
    service, path = fake_models
    with pytest.raises(AssertionError, match="joblib.load must not run"):                # reached the loader = digest accepted
        service.build_service(Settings(model_sha256=file_sha256(path)), store=object(), repo=object())
