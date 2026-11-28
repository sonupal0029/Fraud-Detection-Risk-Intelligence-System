"""Security building blocks: keys and roles, rate limiting, tamper-evident audit log, access control, ASGI middleware."""
import asyncio
import json
import threading

import pytest

from src.agents.models import ReviewDecision
from src.common.exceptions import ConfigError
from src.security.access import AccessController, AccessDenied
from src.security.audit import AuditLog, verify
from src.security.auth import KeyStore, Principal, bind_reviewer, digest, generate_key
from src.security.integrity import IntegrityError, file_sha256, verify_file
from src.security.middleware import SecurityMiddleware, client_ip
from src.security.ratelimit import TokenBucketLimiter


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


# ------------------------------------------------------------------ keys and roles
def test_generate_authenticate_and_roles():
    k_an, e_an = generate_key("asha", "analyst")
    k_sc, e_sc = generate_key("pay-gateway", "scorer")
    store = KeyStore.parse(f"{e_an}; {e_sc} ;")
    asha = store.authenticate(k_an)
    assert asha == Principal("asha", "analyst") and asha.can("decide") and not asha.can("score")
    gw = store.authenticate(k_sc)
    assert gw.can("score") and not gw.can("read") and not gw.can("decide")
    assert store.authenticate("wrong") is None and store.authenticate(None) is None and store.authenticate("") is None
    assert store.authenticate("x" * 5000) is None                       # oversized keys are never hashed


def test_keystore_rejects_bad_configuration():
    good = digest("k")
    for bad in (f"a:analyst:{good}", f"ab:godmode:{good}", "ab:analyst:nothex", "ab:analyst", f"ab:analyst:{good};ab:admin:{good}",
                f"bad name:analyst:{good}"):
        with pytest.raises(ConfigError):
            KeyStore.parse(bad)
    assert len(KeyStore.parse("")) == 0 and KeyStore.legacy("old").authenticate("old").role == "admin"


def test_bind_reviewer_overrides_claimed_name():
    d = ReviewDecision(decision="escalate", reviewer="Somebody Else", notes="looks risky")
    bound, mismatch = bind_reviewer(d, Principal("asha", "analyst"))
    assert bound.reviewer == "asha" and mismatch is True
    same, mismatch2 = bind_reviewer(ReviewDecision(decision="escalate", reviewer="ASHA", notes="looks risky"), Principal("asha", "analyst"))
    assert same.reviewer == "asha" and mismatch2 is False


# ------------------------------------------------------------------ rate limiter
def test_bucket_burst_then_reject_then_refill():
    clock = Clock()
    lim = TokenBucketLimiter(per_minute=60, burst=3, clock=clock)         # 1 token per second
    assert [lim.allow("a")[0] for _ in range(4)] == [True, True, True, False]
    ok, wait = lim.allow("a")
    assert not ok and wait == pytest.approx(1.0, abs=0.01)
    clock.t += 1.0
    assert lim.allow("a")[0] is True
    assert lim.allow("b")[0] is True                                      # other keys are independent
    clock.t += 3600
    assert [lim.allow("a")[0] for _ in range(4)] == [True, True, True, False]   # refill is capped at burst


def test_bucket_cost_peek_and_memory_bound():
    clock = Clock()
    lim = TokenBucketLimiter(60, burst=10, max_keys=100, clock=clock)
    assert lim.allow("a", cost=10)[0] and not lim.allow("a", cost=1)[0]
    assert not lim.allow("b", cost=11)[0]                                  # a request bigger than the bucket never passes
    assert lim.allow("c", spend=False)[0] and lim.allow("c", cost=10)[0]   # peeking spends nothing
    for i in range(1000):
        lim.allow(f"spoofed-{i}")
    assert lim.tracked_keys() <= 100
    with pytest.raises(ValueError):
        TokenBucketLimiter(0)


# ------------------------------------------------------------------ audit log
def _fill(log, n=5):
    for i in range(n):
        log.record("decision_recorded", f"user{i}", "ok", role="analyst", resource=f"TXN{i}")


def test_audit_chain_verifies_and_survives_restart(tmp_path):
    p = tmp_path / "audit.jsonl"
    log = AuditLog(p, secret="s3cret")
    _fill(log)
    AuditLog(p, secret="s3cret").record("later", "svc", "ok")           # a restarted process continues the chain
    ok, msg = verify(p, "s3cret")
    assert ok and "6 records" in msg


@pytest.mark.parametrize("tamper", ["modify", "delete_middle", "swap", "wrong_secret", "garbage"])
def test_audit_tampering_is_detected(tmp_path, tamper):
    p = tmp_path / "audit.jsonl"
    _fill(AuditLog(p, secret="s3cret"))
    lines = p.read_text().splitlines()
    secret = "s3cret"
    if tamper == "modify":
        rec = json.loads(lines[2]); rec["actor"] = "mallory"; lines[2] = json.dumps(rec, sort_keys=True)
    elif tamper == "delete_middle":
        del lines[2]
    elif tamper == "swap":
        lines[1], lines[2] = lines[2], lines[1]
    elif tamper == "wrong_secret":
        secret = "other"
    else:
        lines[3] = "{not json"
    p.write_text("\n".join(lines) + "\n")
    ok, msg = verify(p, secret)
    assert not ok, msg


def test_audit_tail_truncation_needs_external_head(tmp_path):
    p = tmp_path / "audit.jsonl"
    log = AuditLog(p, secret="k")
    _fill(log)
    head = log.head()
    p.write_text("\n".join(p.read_text().splitlines()[:-2]) + "\n")        # attacker drops the newest two records
    assert verify(p, "k")[0] is True                                       # chain alone cannot see it...
    assert verify(p, "k", expected_head=head)[0] is False                  # ...an externally stored head can


def test_audit_unkeyed_chain_can_be_recomputed_by_a_writer(tmp_path):
    """Documents the limit: without a secret, a file writer can forge a consistent chain."""
    p = tmp_path / "audit.jsonl"
    _fill(AuditLog(p), 3)
    forged = tmp_path / "forged.jsonl"
    log2 = AuditLog(forged)
    log2.record("decision_recorded", "mallory", "ok")
    assert verify(forged)[0] is True                                       # a self-consistent forgery verifies without a key
    assert verify(forged, "some-secret")[0] is False                       # but fails once verification uses the real secret


def test_audit_thread_safety_and_clipping(tmp_path):
    p = tmp_path / "audit.jsonl"
    log = AuditLog(p, secret="k")
    threads = [threading.Thread(target=lambda n=n: [log.record("x", f"u{n}", "ok", note="y" * 1000) for _ in range(25)]) for n in range(8)]
    [t.start() for t in threads]; [t.join() for t in threads]
    ok, msg = verify(p, "k")
    assert ok and "200 records" in msg
    assert len(json.loads(p.read_text().splitlines()[0])["detail"]["note"]) == 200


# ------------------------------------------------------------------ access controller
@pytest.fixture
def access(tmp_path):
    clock = Clock()
    k_an, e_an = generate_key("asha", "analyst")
    k_sc, e_sc = generate_key("gateway", "scorer")
    audit = AuditLog(tmp_path / "a.jsonl", secret="k")
    ac = AccessController(KeyStore.parse(f"{e_an};{e_sc}"), TokenBucketLimiter(60, burst=12, clock=clock),
                          TokenBucketLimiter(6, burst=3, clock=clock), audit, heavy_cost=10)
    return ac, k_an, k_sc, audit, clock


def test_access_paths(access):
    ac, k_an, k_sc, audit, _ = access
    assert ac.check(k_an, "decide", "1.1.1.1").name == "asha"
    with pytest.raises(AccessDenied) as e:
        ac.check(k_sc, "decide", "1.1.1.1")
    assert e.value.status == 403
    with pytest.raises(AccessDenied) as e:
        ac.check("nope", "read", "1.1.1.1")
    assert e.value.status == 401
    actions = [json.loads(l)["action"] for l in audit.path.read_text().splitlines()]
    assert actions == ["permission_denied", "auth_failure"]


def test_repeated_failures_lock_out_even_the_right_key_then_recover(access):
    ac, k_an, _, audit, clock = access
    statuses = []
    for _ in range(5):
        with pytest.raises(AccessDenied) as e:
            ac.check("guess", "read", "9.9.9.9")
        statuses.append(e.value.status)
    assert statuses == [401, 401, 401, 429, 429]
    with pytest.raises(AccessDenied) as e:
        ac.check(k_an, "read", "9.9.9.9")                                   # correct key, but this address is locked out
    assert e.value.status == 429 and e.value.retry_after > 0
    assert ac.check(k_an, "read", "2.2.2.2").name == "asha"                # other addresses are unaffected
    clock.t += 600
    assert ac.check(k_an, "read", "9.9.9.9").name == "asha"
    assert verify(audit.path, "k")[0]


def test_heavy_operations_cost_more(access):
    ac, k_an, *_ = access
    ac.check(k_an, "investigate", "3.3.3.3", heavy=True)                    # cost 10 of 12
    with pytest.raises(AccessDenied) as e:
        ac.check(k_an, "investigate", "3.3.3.3", heavy=True)
    assert e.value.status == 429
    assert ac.check(k_an, "read", "3.3.3.3").name == "asha"                 # light calls still fit in what is left


def test_no_keystore_means_development_mode():
    assert AccessController(None).check(None, "decide", "1.1.1.1").role == "admin"
    assert AccessController(KeyStore.parse("")).check(None, "decide", "1.1.1.1").name == "dev-anonymous"


# ------------------------------------------------------------------ ASGI middleware (hand-driven, no web framework)
def asgi(app, method="GET", path="/x", headers=(), chunks=(b"",), client=("1.2.3.4", 5000), scope_type="http"):
    sent = []
    queue = list(chunks) or [b""]

    async def receive():
        body = queue.pop(0) if queue else b""
        return {"type": "http.request", "body": body, "more_body": bool(queue)}

    async def send(m):
        sent.append(m)

    scope = {"type": scope_type, "method": method, "path": path, "client": client,
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers]}
    asyncio.run(app(scope, receive, send))
    start = next((m for m in sent if m["type"] in ("http.response.start", "websocket.close")), None)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start, body, sent


async def echo_app(scope, receive, send):
    total = 0
    while True:
        m = await receive()
        total += len(m.get("body", b""))
        if not m.get("more_body"):
            break
    await send({"type": "http.response.start", "status": 200, "headers": [(b"x-content-type-options", b"app-value")]})
    await send({"type": "http.response.body", "body": str(total).encode()})


def hdr(start): return {k.decode(): v.decode() for k, v in start["headers"]}


def test_middleware_adds_security_headers_once():
    start, body, _ = asgi(SecurityMiddleware(echo_app), chunks=[b"abc"])
    h = hdr(start)
    assert start["status"] == 200 and body == b"3"
    assert h["x-content-type-options"] == "nosniff" and h["cache-control"] == "no-store" and "frame-ancestors" in h["content-security-policy"]
    assert sum(1 for k, _ in start["headers"] if k == b"x-content-type-options") == 1      # app's own value replaced, not duplicated


def test_middleware_docs_paths_skip_csp():
    start, *_ = asgi(SecurityMiddleware(echo_app), path="/docs")
    assert "content-security-policy" not in hdr(start)


def test_middleware_rate_limits_per_address_with_retry_after():
    clock = Clock()
    mw = SecurityMiddleware(echo_app, TokenBucketLimiter(60, burst=2, clock=clock))
    assert [asgi(mw)[0]["status"] for _ in range(3)] == [200, 200, 429]
    start, body, _ = asgi(mw)
    assert hdr(start)["retry-after"] == "1" and json.loads(body)["detail"] == "Too many requests"
    assert asgi(mw, client=("5.6.7.8", 1))[0]["status"] == 200               # another address is fine
    assert asgi(mw, path="/health")[0]["status"] == 200                       # health checks are exempt


def test_middleware_body_limits():
    mw = SecurityMiddleware(echo_app, max_body_bytes=100)
    assert asgi(mw, method="POST", headers=[("content-length", "101")], chunks=[b"x" * 101])[0]["status"] == 413
    assert asgi(mw, method="POST", headers=[("content-length", "abc")])[0]["status"] == 400
    start, _, _ = asgi(mw, method="POST", chunks=[b"x" * 60, b"y" * 60])        # no Content-Length (chunked): counted as it streams
    assert start["status"] == 413
    start, body, _ = asgi(mw, method="POST", chunks=[b"x" * 60, b"y" * 40])
    assert start["status"] == 200 and body == b"100"


def test_client_ip_and_forwarded_header_trust():
    scope = {"client": ("10.0.0.1", 1), "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.9")]}
    assert client_ip(scope) == "10.0.0.1"                                       # untrusted by default: header is spoofable
    assert client_ip(scope, trust_proxy=True) == "203.0.113.9"                  # last entry = the one OUR proxy appended
    assert client_ip({"headers": []}) == "unknown"


def test_middleware_closes_limited_websockets():
    mw = SecurityMiddleware(echo_app, TokenBucketLimiter(60, burst=1, clock=Clock()))
    assert asgi(mw, scope_type="websocket")[0] is not None
    start, *_ = asgi(mw, scope_type="websocket")
    assert start == {"type": "websocket.close", "code": 1008}


def test_middleware_inside_a_real_starlette_app():
    """Same checks through Starlette's real Request.body() path (the code FastAPI uses)."""
    pytest.importorskip("starlette")
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.requests import Request
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    async def handler(request: Request):
        return PlainTextResponse(str(len(await request.body())))

    # registered the way app.add_middleware does it, so Starlette's own error handler sits OUTSIDE ours (as in FastAPI)
    app = Starlette(routes=[Route("/p", handler, methods=["POST"])],
                    middleware=[Middleware(SecurityMiddleware, max_body_bytes=100)])
    start, body, _ = asgi(app, method="POST", path="/p", chunks=[b"x" * 80, b"y" * 80])
    assert start["status"] == 413
    start, body, _ = asgi(app, method="POST", path="/p", chunks=[b"x" * 80])
    assert start["status"] == 200 and body == b"80" and hdr(start)["x-frame-options"] == "DENY"


# ------------------------------------------------------------------ model file integrity
def test_integrity_check(tmp_path):
    f = tmp_path / "m.joblib"
    f.write_bytes(b"model-bytes")
    verify_file(f, file_sha256(f).upper())                                       # case-insensitive
    f.write_bytes(b"swapped!!!!")
    with pytest.raises(IntegrityError, match="Refusing"):
        verify_file(f, digest("model-bytes"))
