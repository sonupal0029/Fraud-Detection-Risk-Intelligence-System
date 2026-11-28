"""Pure-ASGI middleware (works with FastAPI/Starlette, needs neither): per-address rate limit, request-size cap,
security headers.

Trusting proxies: the client address is the TCP peer. Behind a reverse proxy that is the proxy itself, so ALL users
would share one bucket. Set trust_proxy=True ONLY when exactly one trusted proxy sits in front: we then take the LAST
X-Forwarded-For entry (the one that proxy appended). The first entries are client-controlled and spoofable.
"""
from __future__ import annotations

import json
import math

from src.security.ratelimit import TokenBucketLimiter

SECURITY_HEADERS = [(b"x-content-type-options", b"nosniff"), (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"), (b"cache-control", b"no-store"),
                    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'")]
DOC_PATHS = ("/docs", "/redoc", "/openapi.json")                       # Swagger UI needs scripts, so no strict CSP there


class _BodyTooLarge(Exception):
    pass


def client_ip(scope: dict, trust_proxy: bool = False) -> str:
    if trust_proxy:
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                parts = [p.strip() for p in value.decode("latin-1").split(",") if p.strip()]
                if parts:
                    return parts[-1]
    client = scope.get("client")
    return client[0] if client else "unknown"


class SecurityMiddleware:
    def __init__(self, app, limiter: TokenBucketLimiter | None = None, max_body_bytes: int = 65_536,
                 trust_proxy: bool = False, exempt_paths: tuple[str, ...] = ("/health",)) -> None:
        self.app, self.limiter, self.max_body = app, limiter, max_body_bytes
        self.trust_proxy, self.exempt = trust_proxy, exempt_paths

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if self.limiter is not None and path not in self.exempt:
            ok, wait = self.limiter.allow(client_ip(scope, self.trust_proxy))
            if not ok:
                if scope["type"] == "websocket":
                    return await send({"type": "websocket.close", "code": 1008})
                return await self._json(send, 429, "Too many requests", {"retry-after": str(math.ceil(wait))})
        if scope["type"] == "websocket":
            return await self.app(scope, receive, send)

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    if int(value) > self.max_body:
                        return await self._json(send, 413, "Request body too large")
                except ValueError:
                    return await self._json(send, 400, "Invalid Content-Length")

        seen = 0
        started = False

        async def counting_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_body:
                    raise _BodyTooLarge()
            return message

        async def secure_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = [(k, v) for k, v in message.get("headers", [])
                           if k.lower() not in {h for h, _ in SECURITY_HEADERS}]
                for h in SECURITY_HEADERS:
                    if h[0] == b"content-security-policy" and path.startswith(DOC_PATHS):
                        continue
                    headers.append(h)
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, counting_receive, secure_send)
        except _BodyTooLarge:
            if not started:
                await self._json(send, 413, "Request body too large")

    @staticmethod
    async def _json(send, status: int, detail: str, extra: dict | None = None) -> None:
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        headers += [(k.encode(), v.encode()) for k, v in (extra or {}).items()]
        headers += [h for h in SECURITY_HEADERS]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
