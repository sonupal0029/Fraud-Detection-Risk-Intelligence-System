
"""Web console: routing, validation, security headers, size limits, and a real end-to-end score."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from src.common.config import load_config
from src.dashboard.backends import BackendError
from src.webui import server as web


class StubBackend:
    label = "stub"

    def __init__(self):
        self.decisions = []

    def examples(self):
        return [{"label": "x"}]

    def stats(self):
        return {
            "total_transactions": 3,
            "open_alerts": 1,
            "by_category": {
                "Critical": {
                    "transactions": 1,
                    "value_inr": 5.0,
                }
            },
        }

    def alerts(self, limit, status):
        return [
            {
                "transaction_id": "T1",
                "risk_category": "High",
                "risk_score": 70.0,
                "amount_inr": 9,
                "customer_id": "CUST00042",
                "status": "open",
                "top_signals": ["a"],
                "created_at": "now",
            },
            {
                "transaction_id": "T2",
                "risk_category": "Critical",
                "risk_score": 99.0,
                "amount_inr": 9,
                "customer_id": "CUST00043",
                "status": "open",
                "top_signals": [],
                "created_at": "now",
            },
        ]

    def transaction(self, tid):
        if tid != "T1":
            raise BackendError("not found")

        return {
            "transaction_id": "T1",
            "customer_id": "CUST00042",
            "amount_inr": 9,
            "txn_type": "P2P",
            "fraud_probability": 0.7,
            "risk_score": 70,
            "risk_category": "High",
            "top_signals": ["time_since_last_txn_sec is high"],
            "features": {
                "is_new_device": 1.0,
                "amount_to_avg_ratio": 9.0,
                "time_since_last_txn_sec": 700000.0,
            },
        }

    def check(self, payload):
        if payload.get("amount_inr", 0) <= 0:
            raise BackendError("Invalid transaction: amount")

        return {
            **self.transaction("T1"),
            "latency_ms": 1.0,
        }

    def decide(self, tid, decision):
        self.decisions.append((tid, decision))
        return {"status": "reviewed"}


@pytest.fixture()
def app():
    return web.App(StubBackend())


def test_alerts_sorted_most_severe_first_and_customer_masked(app):
    status, rows = app.handle("GET", "/api/alerts", {}, None)

    assert status == 200
    assert [row["transaction_id"] for row in rows] == ["T2", "T1"]
    assert all("CUST000" not in json.dumps(row) for row in rows)


def test_transaction_masked_and_friendly(app):
    _, transaction = app.handle(
        "GET",
        "/api/transactions/T1",
        {},
        None,
    )

    assert transaction["customer_id"] == "CU***42"
    assert "time since the last payment" in transaction["top_signals"][0]

    flags = {
        fact["label"]: fact
        for fact in transaction["facts"]
    }

    assert flags["New device"]["flag"]
    assert flags["Amount vs customer's average"]["flag"]
    assert flags["Time since last payment"]["value"] == "7 days or more"


def test_errors_are_400_and_unknown_is_404(app):
    assert app.handle(
        "POST",
        "/api/check",
        {},
        {"amount_inr": -1},
    )[0] == 400

    assert app.handle(
        "GET",
        "/api/transactions/NOPE",
        {},
        None,
    )[0] == 400

    assert app.handle(
        "GET",
        "/api/nothing",
        {},
        None,
    )[0] == 404


def test_decision_needs_name_and_reason(app):
    code, body = app.handle(
        "POST",
        "/api/decision/T1",
        {},
        {
            "decision": "Escalate to a senior analyst",
            "reviewer": "",
            "notes": "",
        },
    )

    assert code == 400
    assert "name" in body["error"].lower()

    code, _ = app.handle(
        "POST",
        "/api/decision/T1",
        {},
        {
            "decision": "Escalate to a senior analyst",
            "reviewer": "Asha Rao",
            "notes": "Looks off",
            "confirmed_fraud": "yes",
        },
    )

    assert code == 200
    assert app.b.decisions[0][1].reviewer == "Asha Rao"
    assert app.b.decisions[0][1].confirmed_fraud is True


@pytest.fixture()
def http():
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        web.make_handler(web.App(StubBackend())),
    )

    threading.Thread(
        target=httpd.serve_forever,
        daemon=True,
    ).start()

    yield f"http://127.0.0.1:{httpd.server_address[1]}"

    httpd.shutdown()
    httpd.server_close()


def _req(url, data=None, raw=None):
    request = urllib.request.Request(
        url,
        data=(
            raw
            if raw is not None
            else (
                json.dumps(data).encode()
                if data is not None
                else None
            )
        ),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request) as response:
            return (
                response.status,
                dict(response.headers),
                response.read(),
            )

    except urllib.error.HTTPError as error:
        return (
            error.code,
            dict(error.headers),
            error.read(),
        )


def test_pages_are_served_with_security_headers(http):
    pages = [
        ("/", "text/html"),
        ("/app.js", "text/javascript"),
        ("/style.css", "text/css"),
    ]

    for path, content_type in pages:
        code, headers, _ = _req(http + path)

        assert code == 200
        assert headers["Content-Type"].startswith(content_type)
        assert headers["X-Frame-Options"] == "DENY"
        assert "script-src 'self'" in headers["Content-Security-Policy"]


def test_no_path_traversal_or_unknown_files(http):
    paths = [
        "/../server.py",
        "/..%2fserver.py",
        "/server.py",
        "/static/app.js",
    ]

    for path in paths:
        assert _req(http + path)[0] == 404


def test_oversized_and_malformed_bodies_rejected(http):
    assert _req(
        http + "/api/check",
        raw=b"x" * (web.MAX_BODY + 1),
    )[0] == 413

    assert _req(
        http + "/api/check",
        raw=b"{not json",
    )[0] == 400

    assert _req(
        http + "/api/check",
        raw=b"[1,2]",
    )[0] == 400


def test_frontend_never_uses_innerhtml_or_eval():
    import re

    js = re.sub(
        r"/\*.*?\*/",
        "",
        (web.STATIC / "app.js").read_text(encoding="utf-8"),
        flags=re.S,
    )

    assert "innerHTML" not in js
    assert "eval(" not in js
    assert "document.write" not in js

    html = (web.STATIC / "index.html").read_text(
        encoding="utf-8"
    )

    # Allow exactly the approved external JavaScript file reference.
    html_without_allowed_script = html.replace(
        '<script src="/app.js"></script>',
        "",
    )

    assert "<script" not in html_without_allowed_script


@pytest.mark.skipif(
    not (
        load_config()["paths"]["models_dir"]
        / "upi"
        / "risk_engine.joblib"
    ).exists(),
    reason="trained model not built",
)
def test_real_engine_end_to_end_through_the_app():
    from src.dashboard.backends import build_demo_backend

    app = web.App(
        build_demo_backend(n=300),
        load_config()["paths"]["reports_dir"],
    )

    _, examples = app.handle(
        "GET",
        "/api/examples",
        {},
        None,
    )

    results = {}

    for example in examples:
        status, assessment = app.handle(
            "POST",
            "/api/check",
            {},
            {
                key: value
                for key, value in example.items()
                if key not in ("label", "description")
            },
        )

        assert status == 200, assessment
        results[example["label"]] = assessment

    order = ["Low", "Medium", "High", "Critical"]

    assert (
        order.index(results["Suspicious payment"]["risk_category"])
        > order.index(results["Normal payment"]["risk_category"])
    )

    assert results["Suspicious payment"]["is_alert"]
    assert results["Suspicious payment"]["facts"]

    assert app.handle(
        "GET",
        "/api/models",
        {},
        None,
    )[0] == 200
