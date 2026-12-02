
"""Web front end for the fraud platform: a small JSON server plus a single-page app (no Streamlit, no extra packages).

    python -m src.webui.server                 # demo mode on SIMULATED data  ->  http://127.0.0.1:8501
    set DASHBOARD_API_URL=http://localhost:8000 ; set FRAUD_API_KEY=...   # use the real API instead

Safety notes: binds to 127.0.0.1 by default; there is NO login, so keep it
on your own machine with simulated data.
Customer ids are masked in lists. The page never decides anything:
an analyst records every decision under a name.
"""
from __future__ import annotations

import argparse
import json
import threading
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.agents.models import mask_id
from src.common.exceptions import FraudPlatformError
from src.dashboard.backends import BackendError
from src.dashboard.logic import DECISIONS, build_decision


STATIC = Path(__file__).parent / "static"
MAX_BODY = 64 * 1024

CATEGORIES = ["Low", "Medium", "High", "Critical"]

FRIENDLY_FEATURES = {
    # feature name -> (label, how to show it)
    "amount_to_avg_ratio": ("Amount vs customer's average", "x"),
    "is_new_device": ("New device", "bool"),
    "is_new_payee": ("New payee", "bool"),
    "is_new_city": ("New city", "bool"),
    "hour": ("Hour of day", "int"),
    "txn_count_last_1h": ("Payments in the last hour", "int"),
    "txn_count_last_24h": ("Payments in the last 24 hours", "int"),
    "cust_txn_count_prior": ("Past payments on record", "int"),
    "cust_avg_amount_prior": ("Customer's usual amount (INR)", "inr"),
    "time_since_last_txn_sec": ("Time since last payment", "dur"),
}


def _json_default(o):
    """Convert common non-JSON values into JSON-compatible values."""
    if isinstance(o, (datetime, date)):
        return o.isoformat()

    if hasattr(o, "item"):
        # NumPy scalar
        return o.item()

    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")

    return str(o)


def _human(value, kind: str) -> str:
    """Convert a numeric feature value into analyst-friendly text."""
    v = float(value)

    if kind == "bool":
        return "Yes" if v >= 0.5 else "No"

    if kind == "x":
        return f"{v:.1f}x"

    if kind == "inr":
        return f"INR {v:,.0f}"

    if kind == "dur":
        if v >= 604_800:
            return "7 days or more"
        if v >= 3600:
            return f"{v / 3600:.1f} h"
        return f"{v / 60:.0f} min"

    return f"{v:.0f}"


PLAIN_NAMES = {
    "time_since_last_txn_sec": "time since the last payment",
    "log_amount": "payment size",
    "amount_to_avg_ratio": "amount vs usual",
    "txn_count_last_1h": "payments in the last hour",
    "txn_count_last_24h": "payments in the last 24 hours",
    "amount_sum_last_24h": "money sent in 24 hours",
    "cust_avg_amount_prior": "customer's usual amount",
    "cust_txn_count_prior": "past payments",
    "is_new_device": "new device",
    "is_new_payee": "new payee",
    "is_new_city": "new city",
}


def plain_signal(text: str) -> str:
    """Replace raw feature names with people-friendly wording."""
    for raw, nice in PLAIN_NAMES.items():
        text = text.replace(raw, nice)

    return text


def present_assessment(rec: dict, mask: bool = False) -> dict:
    """Shape a scored or stored record for display without exposing raw internals.

    Missing optional fields receive safe defaults. Customer identifiers are
    masked when requested, including safe handling of missing identifiers.
    """
    feats = rec.get("features") or {}

    facts = [
        {
            "label": label,
            "value": _human(feats[feature], kind),
            "flag": (
                (kind == "bool" and float(feats[feature]) >= 0.5)
                or (kind == "x" and float(feats[feature]) >= 5)
            ),
        }
        for feature, (label, kind) in FRIENDLY_FEATURES.items()
        if feature in feats
    ]

    customer_id = rec.get("customer_id")
    amount = rec.get("amount_inr")

    return {
        "transaction_id": rec["transaction_id"],
        "customer_id": (
            mask_id(customer_id) if mask and customer_id
            else customer_id or "Not provided"
        ),
        "amount_inr": float(amount) if amount is not None else 0.0,
        "txn_type": rec.get("txn_type") or "Not provided",
        "payee_id": rec.get("payee_id"),
        "device_id": rec.get("device_id"),
        "city": rec.get("city"),
        "timestamp": rec.get("txn_timestamp") or rec.get("scored_at"),
        "fraud_probability": float(rec["fraud_probability"]),
        "anomaly_percentile": float(rec.get("anomaly_percentile", 0)),
        "risk_score": float(rec["risk_score"]),
        "risk_category": rec["risk_category"],
        "confidence": rec.get("confidence"),
        "confidence_notes": rec.get("confidence_notes", ""),
        "top_signals": [
            plain_signal(signal)
            for signal in (rec.get("top_signals") or [])
        ],
        "recommended_action": rec.get("recommended_action"),
        "expected_loss": float(rec.get("expected_loss", 0)),
        "review_worthwhile": bool(rec.get("review_worthwhile", False)),
        "latency_ms": rec.get("latency_ms"),
        "is_alert": bool(
            rec.get(
                "is_alert",
                rec["risk_category"] in ("High", "Critical"),
            )
        ),
        "facts": facts,
    }


class App:
    """Routes requests to backend calls using plain Python."""

    def __init__(
        self,
        backend,
        reports_dir: Path | None = None,
        dataset: str = "upi",
    ) -> None:
        self.b = backend
        self.reports_dir = reports_dir
        self.dataset = dataset

        # The in-memory demo repository is not thread-safe.
        self.lock = threading.Lock()

    def handle(
        self,
        method: str,
        path: str,
        query: dict,
        body: dict | None,
    ) -> tuple[int, dict | list]:
        parts = [part for part in path.split("/") if part][1:]

        try:
            with self.lock:
                return 200, self._route(
                    method,
                    parts,
                    query,
                    body or {},
                )

        except KeyError:
            return 404, {"error": "Not found"}

        except (BackendError, ValueError, FraudPlatformError) as exc:
            return 400, {"error": str(exc)}

    def _route(
        self,
        method: str,
        parts: list[str],
        query: dict,
        body: dict,
    ):
        b = self.b

        if method == "GET" and parts == ["meta"]:
            return {
                "mode": getattr(b, "label", "unknown"),
                "simulated": True,
                "categories": CATEGORIES,
                "decisions": list(DECISIONS),
                "can_check": hasattr(b, "check"),
            }

        if method == "GET" and parts == ["examples"]:
            return b.examples()

        if method == "GET" and parts == ["stats"]:
            stats = b.stats()
            by_category = stats.get("by_category", {})

            return {
                "total": stats.get("total_transactions", 0),
                "open_alerts": stats.get("open_alerts", 0),
                "by_category": {
                    category: by_category.get(
                        category,
                        {"transactions": 0, "value_inr": 0.0},
                    )
                    for category in CATEGORIES
                },
            }

        if method == "GET" and parts == ["alerts"]:
            status = query.get("status", ["open"])[0]

            rows = b.alerts(
                int(query.get("limit", ["100"])[0]),
                None if status == "all" else status,
            )

            severity = {
                category: index
                for index, category in enumerate(reversed(CATEGORIES))
            }

            rows = sorted(
                rows,
                key=lambda alert: (
                    severity.get(alert["risk_category"], 9),
                    -float(alert["risk_score"]),
                ),
            )

            return [
                {
                    "transaction_id": alert["transaction_id"],
                    "risk_category": alert["risk_category"],
                    "risk_score": round(float(alert["risk_score"]), 1),
                    "amount_inr": float(alert.get("amount_inr") or 0),
                    "customer": mask_id(alert.get("customer_id", "")),
                    "status": alert["status"],
                    "top_signal": (alert.get("top_signals") or [""])[0],
                    "created_at": alert["created_at"],
                }
                for alert in rows
            ]

        if (
            method == "GET"
            and len(parts) == 2
            and parts[0] == "transactions"
        ):
            return present_assessment(
                b.transaction(parts[1]),
                mask=True,
            )

        if (
            method == "GET"
            and len(parts) == 2
            and parts[0] == "investigation"
        ):
            return b.investigation(parts[1]) or {}

        if (
            method == "POST"
            and len(parts) == 2
            and parts[0] == "investigate"
        ):
            return b.investigate(parts[1])

        if (
            method == "GET"
            and len(parts) == 2
            and parts[0] == "explanation"
        ):
            return b.explanation(parts[1]) or {}

        if (
            method == "POST"
            and len(parts) == 2
            and parts[0] == "decision"
        ):
            label = body.get("decision", "")

            confirmed_fraud = {
                "yes": "Yes, confirmed fraud",
                "no": "No, legitimate",
            }.get(
                str(body.get("confirmed_fraud", "")).lower(),
                "Not sure",
            )

            decision = build_decision(
                label,
                str(body.get("reviewer", "")),
                str(body.get("notes", "")),
                confirmed_fraud,
            )

            return b.decide(parts[1], decision)

        if method == "POST" and parts == ["check"]:
            if not hasattr(b, "check"):
                raise BackendError(
                    "Live scoring is not available in this mode."
                )

            return present_assessment(b.check(body))

        if method == "GET" and parts == ["models"]:
            from src.dashboard.logic import report_tables

            if not self.reports_dir:
                return {}

            return {
                title: dataframe.round(4).to_dict("records")
                for title, dataframe in report_tables(
                    self.reports_dir,
                    self.dataset,
                ).items()
            }

        raise KeyError(parts)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "FraudUI"

        def log_message(self, fmt, *args):
            # Keep the local demo console quiet.
            pass

        def _send(
            self,
            status: int,
            payload,
            ctype: str = "application/json",
        ) -> None:
            data = (
                payload
                if isinstance(payload, bytes)
                else json.dumps(
                    payload,
                    default=_json_default,
                ).encode()
            )

            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; img-src 'self' data:",
            )
            self.end_headers()
            self.wfile.write(data)

        def _dispatch(self, method: str) -> None:
            url = urlparse(self.path)

            if url.path.startswith("/api/"):
                body = None

                if method == "POST":
                    content_length = int(
                        self.headers.get("Content-Length") or 0
                    )

                    if content_length > MAX_BODY:
                        return self._send(
                            413,
                            {"error": "Request too large"},
                        )

                    try:
                        body = json.loads(
                            self.rfile.read(content_length) or b"{}"
                        )

                        if not isinstance(body, dict):
                            raise ValueError

                    except ValueError:
                        return self._send(
                            400,
                            {"error": "Body must be a JSON object"},
                        )

                status, payload = app.handle(
                    method,
                    url.path,
                    parse_qs(url.query),
                    body,
                )

                return self._send(status, payload)

            if method != "GET":
                return self._send(
                    405,
                    {"error": "Method not allowed"},
                )

            name = {
                "/": "index.html",
                "/index.html": "index.html",
                "/app.js": "app.js",
                "/style.css": "style.css",
            }.get(url.path)

            if not name:
                return self._send(
                    404,
                    {"error": "Not found"},
                )

            content_type = {
                "html": "text/html; charset=utf-8",
                "js": "text/javascript; charset=utf-8",
                "css": "text/css; charset=utf-8",
            }[name.rsplit(".", 1)[1]]

            self._send(
                200,
                (STATIC / name).read_bytes(),
                content_type,
            )

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

    return Handler


def main(argv: list[str] | None = None) -> None:
    from src.common.config import load_config
    from src.dashboard.backends import backend_from_env

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--host",
        default="127.0.0.1",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8501,
    )

    args = parser.parse_args(argv)

    print(
        "Preparing demo data and scoring engine "
        "(SIMULATED data, about 20 seconds the first time)..."
    )

    backend = backend_from_env()

    app = App(
        backend,
        load_config()["paths"]["reports_dir"],
    )

    httpd = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(app),
    )

    print(
        f"\nFraud Risk Console is running: "
        f"http://{args.host}:{args.port}\n"
        "Press Ctrl+C to stop."
    )

    try:
        httpd.serve_forever()

    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
