import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.ops import load_test
from src.ops.stats import percentile, summarize
from src.serving.schemas import TransactionIn


def test_percentile_nearest_rank_and_errors():
    data = list(range(1, 101))
    assert percentile(data, 50) == 50 and percentile(data, 95) == 95 and percentile(data, 99) == 99 and percentile(data, 100) == 100
    assert percentile([7], 99) == 7 and percentile([3, 1, 2], 0) == 1
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)
    s = summarize([1.0, 2.0, 3.0, 4.0])
    assert s["mean_ms"] == 2.5 and s["max_ms"] == 4.0


def test_load_test_payloads_are_valid_and_unique():
    payloads = [load_test.build_payload(i, "abc") for i in range(500)]
    assert len({p["transaction_id"] for p in payloads}) == 500
    for p in payloads[:50]:
        TransactionIn(**p)                                                  # the real schema accepts what the tester sends


class Stub(BaseHTTPRequestHandler):
    seen_keys: list = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        Stub.seen_keys.append(self.headers.get("X-API-Key"))
        n = len(Stub.seen_keys)
        code = 429 if n % 5 == 0 else 500 if n % 7 == 0 else 409 if n % 11 == 0 else 200
        body = json.dumps({"ok": True}).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a): pass


def test_load_tester_against_a_stub_server_counts_correctly():
    server = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        Stub.seen_keys = []
        r = load_test.run(f"http://127.0.0.1:{server.server_port}", "k-123", total=70, concurrency=5)
    finally:
        server.shutdown()
    assert sum(r["status_counts"].values()) == 70 and set(Stub.seen_keys) == {"k-123"}
    assert r["rate_limited"] == 14 and r["ok"] + r["rate_limited"] + r["client_errors"] + r["server_errors"] == 70
    assert r["server_errors"] > 0 and r["client_errors"] > 0 and r["ok"] > 0
    assert r["latency_ok_only"]["n"] == r["ok"]                            # latency only counts successes
    assert "rate_limited(429)=14" in load_test.format_report(r)


def test_load_tester_reports_connection_failures_as_no_response():
    r = load_test.run("http://127.0.0.1:9", None, total=6, concurrency=2, timeout=1.0)   # nothing listens on port 9
    assert r["no_response"] == 6 and r["ok"] == 0 and "latency_ok_only" not in r


def test_benchmark_runs_end_to_end_when_the_engine_exists():
    from src.common.config import load_config
    cfg = load_config()
    if not (cfg["paths"]["models_dir"] / "upi" / "risk_engine.joblib").exists():
        pytest.skip("trained engine not available")
    from src.ops.benchmark import run
    report = run(n=40, threads=2, customers=20)
    assert "1 thread" in report and "| 128 |" in report


# ------------------------------------------------------------------ model card
def _write_inputs(tmp_path):
    import pandas as pd
    reports, models = tmp_path / "reports", tmp_path / "models"
    (models / "upi").mkdir(parents=True); reports.mkdir()
    pd.DataFrame([
        {"model": "random_forest", "test_pr_auc": 0.8123, "test_pr_auc_ci_low": 0.70, "test_pr_auc_ci_high": 0.91, "test_roc_auc": 0.97,
         "test_precision": 0.55, "test_recall": 0.70, "test_fpr": 0.003, "test_cost_saving_pct": 90.0, "test_tp": 7, "test_fp": 6, "test_fn": 3, "test_tn": 984},
        {"model": "logistic_regression", "test_pr_auc": 0.2, "test_pr_auc_ci_low": 0.1, "test_pr_auc_ci_high": 0.3, "test_roc_auc": 0.9,
         "test_precision": 0.1, "test_recall": 0.8, "test_fpr": 0.02, "test_cost_saving_pct": 80.0, "test_tp": 8, "test_fp": 70, "test_fn": 2, "test_tn": 920}]).to_csv(reports / "model_comparison_upi.csv", index=False)
    pd.DataFrame([{"candidate": "platt", "val_cv_log_loss": 0.0037, "test_brier": 0.001, "test_log_loss": 0.004, "test_ece_tail": 0.0009, "test_mean_predicted_pct": 0.3, "test_observed_fraud_pct": 0.35}]).to_csv(reports / "calibration_upi.csv", index=False)
    pd.DataFrame([{"category": "Low", "transactions": 990, "share_of_traffic_pct": 99.0, "frauds": 3, "fraud_rate_pct": 0.3, "share_of_all_frauds_pct": 30.0}]).to_csv(reports / "risk_bands_upi.csv", index=False)
    (models / "upi" / "selection.json").write_text(json.dumps({"selected_model": "random_forest", "rule": "lowest validation business cost", "fp_cost_assumption": 50}))
    return reports, models


def test_model_card_uses_only_values_from_the_result_files(tmp_path):
    from src.common.config import load_config
    from src.ops.model_card import build
    reports, models = _write_inputs(tmp_path)
    text = build("upi", load_config(), reports, models)
    assert "0.8123" in text and "**10 fraud**" in text and "Test set: 1,000 transactions" in text
    assert "`platt` calibrator, chosen by lowest cross-validated log loss on validation" in text     # states the REAL selection rule
    assert "SIMULATED" in text and "human oversight" in text.lower() and "blind spot" in text.lower()
    assert "{" not in text and "}" not in text                                                       # no unfilled template fields


def test_model_card_fails_clearly_when_inputs_are_missing(tmp_path):
    from src.common.config import load_config
    from src.common.exceptions import FraudPlatformError
    from src.ops.model_card import build
    with pytest.raises(FraudPlatformError, match="Run the earlier phases"):
        build("upi", load_config(), tmp_path, tmp_path)
