"""Dashboard: pure logic, backends, and a smoke run of the Streamlit script against a fake `streamlit`."""
import json
import runpy
import sys
import types
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.agents.models import ReviewDecision
from src.agents.pipeline import InvestigationPipeline
from src.dashboard import backends, logic
from src.dashboard.backends import ApiBackend, BackendError, LocalBackend
from src.explain.shapley import ShapleyExplainer
from src.serving.online_features import InMemoryFeatureStore
from src.serving.repository_memory import InMemoryRepository
from src.serving.service import ScoringService

T0 = datetime(2026, 3, 2, 10, 0)


def txn(i, minutes, amount=500.0, **kw):
    base = {"transaction_id": f"TXN{i}", "customer_id": "CUSTOMER00042", "timestamp": T0 + timedelta(minutes=minutes),
            "amount_inr": amount, "txn_type": "P2P", "payee_id": "PAYEE00001", "device_id": "DEVICE00042-A",
            "city": "Pune", "merchant_category": "p2p_transfer"}
    return {**base, **kw}


@pytest.fixture
def backend(toy_engine):
    repo = InMemoryRepository()
    svc = ScoringService(toy_engine, InMemoryFeatureStore(), repo, "High", "toy+platt")
    for i in range(8):
        svc.process(txn(i, i * 30))
    svc.process(txn(100, 300, amount=12_000.0, device_id="DEVICE99999-Z", payee_id="PAYEE77777", city="Delhi"))
    names = toy_engine.feature_names
    bg = pd.DataFrame({n: toy_engine.feature_ref[n][::40][:120] for n in names})
    explainer = ShapleyExplainer(lambda X: toy_engine.sup_model.predict_proba(X[names])[:, 1], bg, n_permutations=8, seed=0)
    return LocalBackend(repo, InvestigationPipeline(repo), explainer)


# ------------------------------------------------------------------ logic
def test_alerts_frame_masks_customers_and_sorts_by_severity(backend):
    alerts = backend.alerts()
    assert alerts, "the risky transaction should have produced an alert"
    df = logic.alerts_frame(alerts)
    assert "CUSTOMER00042" not in df.to_string() and df.loc[0, "customer"] == "CU***42"
    mixed = [{"transaction_id": "a", "risk_category": "High", "risk_score": 75, "status": "open", "created_at": 1, "customer_id": "X" * 9},
             {"transaction_id": "b", "risk_category": "Critical", "risk_score": 60, "status": "open", "created_at": 2, "customer_id": "Y" * 9},
             {"transaction_id": "c", "risk_category": "High", "risk_score": 90, "status": "open", "created_at": 3, "customer_id": "Z" * 9}]
    assert logic.alerts_frame(mixed)["transaction_id"].tolist() == ["b", "c", "a"]       # severity first, then score
    assert logic.alerts_frame([]).empty


def test_kpis_and_category_counts_handle_empty():
    assert logic.kpis({})["flag_rate_pct"] == 0.0
    k = logic.kpis({"total_transactions": 200, "open_alerts": 3,
                    "by_category": {"High": {"transactions": 4, "value_inr": 1}, "Critical": {"transactions": 1, "value_inr": 1}}})
    assert k["flagged"] == 5 and k["flag_rate_pct"] == 2.5
    assert logic.category_counts({})["transactions"].sum() == 0


def test_reviewed_today_kpi():
    stats = {
        "total_transactions": 100,
        "open_alerts": 4,
        "reviewed_today": 3,
        "by_category": {
            "High": {
                "transactions": 8,
                "value_inr": 5000,
            },
            "Critical": {
                "transactions": 2,
                "value_inr": 3000,
            },
        },
    }

    result = logic.kpis(stats)

    assert result["reviewed_today"] == 3
    assert result["total"] == 100
    assert result["open_alerts"] == 4


def test_build_decision_validates_with_friendly_messages():
    ok = logic.build_decision("Escalate to a senior analyst", " Asha ", "needs senior eyes", "Not sure yet")
    assert ok.decision == "escalate" and ok.reviewer == "Asha" and ok.confirmed_fraud is None
    with pytest.raises(ValueError, match="name"):
        logic.build_decision("Escalate to a senior analyst", "", "needs senior eyes", "Not sure yet")
    with pytest.raises(ValueError, match="justification"):
        logic.build_decision("Escalate to a senior analyst", "Asha", "ok", "Not sure yet")
    with pytest.raises(ValueError, match="false positive"):
        logic.build_decision("Mark as false positive", "Asha", "customer confirmed", "Yes, confirmed fraud")
    fp = logic.build_decision("Mark as false positive", "Asha", "customer confirmed", "Not sure yet")
    assert fp.confirmed_fraud is False
    with pytest.raises(ValueError):
        logic.build_decision("Do something else", "Asha", "whatever text", "Not sure yet")


def test_report_tables_skips_missing_files(tmp_path):
    assert logic.report_tables(tmp_path, "upi") == {}
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "risk_bands_upi.csv", index=False)
    assert list(logic.report_tables(tmp_path, "upi")) == ["Risk bands"]


def test_registry_overview_empty_and_filled(tmp_path):
    from src.mlops.registry import ModelRegistry
    reg = ModelRegistry(tmp_path / "r")
    v, a = logic.registry_overview(reg, "none")
    assert v.empty and a.empty
    art = tmp_path / "m.bin"; art.write_bytes(b"x")
    reg.register("m", [art], {"pr_auc": 0.5})
    v, a = logic.registry_overview(reg, "m")
    assert v.loc[0, "stage"] == "candidate" and len(a) == 1


# ------------------------------------------------------------------ local backend end to end
def test_full_case_flow_through_backend(backend):
    tid = backend.alerts()[0]["transaction_id"]
    assert backend.investigation(tid) is None
    report = backend.investigate(tid)
    assert report["status"] == "pending_human_review"
    assert backend.investigation(tid)["investigation_id"] == f"INV-{tid}"
    expl = backend.explanation(tid)
    assert expl["top_contributions"] and "supervised" in expl["explained_quantity"]
    done = backend.decide(tid, logic.build_decision("Approve the recommendation", "Asha", "evidence is consistent", "Yes, confirmed fraud"))
    assert done["status"] == "reviewed" and done["review"]["reviewer"] == "Asha"
    assert backend.alerts(status="open") == [] and backend.alerts(status="actioned")        # alert left the open queue
    with pytest.raises(BackendError, match="already been reviewed"):
        backend.decide(tid, ReviewDecision(decision="escalate", reviewer="Bo", notes="second try"))
    with pytest.raises(BackendError):
        backend.transaction("NOPE")
    with pytest.raises(BackendError):
        backend.investigate("NOPE")


def test_stats_match_between_repo_and_kpis(backend):
    k = logic.kpis(backend.stats())
    assert k["total"] == 9 and k["open_alerts"] == len(backend.alerts())


# ------------------------------------------------------------------ API backend (HTTP faked)
class FakeResp:
    def __init__(self, payload): self.payload = payload
    def read(self): return json.dumps(self.payload).encode()
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_api_backend_builds_requests_and_maps_errors(monkeypatch):
    seen = []

    def fake_open(req, timeout):
        seen.append((req.method, req.full_url, req.headers.get("X-api-key"), req.data))
        if req.full_url.endswith("/missing"):
            raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
        if "/boom" in req.full_url:
            raise urllib.error.URLError("refused")
        return FakeResp({"ok": True})

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    api = ApiBackend("http://x:8000/", "secret")
    api.alerts(10, "open")
    assert seen[0][:3] == ("GET", "http://x:8000/v1/alerts?limit=10&status=open", "secret")
    api.decide("T1", ReviewDecision(decision="escalate", reviewer="Asha", notes="needs senior"))
    assert seen[1][0] == "POST" and json.loads(seen[1][3])["reviewer"] == "Asha"
    assert api._request("GET", "/missing") is None
    with pytest.raises(BackendError, match="Cannot reach"):
        api._request("GET", "/boom")


# ------------------------------------------------------------------ UI smoke test with a fake streamlit
def _fake_streamlit(page: str, submit: bool = False):
    st = MagicMock(name="streamlit")
    st.session_state = {}
    st.cache_resource = lambda *a, **k: (lambda f: f) if not (a and callable(a[0])) else a[0]
    st.columns.side_effect = lambda spec, **k: [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
    st.sidebar.radio.return_value = page
    st.sidebar.button.return_value = False
    st.radio.side_effect = lambda label, options, **k: options[0]
    st.multiselect.side_effect = lambda label, options, default=None, **k: default or options
    st.selectbox.side_effect = lambda label, options, **k: options[0]
    st.text_input.return_value = "Asha"
    st.text_area.return_value = "evidence is consistent"
    st.checkbox.return_value = True
    st.button.return_value = False
    st.form_submit_button.return_value = submit
    return st


@pytest.mark.parametrize("page", ["Overview", "Alert queue", "Models & MLOps", "About"])
def test_ui_script_runs_each_page(page, backend, monkeypatch):
    fake = _fake_streamlit(page)
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setattr(backends, "backend_from_env", lambda: backend)
    runpy.run_path(str(Path("src/dashboard/app.py")), run_name="__main__")
    assert not fake.error.called, fake.error.call_args_list


def test_ui_records_decision_when_form_submitted(backend, monkeypatch):
    tid = backend.alerts()[0]["transaction_id"]
    backend.investigate(tid)
    fake = _fake_streamlit("Alert queue", submit=True)
    fake.selectbox.side_effect = lambda label, options, **k: options[0] if label != "Decision" else "Escalate to a senior analyst"
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setattr(backends, "backend_from_env", lambda: backend)
    runpy.run_path(str(Path("src/dashboard/app.py")), run_name="__main__")
    assert backend.investigation(tid)["status"] == "reviewed"
    assert backend.investigation(tid)["review"]["decision"] == "escalate"


# ------------------------------------------------------------------ demo bootstrap
def test_ensure_demo_data_builds_only_when_something_is_missing(tmp_path, monkeypatch):
    import src.common.config as config_mod
    from src.data import build_dataset
    cfg = {"paths": {"raw_dir": tmp_path / "raw", "processed_dir": tmp_path / "processed"}}
    monkeypatch.setattr(config_mod, "load_config", lambda *a, **k: cfg)
    calls = []

    def fake_run(*a, **k):
        calls.append(1)
        for d in cfg["paths"].values():
            d.mkdir(parents=True, exist_ok=True)
        (cfg["paths"]["raw_dir"] / build_dataset.RAW_FILENAME).write_text("x")
        (cfg["paths"]["processed_dir"] / "metadata.json").write_text("{}")
        for p in ("train", "val", "test"):
            (cfg["paths"]["processed_dir"] / f"{p}.csv").write_text("x")
    monkeypatch.setattr(build_dataset, "run", fake_run)
    assert backends.ensure_demo_data() is True and len(calls) == 1          # nothing there: it builds
    assert backends.ensure_demo_data() is False and len(calls) == 1         # everything there: it does not rebuild
    (cfg["paths"]["processed_dir"] / "val.csv").unlink()
    assert backends.ensure_demo_data() is True and len(calls) == 2          # one file missing: it rebuilds
