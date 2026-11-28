import json

import numpy as np
import pandas as pd
import pytest

from src.common.exceptions import DataValidationError, NotFoundError
from src.mlops.drift import alert_rate_shift, drift_report, psi, score_psi, summarize
from src.mlops.registry import ModelRegistry, RegistryError
from src.mlops.retrain import paired_bootstrap_gain, promotion_gate, retrain_decision
from src.mlops.tracking import data_fingerprint, log_run

GOOD = {"passed": True, "reasons": []}


# ------------------------------------------------------------------ drift
def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20000)
    assert psi(a, rng.normal(size=20000)) < 0.02
    assert psi(a, rng.normal(loc=1.0, size=20000)) > 0.25


def test_psi_handles_binary_flags_and_empty_bins():
    ref = np.array([0] * 950 + [1] * 50)
    assert psi(ref, ref) == pytest.approx(0, abs=1e-9)
    assert psi(ref, np.array([0] * 700 + [1] * 300)) > 0.25
    assert np.isfinite(psi(np.array([0.0, 0.0, 1.0] * 200), np.zeros(600)))       # a bin becomes empty


def test_drift_report_flags_only_the_shifted_feature():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
    cur = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(2, 1, size=3000)})
    rep = drift_report(ref, cur, ["a", "b"])
    assert rep.iloc[0]["feature"] == "b" and rep.iloc[0]["status"] == "major"
    assert rep.set_index("feature").loc["a", "status"] == "stable"
    assert summarize(rep)["major"] == 1


def test_drift_refuses_tiny_samples():
    df = pd.DataFrame({"a": np.arange(50.0)})
    with pytest.raises(DataValidationError):
        drift_report(df, df, ["a"], min_rows=500)


# ------------------------------------------------------------------ registry
@pytest.fixture
def reg(tmp_path):
    art = tmp_path / "model.bin"
    art.write_bytes(b"v1-bytes")
    return ModelRegistry(tmp_path / "registry"), art, tmp_path


def test_register_creates_candidate_that_does_not_serve(reg):
    r, art, _ = reg
    v = r.register("sup", [art], {"pr_auc": 0.9})
    assert v == 1 and r.meta("sup", 1)["stage"] == "candidate" and r.production_version("sup") is None
    with pytest.raises(NotFoundError):
        r.artifact_path("sup", None, "model.bin")


def test_promote_requires_passing_gate_and_named_approver(reg):
    r, art, _ = reg
    r.register("sup", [art], {})
    with pytest.raises(RegistryError):
        r.promote("sup", 1, {"passed": False, "reasons": ["worse"]}, "alice")
    with pytest.raises(RegistryError):
        r.promote("sup", 1, GOOD, "  ")
    r.promote("sup", 1, GOOD, "alice")
    assert r.production_version("sup") == 1


def test_promote_archives_old_and_rollback_restores(reg):
    r, art, tmp = reg
    r.register("sup", [art], {}); r.promote("sup", 1, GOOD, "alice")
    art.write_bytes(b"v2-bytes"); r.register("sup", [art], {}); r.promote("sup", 2, GOOD, "alice")
    assert r.meta("sup", 1)["stage"] == "archived" and r.production_version("sup") == 2
    assert r.rollback("sup", "latency regression", "bob") == 1
    assert r.production_version("sup") == 1 and r.meta("sup", 2)["stage"] == "archived"
    actions = [a["action"] for a in r.audit_trail("sup")]
    assert actions == ["register", "promote", "register", "promote", "rollback"]
    with pytest.raises(RegistryError):
        r.rollback("sup", "again", "bob")                        # nothing older left


def test_tampered_artifact_is_detected(reg):
    r, art, _ = reg
    r.register("sup", [art], {}); r.promote("sup", 1, GOOD, "alice")
    (r.root / "sup" / "v1" / "model.bin").write_bytes(b"tampered")
    with pytest.raises(RegistryError, match="SHA-256"):
        r.artifact_path("sup", None, "model.bin")


def test_path_traversal_name_rejected(reg):
    r, art, _ = reg
    with pytest.raises(RegistryError):
        r.register("../evil", [art], {})


def test_missing_artifact_leaves_no_half_version(reg):
    r, art, tmp = reg
    with pytest.raises(NotFoundError):
        r.register("sup", [tmp / "nope.bin"], {})
    assert not list((r.root / "sup").glob("v1"))


# ------------------------------------------------------------------ retrain policy
CFG = {"feature_alert_share": 0.2, "max_model_age_days": 90}


def test_retrain_decision_paths():
    quiet = {"major_share": 0.0, "major": 0, "features": 20, "worst_feature": "x", "worst_psi": 0.01}
    loud = {"major_share": 0.3, "major": 6, "features": 20, "worst_feature": "amount_inr", "worst_psi": 0.9}
    assert retrain_decision(quiet, 10, 5000, 100, CFG)["action"] == "no action"
    assert retrain_decision(loud, 10, 5000, 100, CFG)["action"] == "retrain challenger"
    assert "too few new labels" in retrain_decision(loud, 10, 500, 3, CFG)["action"]
    assert retrain_decision(quiet, 200, 5000, 100, CFG)["trigger"] is True


def test_gate_rejects_insignificant_gain_and_higher_cost():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    s = y * 0.5 + rng.random(4000)
    same = paired_bootstrap_gain(y, s, s, n_boot=100)
    assert same["gain"] == 0 and not promotion_gate(same, 100, 100)["passed"]
    better = paired_bootstrap_gain(y, s, y * 3.0 + rng.random(4000), n_boot=100)
    assert promotion_gate(better, 100, 90)["passed"]
    assert not promotion_gate(better, 100, 150)["passed"]


# ------------------------------------------------------------------ tracking
def test_log_run_json_fallback_and_fingerprint(tmp_path):
    from src.mlops import tracking
    if tracking.mlflow is not None:
        pytest.skip("MLflow installed: the JSON fallback is not used")
    rid = log_run(tmp_path, "exp", "r1", {"a": 1}, {"pr_auc": 0.5, "note": "text-ignored"})
    data = json.loads(next((tmp_path / "exp").glob("*.json")).read_text())
    assert data["run_id"] == rid and data["metrics"] == {"pr_auc": 0.5}      # non-numeric metrics are dropped
    df = pd.DataFrame({"a": [1, 2, 3]})
    assert data_fingerprint(df) == data_fingerprint(df.copy()) != data_fingerprint(df.assign(a=[1, 2, 4]))


def test_psi_does_not_collapse_on_zero_heavy_data():
    """Regression test: deciles of a 99.5%-zeros column are all 0, which used to give PSI == 0 for ANY shift."""
    rng = np.random.default_rng(0)
    ref = np.where(rng.random(20000) < 0.995, 0.0, rng.random(20000))
    cur = np.where(rng.random(20000) < 0.95, 0.0, rng.random(20000))     # 10x more non-zero values
    assert psi(ref, cur) > 0.1


def test_score_drift_psi_is_weak_for_rare_events_but_alert_rate_is_not():
    """Documented limitation: 6x more high scores moves PSI only a little; the alert rate shows it clearly."""
    rng = np.random.default_rng(1)
    ref = np.where(rng.random(20000) < 0.995, rng.random(20000) * 0.004, 0.9)
    cur = np.where(rng.random(20000) < 0.97, rng.random(20000) * 0.004, 0.9)
    assert score_psi(ref, ref) < 0.01 and 0.02 < score_psi(ref, cur) < 0.25
    shift = alert_rate_shift(ref, cur, 0.5)
    assert 4 < shift["ratio"] < 8
