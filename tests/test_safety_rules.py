"""The post-model rule layer: it only raises categories, never edits the ML probability, and says why."""
from datetime import datetime, timedelta

import pytest

from src.risk.safety_rules import apply_safety_rules
from src.serving.online_features import InMemoryFeatureStore
from src.serving.repository_memory import InMemoryRepository
from src.serving.service import ScoringService

RULES = {"enabled": True, "extreme_ratio": 50, "min_amount_inr": 20_000, "min_category": "High"}
CUTS = [40, 70, 90]


def feats(ratio=100.0, amount=50_000.0, cold=0):
    return {"amount_to_avg_ratio": ratio, "amount_inr": amount, "is_cold_start": cold}


def test_rule_raises_low_to_high_with_a_plain_reason():
    score, cat, why = apply_safety_rules(feats(), 0.0, "Low", RULES, CUTS)
    assert cat == "High" and score == 70.0 and len(why) == 1
    assert why[0].startswith("RULE:") and "100x this customer's average" in why[0]


@pytest.mark.parametrize("f", [feats(ratio=49.9), feats(amount=19_999.0), feats(cold=1)])
def test_rule_does_not_fire_below_thresholds_or_for_cold_start(f):
    assert apply_safety_rules(f, 12.0, "Low", RULES, CUTS) == (12.0, "Low", [])


def test_rule_never_lowers_an_already_higher_result():
    assert apply_safety_rules(feats(), 95.0, "Critical", RULES, CUTS)[:2] == (95.0, "Critical")
    s, c, why = apply_safety_rules(feats(), 75.0, "High", RULES, CUTS)
    assert (s, c) == (75.0, "High") and why                                  # reason still reported, result unchanged


def test_disabled_or_missing_config_is_a_no_op():
    assert apply_safety_rules(feats(), 0.0, "Low", None, CUTS) == (0.0, "Low", [])
    assert apply_safety_rules(feats(), 0.0, "Low", {**RULES, "enabled": False}, CUTS) == (0.0, "Low", [])


def _txn(i, minutes, amount):
    return {"transaction_id": f"R{i}", "customer_id": "C1", "timestamp": datetime(2026, 3, 2, 10) + timedelta(minutes=minutes),
            "amount_inr": amount, "txn_type": "P2P", "payee_id": "P1", "merchant_category": "p2p_transfer",
            "device_id": "D1", "city": "Pune"}


def test_service_applies_rule_but_leaves_ml_probability_untouched(toy_engine):
    def run(rules):
        svc = ScoringService(toy_engine, InMemoryFeatureStore(), InMemoryRepository(), "High", "toy", safety_rules=rules)
        for i in range(6):
            svc.process(_txn(i, i * 60, 300.0))
        return svc.process(_txn(99, 400, 90_000.0))                           # 300x this customer's average
    plain, ruled = run(None), run(RULES)
    assert ruled["fraud_probability"] == plain["fraud_probability"]            # the model's number is identical
    assert ruled["risk_category"] == "High" and ruled["is_alert"] is True
    assert ruled["top_signals"][0].startswith("RULE:") and "analyst" in ruled["recommended_action"].lower()
    assert ruled["risk_score"] >= 70 and ruled["risk_score"] >= plain["risk_score"]
