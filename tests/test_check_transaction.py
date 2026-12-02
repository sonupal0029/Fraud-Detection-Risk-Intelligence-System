"""The command-line checker: report wording (pure) and a real end-to-end score on simulated data."""
import pytest

from src.common.config import load_config
from src.serving import check_transaction as ct

REC = {"transaction_id": "T1", "customer_id": "C1", "amount_inr": 1234.5, "txn_type": "P2P", "risk_category": "High",
       "risk_score": 71.2, "fraud_probability": 0.4321, "recommended_action": "Route to a fraud analyst for manual review.",
       "confidence": "Medium", "confidence_notes": "", "top_signals": ["amount is 9x usual"]}


def test_report_never_declares_fraud_and_shows_human_decision():
    text = ct.format_report(REC)
    assert "SUSPICIOUS" in text and "43.2%" in text and "amount is 9x usual" in text
    assert "analyst makes the decision" in text
    assert "is fraud" not in text.lower()
    assert "()" not in text                       # empty confidence notes are not printed as "()"


@pytest.mark.parametrize("cat", ["Low", "Medium", "High", "Critical"])
def test_every_category_has_a_verdict(cat):
    assert cat in ct.VERDICTS and ct.format_report({**REC, "risk_category": cat})


def _artifacts_ready():
    cfg = load_config()
    return (cfg["paths"]["models_dir"] / "upi" / "risk_engine.joblib").exists()


@pytest.mark.skipif(not _artifacts_ready(), reason="trained model not built")
def test_end_to_end_normal_vs_odd_payment(capsys):
    service, history = ct.build_checker()
    cmds = ct.example_commands(history)
    assert len(cmds) == 2
    import shlex
    def run(cmd, tid):
        args = shlex.split(cmd.split("\n", 1)[1])[3:]
        kv = dict(zip(args[::2], args[1::2]))
        return ct.check(service, history["timestamp"].max(), kv["--customer"], kv["--payee"], float(kv["--amount"]),
                        kv["--type"], kv.get("--device"), kv.get("--city"), None, kv["--timestamp"], tid)[0]
    normal, odd = run(cmds[0], "N1"), run(cmds[1], "O1")
    order = ["Low", "Medium", "High", "Critical"]
    assert order.index(odd["risk_category"]) > order.index(normal["risk_category"])
    assert odd["fraud_probability"] > normal["fraud_probability"]
    assert odd["risk_category"] in ("High", "Critical")


@pytest.mark.skipif(not _artifacts_ready(), reason="trained model not built")
def test_cli_rejects_invalid_amount_with_clear_message():
    with pytest.raises(SystemExit) as e:
        ct.main(["--customer", "CUST00000", "--payee", "P1", "--amount", "-5", "--type", "P2P"])
    assert "Invalid transaction" in str(e.value)
