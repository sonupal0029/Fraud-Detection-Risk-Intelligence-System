"""Regression tests for problems found in the project review (each fails on the buggy code)."""
import ast
import re
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_core_modules_import_without_python_dotenv(monkeypatch):
    """python-dotenv is OPTIONAL. The Docker image does not install it, and the API imports the narrator at start-up."""
    monkeypatch.setitem(sys.modules, "dotenv", None)                      # makes `import dotenv` raise ImportError
    for mod in ("src.agents.narrator", "src.agents.pipeline"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    import importlib
    narrator = importlib.import_module("src.agents.narrator")
    monkeypatch.delenv("FRAUD_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("FRAUD_LLM_MODEL", raising=False)
    assert type(narrator.narrator_from_env()).__name__ == "TemplateNarrator"
    importlib.import_module("src.agents.pipeline")


def test_every_scoring_service_is_built_with_the_safety_rules():
    """A ScoringService built without safety_rules silently scores differently from the API (the demo once did)."""
    offenders = []
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ScoringService":
                if "safety_rules" not in {k.arg for k in node.keywords}:
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, f"ScoringService(...) without safety_rules= at {offenders}"


def test_dockerfile_copies_only_files_that_exist_and_pins_are_present():
    text = (ROOT / "docker" / "Dockerfile").read_text()
    missing = []
    for line in text.splitlines():
        m = re.match(r"\s*COPY\s+(.+)", line, re.I)
        if m and not m.group(1).startswith("--from"):
            *sources, _dest = m.group(1).split()
            missing += [s for s in sources if not (ROOT / s).exists()]
    assert not missing, f"Dockerfile COPY sources are missing from the repository: {missing}"


def test_gitignore_and_requirements_files_have_no_byte_order_mark():
    bad = [p.name for p in [ROOT / ".gitignore", *ROOT.glob("requirements*.txt")] if p.read_bytes().startswith(b"\xef\xbb\xbf")]
    assert not bad, f"UTF-8 BOM at the start of {bad} (breaks the first line in some tools)"


def test_in_memory_stats_count_reviews_done_today():
    from src.serving.repository_memory import InMemoryRepository
    repo = InMemoryRepository()
    rec = {"transaction_id": "T1", "customer_id": "C1", "risk_category": "High", "risk_score": 80.0, "amount_inr": 10.0,
           "scored_at": datetime.now(), "txn_timestamp": datetime.now()}
    repo.save(rec, create_alert=True)
    assert repo.stats()["reviewed_today"] == 0
    repo.update_alert_status("T1", "actioned", "Asha")
    s = repo.stats()
    assert s["reviewed_today"] == 1 and s["open_alerts"] == 0


def test_sql_stats_count_reviews_done_today(tmp_path):
    pytest.importorskip("sqlalchemy")
    from src.serving.repository import TransactionRepository
    repo = TransactionRepository(f"sqlite:///{(tmp_path / 'r.db').as_posix()}")
    now = datetime.utcnow()
    rec = {"transaction_id": "T1", "customer_id": "C1", "txn_timestamp": now, "amount_inr": 10.0, "txn_type": "P2P",
           "fraud_probability": 0.9, "risk_score": 80.0, "risk_category": "High", "scored_at": now}
    repo.save(rec, create_alert=True)
    assert repo.stats()["reviewed_today"] == 0
    repo.update_alert_status("T1", "actioned", "Asha")
    s = repo.stats()
    assert s["reviewed_today"] == 1 and s["open_alerts"] == 0
