"""Dashboard logic with NO Streamlit in it, so it can be unit-tested. The UI file only draws.

Privacy: customer identifiers are masked before they reach the screen (same rule as the agents).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.agents.models import ReviewDecision, mask_id
from src.risk.engine import CATEGORIES

DECISIONS = {
    "Approve the recommendation": "approve_recommendation",
    "Reject the recommendation": "reject_recommendation",
    "Escalate to a senior analyst": "escalate",
    "Mark as false positive": "mark_false_positive",
}
CATEGORY_ORDER = list(reversed(CATEGORIES))              # most severe first for display


def format_inr(value: float) -> str:
    return f"INR {value:,.0f}"


def alerts_frame(alerts: list[dict]) -> pd.DataFrame:
    cols = ["transaction_id", "risk_category", "risk_score", "amount_inr", "customer", "status", "top_signal", "created_at"]
    if not alerts:
        return pd.DataFrame(columns=cols)
    rows = []
    for a in alerts:
        signals = a.get("top_signals") or []
        rows.append({"transaction_id": a["transaction_id"], "risk_category": a["risk_category"],
                     "risk_score": round(float(a["risk_score"]), 1), "amount_inr": float(a.get("amount_inr") or 0),
                     "customer": mask_id(a.get("customer_id", "")), "status": a["status"],
                     "top_signal": signals[0] if signals else "", "created_at": a["created_at"]})
    df = pd.DataFrame(rows, columns=cols)
    df["_sev"] = df["risk_category"].map({c: i for i, c in enumerate(CATEGORY_ORDER)}).fillna(len(CATEGORY_ORDER))
    return df.sort_values(["_sev", "risk_score"], ascending=[True, False]).drop(columns="_sev").reset_index(drop=True)


def category_counts(stats: dict) -> pd.DataFrame:
    by = stats.get("by_category", {})
    return pd.DataFrame({"category": CATEGORY_ORDER,
                         "transactions": [by.get(c, {}).get("transactions", 0) for c in CATEGORY_ORDER],
                         "value_inr": [by.get(c, {}).get("value_inr", 0.0) for c in CATEGORY_ORDER]})


def kpis(stats: dict) -> dict:
    total = stats.get("total_transactions", 0)
    by = stats.get("by_category", {})
    flagged = sum(by.get(c, {}).get("transactions", 0) for c in ("High", "Critical"))
    return {"total": total, "open_alerts": stats.get("open_alerts", 0), "flagged": flagged,
            "flag_rate_pct": 100 * flagged / total if total else 0.0,
            "critical": by.get("Critical", {}).get("transactions", 0),
            "reviewed_today": stats.get("reviewed_today", 0)}


def build_decision(label: str, reviewer: str, notes: str, confirmed_fraud: str) -> ReviewDecision:
    """Turn form inputs into a validated decision, or raise ValueError with a message safe to show the analyst."""
    if label not in DECISIONS:
        raise ValueError("Choose a decision.")
    confirmed = {"Yes, confirmed fraud": True, "No, legitimate": False}.get(confirmed_fraud)
    try:
        return ReviewDecision(decision=DECISIONS[label], reviewer=reviewer.strip(), notes=notes.strip(), confirmed_fraud=confirmed)
    except ValidationError as exc:
        msgs = []
        for e in exc.errors():
            field = e["loc"][0] if e["loc"] else "form"
            msgs.append({"reviewer": "Enter your name (at least 2 characters).",
                         "notes": "Write a short justification (at least 5 characters)."}.get(field, e["msg"]))
        raise ValueError(" ".join(dict.fromkeys(msgs))) from exc


def explanation_frame(expl: dict) -> pd.DataFrame:
    rows = expl.get("top_contributions", [])
    if not rows:
        return pd.DataFrame(columns=["feature", "contribution"])
    return pd.DataFrame(rows).set_index("feature")[["contribution"]].sort_values("contribution")


def report_tables(reports_dir: Path, dataset: str) -> dict[str, pd.DataFrame]:
    """Whichever Phase 3-5 result tables exist on disk. Missing files are skipped, never invented."""
    names = {"Model comparison (test set)": f"model_comparison_{dataset}.csv",
             "Calibration": f"calibration_{dataset}.csv", "Risk bands": f"risk_bands_{dataset}.csv"}
    return {title: pd.read_csv(Path(reports_dir) / f) for title, f in names.items() if (Path(reports_dir) / f).exists()}


def registry_overview(registry, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    versions = registry.list_versions(name) if (registry.root / name).exists() else []
    v = pd.DataFrame([{"version": m["version"], "stage": m["stage"], "created_at": m["created_at"],
                       "pr_auc": m["metrics"].get("pr_auc"), "notes": m["notes"]} for m in versions])
    a = pd.DataFrame(registry.audit_trail(name)) if versions else pd.DataFrame()
    return v, a
