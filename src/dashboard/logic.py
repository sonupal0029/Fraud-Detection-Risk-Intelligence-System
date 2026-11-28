
"""Dashboard logic with NO Streamlit in it, so it can be unit-tested.

Privacy: customer identifiers are masked before they reach the screen.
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

CATEGORY_ORDER = list(reversed(CATEGORIES))


def format_inr(value: float) -> str:
    return f"INR {value:,.0f}"


def alerts_frame(alerts: list[dict]) -> pd.DataFrame:
    cols = [
        "transaction_id",
        "risk_category",
        "risk_score",
        "amount_inr",
        "customer",
        "status",
        "top_signal",
        "created_at",
    ]

    if not alerts:
        return pd.DataFrame(columns=cols)

    rows = []

    for alert in alerts:
        signals = alert.get("top_signals") or []

        rows.append({
            "transaction_id": alert["transaction_id"],
            "risk_category": alert["risk_category"],
            "risk_score": round(float(alert["risk_score"]), 1),
            "amount_inr": float(alert.get("amount_inr") or 0),
            "customer": mask_id(alert.get("customer_id", "")),
            "status": alert["status"],
            "top_signal": signals[0] if signals else "",
            "created_at": alert["created_at"],
        })

    df = pd.DataFrame(rows, columns=cols)

    df["_sev"] = (
        df["risk_category"]
        .map({category: i for i, category in enumerate(CATEGORY_ORDER)})
        .fillna(len(CATEGORY_ORDER))
    )

    return (
        df.sort_values(
            ["_sev", "risk_score"],
            ascending=[True, False],
        )
        .drop(columns="_sev")
        .reset_index(drop=True)
    )


def category_counts(stats: dict) -> pd.DataFrame:
    by = stats.get("by_category", {})

    return pd.DataFrame({
        "category": CATEGORY_ORDER,
        "transactions": [
            by.get(category, {}).get("transactions", 0)
            for category in CATEGORY_ORDER
        ],
        "value_inr": [
            by.get(category, {}).get("value_inr", 0.0)
            for category in CATEGORY_ORDER
        ],
    })


def kpis(stats: dict) -> dict:
    """Calculate dashboard KPI values, including reviews completed today."""

    total = stats.get("total_transactions", 0)
    by = stats.get("by_category", {})

    flagged = sum(
        by.get(category, {}).get("transactions", 0)
        for category in ("High", "Critical")
    )

    return {
        "total": total,
        "open_alerts": stats.get("open_alerts", 0),
        "flagged": flagged,
        "flag_rate_pct": (
            100 * flagged / total if total else 0.0
        ),
        "critical": by.get("Critical", {}).get("transactions", 0),
        "reviewed_today": stats.get("reviewed_today", 0),
    }


def build_decision(
    label: str,
    reviewer: str,
    notes: str,
    confirmed_fraud: str,
) -> ReviewDecision:
    """Validate analyst decision form inputs."""

    if label not in DECISIONS:
        raise ValueError("Choose a decision.")

    confirmed = {
        "Yes, confirmed fraud": True,
        "No, legitimate": False,
    }.get(confirmed_fraud)

    try:
        return ReviewDecision(
            decision=DECISIONS[label],
            reviewer=reviewer.strip(),
            notes=notes.strip(),
            confirmed_fraud=confirmed,
        )

    except ValidationError as exc:
        msgs = []

        for error in exc.errors():
            field = error["loc"][0] if error["loc"] else "form"

            msgs.append({
                "reviewer": "Enter your name (at least 2 characters).",
                "notes": "Write a short justification (at least 5 characters).",
            }.get(field, error["msg"]))

        raise ValueError(
            " ".join(dict.fromkeys(msgs))
        ) from exc


def explanation_frame(expl: dict) -> pd.DataFrame:
    rows = expl.get("top_contributions", [])

    if not rows:
        return pd.DataFrame(
            columns=["feature", "contribution"]
        )

    return (
        pd.DataFrame(rows)
        .set_index("feature")[["contribution"]]
        .sort_values("contribution")
    )


def report_tables(
    reports_dir: Path,
    dataset: str,
) -> dict[str, pd.DataFrame]:
    """Load available Phase 3-5 result tables."""

    names = {
        "Model comparison (test set)": f"model_comparison_{dataset}.csv",
        "Calibration": f"calibration_{dataset}.csv",
        "Risk bands": f"risk_bands_{dataset}.csv",
    }

    return {
        title: pd.read_csv(Path(reports_dir) / filename)
        for title, filename in names.items()
        if (Path(reports_dir) / filename).exists()
    }


def registry_overview(
    registry,
    name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    versions = (
        registry.list_versions(name)
        if (registry.root / name).exists()
        else []
    )

    version_df = pd.DataFrame([
        {
            "version": item["version"],
            "stage": item["stage"],
            "created_at": item["created_at"],
            "pr_auc": item["metrics"].get("pr_auc"),
            "notes": item["notes"],
        }
        for item in versions
    ])

    audit_df = (
        pd.DataFrame(registry.audit_trail(name))
        if versions
        else pd.DataFrame()
    )

    return version_df, audit_df
