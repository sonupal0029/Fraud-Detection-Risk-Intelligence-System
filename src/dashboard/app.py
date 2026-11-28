"""Streamlit analyst dashboard.   Run:  streamlit run src/dashboard/app.py

Demo mode (default): replays SIMULATED traffic in this process. No Docker needed.
API mode:            set DASHBOARD_API_URL=http://localhost:8000 (and FRAUD_API_KEY) to use the Phase 6/7 service.

Design rules shown on screen:
  * the fraud probability comes from the ML model; AI text only explains it
  * nothing is blocked automatically; an analyst decision is required and recorded with a name
  * customer identifiers are masked
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # so `streamlit run` can import the src package

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.agents.models import mask_id  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.dashboard import backends, logic  # noqa: E402
from src.mlops.registry import ModelRegistry  # noqa: E402

DATASET = os.getenv("DASHBOARD_DATASET", "upi")
CATEGORY_ICON = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}

st.set_page_config(page_title="Fraud Risk Console", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Scoring simulated traffic (first load only)...")
def get_backend():
    return backends.backend_from_env()


def guarded(fn, *args, default=None):
    """Show friendly errors instead of stack traces."""
    try:
        return fn(*args)
    except backends.BackendError as exc:
        st.error(str(exc))
        return default
    except Exception:                                    # unexpected: log detail server-side, keep the UI alive
        st.error("Something went wrong. The details were written to the server log.")
        import logging
        logging.getLogger("dashboard").exception("Dashboard error")
        return default


# ---------------------------------------------------------------------------------------- pages
def page_overview(be):
    st.header("Overview")
    stats = guarded(be.stats, default={})
    if not stats:
        return

    k = logic.kpis(stats)

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Transactions scored",
        f"{k['total']:,}",
    )

    c2.metric(
        "Open alerts",
        f"{k['open_alerts']:,}",
    )

    c3.metric(
        "High + Critical",
        f"{k['flagged']:,}",
        f"{k['flag_rate_pct']:.2f}% of traffic",
        delta_color="off",
    )

    c4.metric(
        "Critical",
        f"{k['critical']:,}",
    )

    c5.metric(
        "Reviewed today",
        f"{k['reviewed_today']:,}",
    )

    left, right = st.columns(2)
    counts = logic.category_counts(stats)
    left.subheader("Transactions by risk category")
    left.bar_chart(counts.set_index("category")["transactions"])
    right.subheader("Value by risk category (INR)")
    right.bar_chart(counts.set_index("category")["value_inr"])
    st.caption("Risk categories are policy bands over the model's calibrated probability, not separate models.")


def page_queue(be):
    st.header("Alert queue and case review")
    status = st.radio("Show", ["open", "all"], horizontal=True)
    alerts = guarded(be.alerts, 200, None if status == "all" else "open", default=[])
    frame = logic.alerts_frame(alerts)
    if frame.empty:
        st.success("No alerts in this view.")
        return
    cats = st.multiselect("Category", logic.CATEGORY_ORDER, default=[c for c in logic.CATEGORY_ORDER if c in ("Critical", "High")])
    view = frame[frame["risk_category"].isin(cats)] if cats else frame
    st.dataframe(view, use_container_width=True, hide_index=True)
    if view.empty:
        st.info("No alerts match the selected categories.")
        return
    tid = st.selectbox("Open a case", view["transaction_id"].tolist(),
                       format_func=lambda t: f"{t}  ({view.set_index('transaction_id').loc[t, 'risk_category']}, "
                                             f"score {view.set_index('transaction_id').loc[t, 'risk_score']})")
    st.divider()
    show_case(be, tid)


def show_case(be, tid: str):
    tx = guarded(be.transaction, tid)
    if tx is None:
        return
    st.subheader(f"{CATEGORY_ICON.get(tx['risk_category'], '')} Case {tid}")
    a, b, c, d = st.columns(4)
    a.metric("Fraud probability (ML model)", f"{tx['fraud_probability'] * 100:.1f}%")
    b.metric("Risk score", f"{tx['risk_score']:.0f} / 100")
    c.metric("Category", tx["risk_category"])
    d.metric("Amount", logic.format_inr(tx["amount_inr"]))
    st.write(f"**Confidence:** {tx.get('confidence', 'n/a')} · **Customer:** {mask_id(tx['customer_id'])} · "
             f"**Type:** {tx['txn_type']} · **City:** {tx.get('city', 'n/a')}")
    st.write("**Unusual signals (from the risk engine):**")
    for s in tx.get("top_signals") or ["none recorded"]:
        st.write(f"- {s}")

    tab_exp, tab_inv = st.tabs(["Why did the model score this? (feature contributions)", "Investigation report and decision"])
    with tab_exp:
        expl = guarded(be.explanation, tid)
        if expl and expl.get("top_contributions"):
            st.caption(f"Explains the model's raw probability {expl['model_probability']:.3f} versus an average of "
                       f"{expl['background_average']:.3f} for normal transactions. Positive = pushes the score up. "
                       "This describes the model, not the cause of any fraud.")
            st.bar_chart(logic.explanation_frame(expl))
        else:
            st.info("No feature explanation is available for this transaction.")
    with tab_inv:
        show_investigation(be, tid)


def show_investigation(be, tid: str):
    report = guarded(be.investigation, tid)
    if report is None:
        st.info("No investigation has been run for this alert yet.")
        if st.button("Run the investigation agents", key=f"run-{tid}"):
            with st.spinner("Agents are gathering evidence..."):
                report = guarded(be.investigate, tid)
            if report:
                st.rerun()
        return
    st.info("AI-assisted summary. The probability above comes from the ML model; the text below only explains it "
            "from the listed evidence. It cannot approve, block or release a payment.")
    st.write(report["summary"])
    st.write(f"**Explanation** ({report['explanation_source']}):")
    st.write(report["explanation"])
    st.write("**Evidence**")
    for e in report["evidence"]:
        st.write(f"- `{e['id']}` {e['statement']}")
    rec = report["recommendation"]
    st.write(f"**Suggested next steps** (priority: {rec.get('priority', 'n/a')})")
    for step in rec["next_steps"]:
        st.write(f"- {step}")
    st.caption("Policies cited: " + ", ".join(p["id"] for p in rec["policy_references"]) + " (fictional demo policy)")
    with st.expander("Limitations and agent execution log"):
        for lim in report["limitations"]:
            st.write(f"- {lim}")
        st.dataframe(pd.DataFrame([{"agent": e["agent"], "ms": e["duration_ms"], "tools": ", ".join(t["name"] for t in e["tool_calls"])}
                                   for e in report["agent_log"]]), hide_index=True)

    st.divider()
    if report["status"] == "reviewed":
        r = report["review"]
        st.success(f"Reviewed by {r['reviewer']}: {r['decision'].replace('_', ' ')}. Notes: {r['notes']}")
        return
    st.write("**Analyst decision** (required; nothing happens to the payment until a person decides)")
    with st.form(f"decision-{tid}"):
        label = st.selectbox("Decision", list(logic.DECISIONS))
        reviewer = st.text_input("Your name", value=os.getenv("DASHBOARD_REVIEWER", ""))
        notes = st.text_area("Justification (kept in the audit record)")
        confirmed = st.radio("Your fraud label (used as a future training label)", ["Not sure yet", "Yes, confirmed fraud", "No, legitimate"], horizontal=True)
        ok = st.checkbox("I reviewed the evidence and take responsibility for this decision")
        submit = st.form_submit_button("Record decision")
    if submit:
        if not ok:
            st.warning("Please tick the confirmation box.")
            return
        try:
            decision = logic.build_decision(label, reviewer, notes, confirmed)
        except ValueError as exc:
            st.warning(str(exc))
            return
        if guarded(be.decide, tid, decision):
            st.success("Decision recorded.")
            st.rerun()


def page_monitoring():
    st.header("Models and MLOps")
    cfg = load_config()
    tables = logic.report_tables(cfg["paths"]["reports_dir"], DATASET)
    if not tables:
        st.info("No result tables found yet. Run the earlier phases (train, build_engine) to produce them.")
    for title, df in tables.items():
        st.subheader(title)
        st.dataframe(df, use_container_width=True, hide_index=True)
    st.subheader("Model registry")
    registry = ModelRegistry(Path(cfg["mlops"]["registry_dir"]))
    versions, audit = logic.registry_overview(registry, f"{DATASET}_supervised")
    if versions.empty:
        st.info("Nothing registered yet. Run: python -m src.mlops.run_phase9")
    else:
        st.dataframe(versions, hide_index=True)
        st.caption("Audit trail")
        st.dataframe(audit, hide_index=True)
    report = Path(cfg["paths"]["reports_dir"]) / f"phase9_mlops_{DATASET}.md"
    if report.exists():
        with st.expander("Latest drift / retraining report (SIMULATED drift)"):
            st.markdown(report.read_text(encoding="utf-8"))


def page_about(be):
    st.header("About this console")
    st.write(f"**Data source:** {be.label}")
    st.markdown("""
- **Simulated data.** Transactions in demo mode are synthetic. Probabilities and explanations show the system works,
  not what real fraud looks like.
- **The ML model decides the score.** AI-written text explains it; it never changes it.
- **Humans decide.** The console cannot block a payment. Each decision records a name, justification and label.
- **Not production-ready.** Authentication, role-based access and rate limits for this UI belong to Phase 11.
""")


def main():
    be = get_backend()
    st.sidebar.title("🛡️ Fraud Risk Console")
    st.sidebar.warning("SIMULATED DATA" if "demo" in be.label.lower() or "SIMULATED" in be.label else "Connected to API")
    page = st.sidebar.radio("Page", ["Overview", "Alert queue", "Models & MLOps", "About"])
    if st.sidebar.button("Refresh"):
        st.rerun()
    {"Overview": lambda: page_overview(be), "Alert queue": lambda: page_queue(be),
     "Models & MLOps": page_monitoring, "About": lambda: page_about(be)}[page]()


if __name__ == "__main__":
    main()
