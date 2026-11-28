"""The five specialist agents and the runner that connects them.

Each agent is a node: it reads the shared state and returns a partial update. The SAME node functions run in
the plain-Python runner below and inside LangGraph (src/agents/graph.py), so there is one implementation.

  1 Transaction Investigation  gathers facts with read-only tools           -> evidence
  2 Risk Analysis               examines model outputs and signal agreement   -> RiskAnalysis
  3 Explanation                 writes the explanation (template or LLM) and checks it against the evidence
  4 Recommendation              retrieves policy passages (RAG), lists next steps
  5 Investigation Report        assembles the structured report; status = pending human review

Hard rules enforced in code: the ML model's numbers are copied, never recomputed; the recommended action is
the engine's action; nothing is blocked; a human must record the final decision.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

from src.agents.models import (AgentLogEntry, Evidence, InvestigationReport, PolicyReference, Recommendation,
                               ReviewDecision, ReviewRecord, RiskAnalysis, mask_id, sanitize_text)
from src.agents.narrator import TemplateNarrator
from src.agents.policies import PolicyRetriever
from src.agents.tools import ToolBox
from src.common.exceptions import FraudPlatformError
from src.common.logger import get_logger
from src.serving.online_features import IST_OFFSET, UNKNOWN

logger = get_logger(__name__)
CATEGORY_ORDER = ["Low", "Medium", "High", "Critical"]
ALERT_STATUS_FOR = {"approve_recommendation": "actioned", "reject_recommendation": "dismissed",
                    "escalate": "escalated", "mark_false_positive": "dismissed"}


class InvestigationError(FraudPlatformError):
    """The investigation cannot be run or updated."""


class ConflictError(InvestigationError):
    """The case was already reviewed."""


def _now() -> datetime:
    return (datetime.now(timezone.utc) + IST_OFFSET).replace(tzinfo=None)


def build_evidence(record: dict, recent: list[dict], prior_alerts: list[dict]):
    """Turn stored facts into numbered, citable evidence. Returns (evidence, concern_ids, counter_ids)."""
    ev: list[Evidence] = []
    concern: list[str] = []
    counter: list[str] = []

    def add(kind, statement, source, values=None, bucket=None):
        e = Evidence(id=f"E{len(ev) + 1}", kind=kind, statement=statement, source=source, values=values or {})
        ev.append(e)
        if bucket == "concern":
            concern.append(e.id)
        elif bucket == "counter":
            counter.append(e.id)

    f = record["features"]
    p, score, pct = record["fraud_probability"], record["risk_score"], record["anomaly_percentile"]
    add("model", f"The fraud model estimated a {p * 100:.1f}% probability of fraud for this transaction "
                 f"(risk score {score:.1f} out of 100, category {record['risk_category']}, "
                 f"confidence {record['confidence']}).", "stored_model_output",
        {"fraud_probability": p, "risk_score": score})
    add("model", f"The anomaly detector finds this transaction more unusual than {pct * 100:.1f}% of normal transactions.",
        "stored_model_output", {"anomaly_percentile": pct})

    device = "an unknown device" if record["device_id"] == UNKNOWN else f"device {mask_id(record['device_id'])}"
    add("transaction", f"Amount INR {record['amount_inr']:,.2f} sent as {record['txn_type']} on "
                       f"{record['txn_timestamp']:%Y-%m-%d at %H:%M} to payee {mask_id(record['payee_id'])} "
                       f"using {device} in {sanitize_text(record['city'])}.", "get_transaction",
        {"amount_inr": record["amount_inr"]})

    n_prior = int(f["cust_txn_count_prior"])
    if f["is_cold_start"]:
        add("behaviour", f"The customer has only {n_prior} earlier transactions, so their spending baseline is weak.",
            "model_features", {"prior_transactions": n_prior})
    else:
        ratio, avg = f["amount_to_avg_ratio"], f["cust_avg_amount_prior"]
        if ratio >= 3:
            add("behaviour", f"The amount is {ratio:.1f} times the customer's average of INR {avg:,.2f} across "
                             f"{n_prior} earlier transactions.", "model_features", {"ratio": ratio}, "concern")
        elif ratio <= 1.5:
            add("counter", f"The amount is in line with the customer's usual spending (average INR {avg:,.2f} "
                           f"across {n_prior} earlier transactions).", "model_features", {"ratio": ratio}, "counter")
    if n_prior > 0:
        for flag, new_text, old_text in (
            ("is_new_device", "This device had not been used by the customer before.",
             "The device matches one the customer has used before."),
            ("is_new_payee", "The customer had not paid this payee before.", "The customer has paid this payee before."),
            ("is_new_city", "The payment came from a city not seen before for this customer.",
             "The city matches the customer's earlier activity."),
        ):
            if f[flag]:
                add("behaviour", new_text, "model_features", {flag: True}, "concern")
            else:
                add("counter", old_text, "model_features", {flag: False}, "counter")
    n1, n24, s24 = int(f["txn_count_last_1h"]), int(f["txn_count_last_24h"]), f["amount_sum_last_24h"]
    if n1 >= 2 or n24 >= 5:
        add("behaviour", f"The customer made {n1} other transactions in the last hour and {n24} in the last 24 hours "
                         f"(INR {s24:,.2f} in total).", "model_features", {"last_1h": n1, "last_24h": n24}, "concern")
    if n_prior > 0 and f["time_since_last_txn_sec"] < 120:
        add("behaviour", f"Only {f['time_since_last_txn_sec']:.0f} seconds passed since the customer's previous "
                         "transaction.", "model_features", {"gap_seconds": f["time_since_last_txn_sec"]}, "concern")
    if f["is_night"]:
        add("behaviour", "The transaction was made at night (between 00:00 and 05:59).", "model_features",
            {"is_night": True}, "concern")

    if recent:
        top = max((r["risk_category"] for r in recent), key=CATEGORY_ORDER.index)
        add("history", f"The system holds {len(recent)} recent earlier transactions for this customer; the highest "
                       f"risk category among them is {top}.", "get_recent_customer_activity", {"count": len(recent)},
            "counter" if top == "Low" else None)
    if prior_alerts:
        add("history", f"The customer has {len(prior_alerts)} earlier alert(s) in this system.",
            "get_customer_alert_history", {"alerts": len(prior_alerts)}, "concern")
    if record.get("top_signals"):
        add("model", "The risk engine found these features unusual compared with normal traffic: "
                     + "; ".join(sanitize_text_signal(s) for s in record["top_signals"]) + ".", "risk_engine.top_signals")
    return ev, concern, counter


def sanitize_text_signal(text: str) -> str:
    """Engine signals are generated by our own code, but we still strip odd characters before they reach any prompt."""
    return "".join(c for c in str(text) if c.isalnum() or c in " .,%()-<>/_[]'")[:200]


class InvestigationPipeline:
    def __init__(self, repo, retriever: PolicyRetriever | None = None, narrator=None, recent_limit: int = 10) -> None:
        self.repo = repo
        self.retriever = retriever or PolicyRetriever()
        self.narrator = narrator or TemplateNarrator()
        self.tools = ToolBox(repo, self.retriever, recent_limit)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _entry(agent, t0, started, summary, session=None, warnings=None) -> AgentLogEntry:
        return AgentLogEntry(agent=agent, started_at=started, duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                             tool_calls=session.calls if session else [], summary=summary, warnings=warnings or [])

    # ------------------------------------------------------------------ agent 1
    def investigate(self, state: dict) -> dict:
        t0, started, tools = time.perf_counter(), _now(), self.tools.session()
        record = tools.call("get_transaction", transaction_id=state["transaction_id"])
        if record["risk_category"] == "Low" and not state.get("force"):
            raise InvestigationError("Low-risk transactions are not investigated (use force=True to override)")
        recent = tools.call("get_recent_customer_activity", customer_id=record["customer_id"],
                            before=record["txn_timestamp"])
        alerts = tools.call("get_customer_alert_history", customer_id=record["customer_id"],
                            exclude_transaction_id=record["transaction_id"])
        evidence, concern, counter = build_evidence(record, recent, alerts)
        return {"record": record, "evidence": evidence, "concern_ids": concern, "counter_ids": counter,
                "log": [self._entry("transaction_investigation", t0, started,
                                    f"collected {len(evidence)} evidence items", tools)]}

    # ------------------------------------------------------------------ agent 2
    def analyse_risk(self, state: dict) -> dict:
        t0, started = time.perf_counter(), _now()
        rec = state["record"]
        high, pct = rec["risk_category"] in ("High", "Critical"), rec["anomaly_percentile"]
        if high and pct >= 0.99:
            agreement = "Both the supervised model and the anomaly detector flag this transaction."
        elif high:
            agreement = ("The supervised model flags this transaction, but the anomaly detector does not find it "
                         "unusual, which suggests it resembles known fraud patterns rather than a novel anomaly.")
        elif pct >= 0.99:
            agreement = "The anomaly detector finds this transaction unusual, but the supervised model does not rate it as high risk."
        else:
            agreement = "Neither the supervised model nor the anomaly detector rates this transaction as high risk."
        flags = []
        if rec["features"]["is_cold_start"]:
            flags.append("limited customer history")
        if rec["device_id"] == UNKNOWN:
            flags.append("device identifier missing")
        if rec["city"] == UNKNOWN:
            flags.append("city missing")
        analysis = RiskAnalysis(
            model_probability=rec["fraud_probability"], anomaly_percentile=pct, risk_score=rec["risk_score"],
            risk_category=rec["risk_category"], confidence=rec["confidence"], signal_agreement=agreement,
            concern_evidence_ids=state["concern_ids"], counter_evidence_ids=state["counter_ids"], data_quality_flags=flags)
        return {"analysis": analysis, "log": [self._entry("risk_analysis", t0, started, agreement, warnings=flags)]}

    # ------------------------------------------------------------------ agent 3
    def explain(self, state: dict) -> dict:
        t0, started = time.perf_counter(), _now()
        text, source, notes = self.narrator.explain(state["evidence"], state["analysis"])
        warnings = [n for n in notes if "rejected" in n or "unavailable" in n]
        return {"explanation": text, "explanation_source": source, "guardrail_notes": notes,
                "log": [self._entry("explanation", t0, started, f"explanation written by {source}", warnings=warnings)]}

    # ------------------------------------------------------------------ agent 4
    def recommend(self, state: dict) -> dict:
        t0, started, tools = time.perf_counter(), _now(), self.tools.session()
        rec, f = state["record"], state["record"]["features"]
        terms = [f"{rec['risk_category']} risk category handling"]
        if f["is_new_device"] and f["amount_to_avg_ratio"] >= 3:
            terms.append("new device unusually large amount verification")
        if f["is_new_payee"]:
            terms.append("new payee large transfer scam")
        if f["txn_count_last_1h"] >= 2 or f["time_since_last_txn_sec"] < 120:
            terms.append("burst of rapid transactions")
        if f["is_new_city"]:
            terms.append("payment from a new city")
        if f["is_night"]:
            terms.append("night-time activity")
        if f["is_cold_start"]:
            terms.append("customers with little history")
        passages = tools.call("search_policies", query=" ".join(terms), k=4)
        steps: list[str] = []
        for passage in passages:
            for step in passage.steps:
                if step not in steps:
                    steps.append(step)
        recommendation = Recommendation(
            engine_action=rec["recommended_action"], recommended_action=rec["recommended_action"],   # never weaker, never overridden
            next_steps=steps[:6], policy_references=[PolicyReference(id=p.id, title=p.title, score=round(p.score, 3)) for p in passages])
        return {"recommendation": recommendation,
                "log": [self._entry("recommendation", t0, started,
                                    f"retrieved {len(passages)} policy passages: {[p.id for p in passages]}", tools)]}

    # ------------------------------------------------------------------ agent 5
    def write_report(self, state: dict) -> dict:
        t0, started = time.perf_counter(), _now()
        rec, analysis = state["record"], state["analysis"]
        limitations = [
            "The model output is a probabilistic estimate and can be wrong (false positives and false negatives).",
            "Listed reasons show unusual features and are not proven causes of fraud.",
            "Customer history held by this system may be incomplete.",
            "This project runs on simulated data and has not been validated on real transactions.",
        ] + [f"Data quality: {flag}." for flag in analysis.data_quality_flags]
        entry = self._entry("investigation_report", t0, started, "assembled structured report")
        report = InvestigationReport(
            investigation_id=f"INV-{rec['transaction_id']}", transaction_id=rec["transaction_id"], created_at=_now(),
            summary=(f"{rec['risk_category']} risk ({rec['risk_score']:.1f}/100): the model estimates a "
                     f"{rec['fraud_probability'] * 100:.1f}% fraud probability. Recommended: "
                     f"{state['recommendation'].recommended_action} A human decision is required."),
            model_assessment={"fraud_probability": rec["fraud_probability"], "anomaly_percentile": rec["anomaly_percentile"],
                              "risk_score": rec["risk_score"], "risk_category": rec["risk_category"],
                              "confidence": rec["confidence"], "expected_loss": rec["expected_loss"],
                              "model_version": rec["model_version"], "scored_at": rec["scored_at"].isoformat()},
            evidence=state["evidence"], explanation=state["explanation"], explanation_source=state["explanation_source"],
            guardrail_notes=state["guardrail_notes"], analysis=analysis, recommendation=state["recommendation"],
            limitations=limitations, agent_log=state["log"] + [entry], generated_by=self.narrator.name)
        return {"report": report, "log": [entry]}

    # ------------------------------------------------------------------ runner
    NODES = ("investigate", "analyse_risk", "explain", "recommend", "write_report")

    def run(self, transaction_id: str, force: bool = False) -> InvestigationReport:
        """Run all five agents in order, store the report, and return it (status: pending human review)."""
        existing = self.repo.get_investigation(f"INV-{transaction_id}")
        if existing is not None and not force:
            return InvestigationReport.model_validate(existing)
        state: dict = {"transaction_id": transaction_id, "force": force, "log": []}
        for name in self.NODES:
            update = getattr(self, name)(state)
            state["log"] = state["log"] + update.pop("log", [])
            state.update(update)
        report: InvestigationReport = state["report"]
        self.repo.save_investigation(report.model_dump(mode="json"))
        logger.info("Investigation %s created (%s risk, explanation by %s)", report.investigation_id,
                    report.analysis.risk_category, report.explanation_source)
        return report

    # ------------------------------------------------------------------ human in the loop
    def apply_decision(self, transaction_id: str, decision: ReviewDecision) -> InvestigationReport:
        """Record the analyst's decision. Only a human calls this; agents never do."""
        raw = self.repo.get_investigation(f"INV-{transaction_id}")
        if raw is None:
            raise InvestigationError(f"No investigation exists for {transaction_id}")
        report = InvestigationReport.model_validate(raw)
        if report.status == "reviewed":
            raise ConflictError("This case has already been reviewed")
        report.review = ReviewRecord(**decision.model_dump(), reviewed_at=_now())
        report.status = "reviewed"
        self.repo.save_investigation(report.model_dump(mode="json"))
        self.repo.update_alert_status(transaction_id, ALERT_STATUS_FOR[decision.decision], decision.reviewer)
        logger.info("Case %s reviewed by %s: %s", report.investigation_id, decision.reviewer, decision.decision)
        return report
