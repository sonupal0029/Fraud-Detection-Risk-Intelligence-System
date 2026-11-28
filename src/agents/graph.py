"""LangGraph wiring: the same five agent nodes, expressed as a state graph.

    START -> investigate -> analyse_risk -> explain -> recommend -> write_report -> END

Requires:  pip install langgraph
The nodes are exactly the methods of InvestigationPipeline, so behaviour matches the plain runner. The graph
ends in "pending human review"; the human decision is applied afterwards through
InvestigationPipeline.apply_decision (or the API). LangGraph also offers interrupt()/checkpointing for pausing
inside a graph; we keep the approval step outside so it is explicit, auditable and independent of the framework.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from src.agents.pipeline import InvestigationPipeline


class InvestigationState(TypedDict, total=False):
    transaction_id: str
    force: bool
    record: dict
    evidence: list
    concern_ids: list
    counter_ids: list
    analysis: Any
    explanation: str
    explanation_source: str
    guardrail_notes: list
    recommendation: Any
    report: Any
    log: Annotated[list, operator.add]          # each node APPENDS its log entry


def build_graph(pipeline: InvestigationPipeline):
    from langgraph.graph import END, StateGraph

    graph = StateGraph(InvestigationState)
    for name in InvestigationPipeline.NODES:
        graph.add_node(name, getattr(pipeline, name))
    graph.set_entry_point(InvestigationPipeline.NODES[0])
    for a, b in zip(InvestigationPipeline.NODES, InvestigationPipeline.NODES[1:]):
        graph.add_edge(a, b)
    graph.add_edge(InvestigationPipeline.NODES[-1], END)
    return graph.compile()


def run_with_langgraph(pipeline: InvestigationPipeline, transaction_id: str, force: bool = False):
    """Run the graph, store the report like the plain runner does, and return it."""
    final = build_graph(pipeline).invoke({"transaction_id": transaction_id, "force": force, "log": []})
    report = final["report"]
    pipeline.repo.save_investigation(report.model_dump(mode="json"))
    return report
