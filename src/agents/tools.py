"""The ONLY tools agents may call. All are read-only; no tool can block, reverse or change a payment.

Tool calling here is an allowlist: an agent asks the toolbox by name, the call is logged, and anything
not on the list is refused. This is the 'authorised data only' control from the project rules.
"""
from __future__ import annotations

from typing import Any

from src.common.exceptions import FraudPlatformError, NotFoundError
from src.agents.models import ToolCallLog, mask_id
from src.agents.policies import Passage, PolicyRetriever

ALLOWED_TOOLS = ("get_transaction", "get_recent_customer_activity", "get_customer_alert_history", "search_policies")


class UnauthorisedToolError(FraudPlatformError):
    """An agent asked for a tool that is not on the allowlist."""


class ToolBox:
    def __init__(self, repo, retriever: PolicyRetriever, recent_limit: int = 10) -> None:
        self.repo, self.retriever, self.recent_limit = repo, retriever, recent_limit

    def session(self) -> "ToolSession":
        return ToolSession(self)


def _loggable(args: dict) -> dict:
    """Execution logs must not hold raw identifiers: mask customer ids, stringify everything else."""
    return {k: (mask_id(v) if k == "customer_id" else (v if isinstance(v, (int, float, bool)) else str(v)))
            for k, v in args.items()}


class ToolSession:
    """One agent step's view of the tools; records every call for the execution log."""

    def __init__(self, box: ToolBox) -> None:
        self._box = box
        self.calls: list[ToolCallLog] = []

    def call(self, name: str, **args) -> Any:
        if name not in ALLOWED_TOOLS:
            self.calls.append(ToolCallLog(name=name, args=_loggable(args), ok=False, error="not on allowlist"))
            raise UnauthorisedToolError(f"Tool '{name}' is not allowed")
        try:
            result = getattr(self, f"_{name}")(**args)
        except Exception as exc:
            self.calls.append(ToolCallLog(name=name, args=_loggable(args), ok=False, error=type(exc).__name__))
            raise
        self.calls.append(ToolCallLog(name=name, args=_loggable(args), ok=True))
        return result

    def _get_transaction(self, transaction_id: str) -> dict:
        record = self._box.repo.get(transaction_id)
        if record is None:
            raise NotFoundError(f"Transaction {transaction_id} not found")
        return record

    def _get_recent_customer_activity(self, customer_id: str, before, limit: int | None = None) -> list[dict]:
        return self._box.repo.recent_for_customer(customer_id, before, limit or self._box.recent_limit)

    def _get_customer_alert_history(self, customer_id: str, exclude_transaction_id: str) -> list[dict]:
        return self._box.repo.customer_alerts(customer_id, exclude_transaction_id)

    def _search_policies(self, query: str, k: int = 3) -> list[Passage]:
        return self._box.retriever.search(query, k)
