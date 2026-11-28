"""Guardrails: automatic checks that any explanation is grounded in evidence.

A language model can write fluent text that is wrong. Before an LLM explanation is accepted we check:
  1. it cites evidence ids, and every cited id exists;
  2. every number it states appears in the evidence (within rounding);
  3. it makes no definitive claim of guilt and does not talk about blocking;
  4. it stays within a length limit.
If any check fails the system falls back to the deterministic template and records why.
These checks reduce risk; they cannot prove an explanation is complete or correct, so a human still reviews it.
"""
from __future__ import annotations

import re

from src.agents.models import Evidence

_CITE = re.compile(r"\[(E\d+)\]")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_FORBIDDEN = [
    (re.compile(r"\b(is|was|are)\s+(definitely|certainly|clearly|undoubtedly)\b", re.I), "definitive wording"),
    (re.compile(r"\b(this|the)\s+(transaction|payment)\s+(is|was)\s+(a\s+)?(fraud|fraudulent|a scam|scam)\b", re.I),
     "asserts the transaction is fraud"),
    (re.compile(r"\bconfirmed fraud\b", re.I), "claims confirmed fraud"),
    (re.compile(r"\b(fraudster|criminal)\b", re.I), "accuses the customer"),
    (re.compile(r"\bblock(ed|ing|s)?\b", re.I), "talks about blocking (automated systems never block)"),
]
_SAFE_CONSTANTS = {0.0, 1.0, 24.0, 100.0}        # "last 24 hours", "out of 100", "1 hour"
MAX_WORDS = 220


def _num(token: str) -> tuple[float, int]:
    clean = token.replace(",", "")
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    return float(clean), decimals


def allowed_numbers(evidence: list[Evidence]) -> list[float]:
    nums: set[float] = set(_SAFE_CONSTANTS)
    for e in evidence:
        nums.update(_num(t)[0] for t in _NUMBER.findall(e.statement))
        for v in e.values.values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                nums.update({float(v), float(v) * 100})
    return sorted(nums)


def check_explanation(text: str, evidence: list[Evidence]) -> list[str]:
    """Return a list of violations (empty list = passed)."""
    problems: list[str] = []
    ids = {e.id for e in evidence}
    cited = set(_CITE.findall(text))
    if not cited:
        problems.append("no evidence citations")
    for missing in sorted(cited - ids):
        problems.append(f"cites unknown evidence id {missing}")
    if len(text.split()) > MAX_WORDS:
        problems.append(f"longer than {MAX_WORDS} words")
    for pattern, label in _FORBIDDEN:
        if pattern.search(text):
            problems.append(f"forbidden content: {label}")

    allowed = allowed_numbers(evidence)
    body = _CITE.sub("", text)                    # citation ids like E3 are not claims
    for token in _NUMBER.findall(body):
        value, decimals = _num(token)
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        if not any(abs(value - a) <= tolerance for a in allowed):
            problems.append(f"number {token} not found in the evidence")
    return problems
