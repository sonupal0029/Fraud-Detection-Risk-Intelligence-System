"""RAG over the fraud investigation policy.

Retrieval-Augmented Generation = look up relevant passages first, then base the answer on them.
Here the 'index' is TF-IDF over policy sections (no embeddings, no network, fully deterministic).
Swapping in an embedding model + vector store later only changes this class.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.common.config import PROJECT_ROOT
from src.common.exceptions import FraudPlatformError

DEFAULT_POLICY_DIR = PROJECT_ROOT / "docs" / "policies"
_HEADER = re.compile(r"^###\s+(POL-[\d.]+)\s+(.*)$", re.MULTILINE)


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str
    steps: tuple
    score: float = 0.0


def load_passages(policy_dir: Path = DEFAULT_POLICY_DIR) -> list[Passage]:
    passages: list[Passage] = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        matches = list(_HEADER.finditer(text))
        for i, m in enumerate(matches):
            body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip()
            steps = tuple(line[len("- Step:"):].strip() for line in body.splitlines() if line.startswith("- Step:"))
            passages.append(Passage(m.group(1), m.group(2).strip(), body, steps))
    if not passages:
        raise FraudPlatformError(f"No policy passages found in {policy_dir}")
    return passages


class PolicyRetriever:
    def __init__(self, passages: list[Passage] | None = None, min_score: float = 0.05) -> None:
        self.passages = passages or load_passages()
        self.min_score = min_score
        self._vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._matrix = self._vec.fit_transform([f"{p.title}. {p.text}" for p in self.passages])

    def search(self, query: str, k: int = 3) -> list[Passage]:
        scores = cosine_similarity(self._vec.transform([query]), self._matrix)[0]
        order = scores.argsort()[::-1][:k]
        return [Passage(self.passages[i].id, self.passages[i].title, self.passages[i].text,
                        self.passages[i].steps, float(scores[i])) for i in order if scores[i] >= self.min_score]
