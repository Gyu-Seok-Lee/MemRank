"""Search one user's personal memory: the engine behind scripts/demo.py.

Works on a LoCoMo PersonalMemory (memory.py) and on a LongMemEval or PerLTQA PersonalCorpus
(corpora.py); each dataset has its own memory granularities (GRANULARITIES_BY_DATASET)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .corpora import person_signal
from .memory import KINDS, MemoryUnit, PersonalMemory, profile_signal, recency_signal, rescore
from .retrievers import BM25, Dense, dense_available, linear_fusion

GRANULARITIES = {"turn": ("turn",), "fact": ("fact",), "summary": ("summary",), "mixed": KINDS}
GRANULARITIES_BY_DATASET = {
    "locomo": GRANULARITIES,
    "longmemeval": {"turn": ("turn",), "session": ("session",)},
    "perltqa": {"item": ("profile", "relationship", "event", "dialogue"), "profile": ("profile",),
                "relationship": ("relationship",), "event": ("event",), "dialogue": ("dialogue",)},
}
METHODS = ("bm25", "dense", "hybrid")


@dataclass
class Hit:
    """One search result: rank (from 1), final score and the memory unit."""
    rank: int
    score: float
    unit: MemoryUnit


class MemorySearcher:
    """Indexes one user's memory once per granularity and answers queries against it.

    The indexed text is the one the experiments use: for LoCoMo `MemoryUnit.render()` (session date,
    unit type and text; experiments 1 to 4), for LongMemEval and PerLTQA the unit text alone
    (experiment 5). So a benchmark question in the demo gets the same ranking as in results/.
    The BM25 index is built on first use; the dense index only when a dense or hybrid search needs it.
    """

    def __init__(self, memory: PersonalMemory, dense_model: str = "minilm",
                 granularities: dict[str, tuple[str, ...]] = GRANULARITIES):
        self.memory, self.granularities = memory, granularities
        self.dense_model = dense_model if dense_available(dense_model) else None
        self._locomo = hasattr(memory, "speakers")
        self._index: dict[str, tuple[list[MemoryUnit], list[str], BM25]] = {}
        self._dense: dict[str, Dense] = {}

    def _get(self, granularity: str):
        if granularity not in self._index:
            if granularity not in self.granularities:
                raise ValueError(f"unknown granularity {granularity!r}; choose from {sorted(self.granularities)}")
            kinds = self.granularities[granularity]
            units = [u for u in self.memory.units if u.kind in kinds and u.text]
            docs = [u.render() if self._locomo else u.text for u in units]
            self._index[granularity] = (units, docs, BM25(docs))
        return self._index[granularity]

    def _dense_index(self, granularity: str, docs: list[str]) -> Dense | None:
        if self.dense_model is None:
            return None
        if granularity not in self._dense:
            self._dense[granularity] = Dense(docs, self.dense_model)
        return self._dense[granularity]

    def search(self, question: str, granularity: str = "mixed", method: str = "hybrid",
               k: int = 5, recency: float = 0.0, profile: float = 0.0, *,
               speaker: float | None = None) -> list[Hit]:
        """Return the top `k` units of one granularity for `question`.

        method: "bm25", "dense" (MiniLM) or "hybrid" (min-max normalized average of the two, alpha 0.5;
        falls back to BM25 when the dense model is not downloaded). recency and speaker are the signal
        weights of `memory.rescore` (0 turns a signal off); `profile` is the old name of `speaker` and is
        used when `speaker` is not given. LongMemEval has no person signal and PerLTQA units have no session
        order, so the speaker signal does nothing on LongMemEval and `recency` nothing on PerLTQA.
        """
        if speaker is not None:
            profile = speaker
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        units, docs, bm25 = self._get(granularity)
        dense = self._dense_index(granularity, docs) if method != "bm25" else None
        if method == "dense" and dense is None:
            raise RuntimeError("dense model not downloaded: run `bash scripts/download_models.sh` "
                               "or use --method bm25")
        sp = bm25.scores(question)
        dn = (dense.encode_queries([question]) @ dense.D.T)[0] if dense is not None else None
        if method == "bm25":
            base = sp
        elif method == "dense":
            base = dn
        else:
            base = linear_fusion(sp, dn, 0.5) if dn is not None else sp
        prof = (profile_signal(units, question, self.memory.speakers) if hasattr(self.memory, "speakers")
                else person_signal(units, question, getattr(self.memory, "people", ())))
        s = rescore(base, recency_signal(units, self.memory.n_sessions), prof, recency, profile)
        top = np.argsort(-s, kind="stable")[:k]
        return [Hit(r + 1, float(s[i]), units[i]) for r, i in enumerate(top)]
