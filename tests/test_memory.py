import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memrank.memory import MemoryUnit, _ids, pack, profile_signal, recency_signal, relevant, rescore  # noqa: E402

U = [
    MemoryUnit("D1:3", "turn", 1, "8 May 2023", "Caroline", "Caroline: I went to a support group", frozenset({"D1:3"})),
    MemoryUnit("F1:1", "fact", 1, "8 May 2023", "Caroline", "Caroline attended a support group", frozenset({"D1:3"})),
    MemoryUnit("F2:1", "fact", 2, "9 May 2023", "Melanie", "Melanie paints sunrises", frozenset({"D2:4"})),
    MemoryUnit("S2", "summary", 2, "9 May 2023", "both", "They talked about painting " * 10,
               frozenset({"D2:1", "D2:4"})),
]


def test_relevance_follows_evidence_turns():
    assert relevant(U, ["D1:3"]) == {"D1:3", "F1:1"}
    assert relevant(U, ["D2:1"]) == {"S2"}
    assert relevant(U, ["D9:9"]) == set()


def test_source_id_parsing():
    assert _ids("D26:14, D26:34") == ["D26:14", "D26:34"]
    assert _ids(["D3:9", "D:3:11"]) == ["D3:9", "D3:11"]


def test_signals():
    assert np.allclose(recency_signal(U, 2), [0.5, 0.5, 1.0, 1.0])
    assert profile_signal(U, "What did Melanie paint?", ("Caroline", "Melanie")).tolist() == [0, 0, 1, 1]
    assert profile_signal(U, "What did they do?", ("Caroline", "Melanie")).sum() == 0
    s = rescore(np.array([2.0, 1.0, 0.0, 0.0]), recency_signal(U, 2), None, lam=0.5)
    assert np.allclose(s, [1.25, 0.75, 0.5, 0.5])


def test_pack_respects_word_budget():
    out = pack(U, 15)
    assert sum(len(u.text.split()) for u in out) <= 15 + 1  # +1 for the "..." marker
    assert [u.uid for u in out][:2] == ["D1:3", "F1:1"]
    assert pack(U, 0) == []
