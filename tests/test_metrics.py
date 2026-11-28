import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memrank.metrics import all_evidence_recall_at_k, mrr, ndcg_at_k, recall_at_k, token_f1  # noqa: E402
from memrank.retrievers import BM25, rrf, tokenize  # noqa: E402
from memrank.data import _clean_evidence  # noqa: E402


def test_ranking_metrics():
    ranked = ["a", "b", "c", "d"]
    rel = {"b", "d"}
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert mrr(ranked, rel) == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3)
    assert abs(ndcg_at_k(ranked, rel, 10) - dcg / idcg) < 1e-9


def test_bm25_prefers_matching_doc():
    docs = ["Melanie painted a sunrise last year", "Caroline went to a support group", "they talked"]
    s = BM25(docs).scores("When did Melanie paint a sunrise?")
    assert int(np.argmax(s)) == 0


def test_rrf_and_tokenize():
    out = rrf([np.array([3.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0])])
    assert abs(out[0] - out[2]) < 1e-12
    assert tokenize("Painting the paintings") == ["paint", "paint"]


def test_evidence_cleaning():
    assert _clean_evidence(["D8:6; D9:17", "D:11:26", "D"]) == ["D8:6", "D9:17", "D11:26"]


def test_token_f1():
    assert token_f1("7 May 2023", "7 May 2023") == 1.0
    assert token_f1("the beach", "beach") == 1.0
    assert token_f1("mountains", "beach") == 0.0


def test_all_evidence_recall():
    ranked = ["a", "b", "c", "d"]
    assert all_evidence_recall_at_k(ranked, {"a", "c"}, 2) == 0.0   # recall@2 would be 0.5
    assert all_evidence_recall_at_k(ranked, {"a", "c"}, 3) == 1.0
    assert all_evidence_recall_at_k(ranked, {"b"}, 2) == recall_at_k(ranked, {"b"}, 2)
    assert all_evidence_recall_at_k(ranked, set(), 4) == 0.0
