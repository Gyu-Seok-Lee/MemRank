"""Tests for the rankers beyond BM25, fusion, the significance test and the search API, on tiny
synthetic data, so they run without any download."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memrank.corpora import PersonalCorpus  # noqa: E402
from memrank.data import Conversation  # noqa: E402
from memrank.memory import MemoryUnit, PersonalMemory  # noqa: E402
from memrank.metrics import paired_permutation_test  # noqa: E402
from memrank.retrievers import (BM25RM3, QLDirichlet, TfidfSpace, VectorSpace, linear_fusion,  # noqa: E402
                                minmax)
from memrank.search import GRANULARITIES_BY_DATASET, MemorySearcher  # noqa: E402

DOCS = ["Maria volunteers at the homeless shelter every week",
        "John adopted a puppy named Max last spring",
        "John and Maria talked about painting and the beach",
        "The shelter needs more volunteers for the winter"]


def test_linear_fusion_normalizes_both_rankers():
    sparse, dense = np.array([10.0, 0.0, 5.0]), np.array([0.2, 0.4, 0.3])
    assert np.allclose(minmax(sparse), [1.0, 0.0, 0.5])
    assert np.allclose(linear_fusion(sparse, dense, 0.5), [0.5, 0.5, 0.5])
    assert np.allclose(linear_fusion(sparse, dense, 0.0), minmax(sparse))   # alpha 0 = sparse only
    assert np.allclose(linear_fusion(sparse, dense, 1.0), minmax(dense))    # alpha 1 = dense only
    assert np.allclose(minmax(np.array([3.0, 3.0])), [0.0, 0.0])


def test_ql_and_rm3_rank_matching_doc_first():
    q = "Where does Maria volunteer?"
    assert int(np.argmax(QLDirichlet(DOCS).scores(q))) == 0
    rm3 = BM25RM3(DOCS, fb_docs=1, n_terms=5, orig_weight=0.5)
    s = rm3.scores(q)
    assert int(np.argmax(s)) == 0
    # feedback from the shelter document pulls in the other shelter document, which shares no query word
    # except "volunteer"; a puppy document gets nothing
    assert s[3] > s[1]


def test_tfidf_and_lsa_spaces():
    space = TfidfSpace(DOCS * 2, min_df=1)
    vs = VectorSpace(DOCS, space, "TF-IDF")
    assert int(np.argmax(vs.scores("puppy named Max"))) == 1
    lsa = TfidfSpace(DOCS * 2, lsa_dim=2, min_df=1)
    E = lsa.embed(DOCS)
    assert E.shape == (4, 2)
    assert np.allclose(np.linalg.norm(E, axis=1), 1.0)


def test_paired_permutation_test():
    rng = np.random.default_rng(1)
    a = rng.random(200)
    assert paired_permutation_test(a, a + 0.1, n=2000) < 0.001         # a constant shift is significant
    assert paired_permutation_test(a, a, n=2000) == 1.0                 # identical systems
    p = paired_permutation_test(a, rng.permutation(a), n=2000)
    assert 0.0 < p <= 1.0
    assert paired_permutation_test(a, a + 0.1, n=500, seed=3) == paired_permutation_test(a, a + 0.1, n=500, seed=3)


def _locomo_memory():
    u = [MemoryUnit("D1:1", "turn", 1, "1 May 2023", "Maria", "Maria: I volunteer at the homeless shelter.",
                    frozenset(["D1:1"])),
         MemoryUnit("D2:1", "turn", 2, "9 June 2023", "John", "John: We adopted a puppy named Max.",
                    frozenset(["D2:1"])),
         MemoryUnit("F2:1", "fact", 2, "9 June 2023", "John", "John has a puppy named Max.",
                    frozenset(["D2:1"])),
         MemoryUnit("S2", "summary", 2, "9 June 2023", "both", "John told Maria about the new puppy.",
                    frozenset(["D2:1"]))]
    return PersonalMemory(Conversation("conv-x", [], []), ("Maria", "John"), u, 2)


def test_searcher_granularity_and_methods():
    s = MemorySearcher(_locomo_memory())
    hits = s.search("What is the name of John's puppy?", "fact", "bm25", k=5)
    assert [h.unit.uid for h in hits] == ["F2:1"]                  # only facts are searched
    hits = s.search("What is the name of John's puppy?", "mixed", "bm25", k=2)
    assert len(hits) == 2 and hits[0].rank == 1 and hits[0].score >= hits[1].score
    assert hits[0].unit.uid in {"D2:1", "F2:1"}
    # with a dense model that does not exist, the hybrid falls back to BM25 alone
    fb = MemorySearcher(_locomo_memory(), dense_model="no-such-model")
    top = fb.search("Where does Maria volunteer?", "turn", "hybrid", k=1)[0]
    assert top.unit.uid == "D1:1"
    with pytest.raises(ValueError):
        s.search("x", "paragraph", "bm25")
    with pytest.raises(ValueError):
        s.search("x", "turn", "tfidf")


def test_searcher_signals():
    s = MemorySearcher(_locomo_memory())
    q = "What did they talk about?"   # no query word matches: the signals decide
    assert s.search(q, "turn", "bm25", k=1, recency=1.0)[0].unit.session == 2
    assert s.search("What does Maria like?", "turn", "bm25", k=1, profile=1.0)[0].unit.owner == "Maria"


def test_searcher_on_other_datasets():
    units = [MemoryUnit("r1", "relationship", 0, "", "Zhang Lin",
                        "Zhang Lin (classmate of Liang Xin): likes music and photography", frozenset(["r1"])),
             MemoryUnit("e1", "event", 0, "2010", "Liang Xin", "Liang Xin started a business in 2010",
                        frozenset(["e1"]))]
    mem = PersonalCorpus("Liang Xin", units, [], 1, ("Liang Xin", "Zhang Lin"))
    s = MemorySearcher(mem, granularities=GRANULARITIES_BY_DATASET["perltqa"])
    assert s.search("Does Zhang Lin like photography?", "item", "bm25", k=1)[0].unit.uid == "r1"
    assert [h.unit.uid for h in s.search("business", "event", "bm25", k=5)] == ["e1"]
    # the person signal: memories about the named person go first when the words do not decide
    assert s.search("Tell me about Liang Xin", "item", "bm25", k=1, profile=1.0)[0].unit.owner == "Liang Xin"
