"""Ranking metrics with binary relevance, and QA answer metrics."""
from __future__ import annotations

import math
import re
import string
from collections import Counter

import numpy as np


def ranking(scores: np.ndarray, uids: list[str]) -> list[str]:
    """Unit ids sorted by descending score (stable, so ties keep corpus order)."""
    order = np.argsort(-scores, kind="stable")
    return [uids[i] for i in order]


def recall_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    """Fraction of the relevant units in the top k."""
    return len(set(ranked[:k]) & rel) / len(rel) if rel else 0.0


def all_evidence_recall_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    """1 if every relevant unit is in the top k, else 0 ("complete recall").
    Equals recall@k for single-evidence queries; stricter for multi-evidence ones,
    where a reader needs all pieces to answer."""
    return float(bool(rel) and rel <= set(ranked[:k]))


def mrr(ranked: list[str], rel: set[str]) -> float:
    """Reciprocal rank of the first relevant unit (0 if none is ranked)."""
    for i, r in enumerate(ranked, 1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    """NDCG@k with binary relevance."""
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], 1) if r in rel)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / idcg if idcg else 0.0


def all_ranking_metrics(ranked: list[str], rel: set[str]) -> dict[str, float]:
    """Recall@{1,5,10,20}, all-evidence recall@{5,10,20}, NDCG@10 and MRR for one ranked list."""
    return {
        "R@1": recall_at_k(ranked, rel, 1),
        "R@5": recall_at_k(ranked, rel, 5),
        "R@10": recall_at_k(ranked, rel, 10),
        "R@20": recall_at_k(ranked, rel, 20),
        "AllR@5": all_evidence_recall_at_k(ranked, rel, 5),
        "AllR@10": all_evidence_recall_at_k(ranked, rel, 10),
        "AllR@20": all_evidence_recall_at_k(ranked, rel, 20),
        "NDCG@10": ndcg_at_k(ranked, rel, 10),
        "MRR": mrr(ranked, rel),
    }


def paired_permutation_test(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation test on per-query differences."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((flips * d).mean(axis=1))
    return float((np.sum(null >= obs) + 1) / (n + 1))


# ---------------- QA metrics (SQuAD-style normalization, as in LoCoMo) ----------------

def _normalize(s: str) -> str:
    s = s.lower().replace(",", "")
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    """1.0 if the normalized prediction equals the normalized gold answer, else 0.0."""
    return float(_normalize(pred) == _normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    """SQuAD-style token F1 between a predicted and a gold answer (as in the LoCoMo paper)."""
    p, g = _normalize(pred).split(), _normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)
