"""Data for the presentation plots (numpy only; no model downloads needed).

1. Recall@k and all-evidence recall@k for k = 1..20, for every ranker, from the saved
   top-20 rankings (results/rankings_top20.jsonl) and the cleaned LoCoMo evidence.
   -> results/recall_at_k_curve.csv
2. Ranks of the best- and worst-ranked evidence turn for every LoCoMo question with 2+
   evidence turns, under BM25 + RM3 over all turns (same setup as analyze_multihop.py).
   -> results/multievidence_ranks.csv
3. A 2-D t-SNE map of one user's memory (conv-41: turns, facts, summaries) and the
   question "What are the names of John's children?", in the TF-IDF space of the
   course's vector-space ranker (fit on all LoCoMo turns). MiniLM is not used here.
   -> results/tsne_conv41_tfidf.csv

Usage: python3 scripts/slide_data.py [--data data/locomo10.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from memrank.data import DATA_PATH, load_locomo  # noqa: E402
from memrank.memory import load_memories  # noqa: E402
from memrank.metrics import all_evidence_recall_at_k, recall_at_k  # noqa: E402
from memrank.retrievers import BM25RM3, TfidfSpace  # noqa: E402

RES = ROOT / "results"


def recall_curve(convs) -> pd.DataFrame:
    ev = {q.qid: set(q.evidence) for c in convs for q in c.queries if q.evidence}
    rows = []
    for line in (RES / "rankings_top20.jsonl").read_text().splitlines():
        r = json.loads(line)
        rel = ev.get(r["qid"])
        if not rel:
            continue
        for m, ranked in r["rankings"].items():
            for k in range(1, 21):
                rows.append((m, k, r["qid"], recall_at_k(ranked, rel, k), all_evidence_recall_at_k(ranked, rel, k)))
    d = pd.DataFrame(rows, columns=["method", "k", "qid", "recall", "all_evidence_recall"])
    out = d.groupby(["method", "k"]).agg(queries=("qid", "nunique"), recall=("recall", "mean"),
                                         all_evidence_recall=("all_evidence_recall", "mean")).reset_index()
    return out


def multievidence_ranks(convs) -> pd.DataFrame:
    rows = []
    for conv in convs:
        idx = {u.uid: i for i, u in enumerate(conv.units)}
        r = BM25RM3([u.render() for u in conv.units])
        for q in conv.queries:
            if len(set(q.evidence)) < 2:
                continue
            sc = r.scores(q.question)
            order = np.argsort(-sc, kind="stable")
            rank = np.empty(len(order), dtype=int)
            rank[order] = np.arange(1, len(order) + 1)
            ranks = sorted(int(rank[idx[e]]) for e in set(q.evidence))
            rows.append({"qid": q.qid, "category": q.category, "n_evidence": len(ranks), "n_turns": len(order),
                         "best_rank": ranks[0], "worst_rank": ranks[-1]})
    return pd.DataFrame(rows)


def tsne(X: np.ndarray, perplexity: float = 30.0, iters: int = 1000, seed: int = 0) -> np.ndarray:
    """Exact t-SNE (van der Maaten & Hinton, 2008) on cosine distances, plain numpy."""
    n = len(X)
    D = np.clip(1 - X @ X.T, 0, None) ** 2
    P = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        lo, hi, beta = 1e-20, 1e20, 1.0
        di = np.delete(D[i], i)
        for _ in range(60):
            p = np.exp(-di * beta)
            sp = p.sum() + 1e-12
            H = np.log(sp) + beta * (di * p).sum() / sp
            if abs(H - target) < 1e-5:
                break
            if H > target:
                lo = beta
                beta = beta * 2 if hi >= 1e20 else (beta + hi) / 2
            else:
                hi = beta
                beta = (beta + lo) / 2
        P[i, np.arange(n) != i] = p / sp
    P = (P + P.T) / (2 * n)
    P = np.maximum(P, 1e-12)
    rng = np.random.default_rng(seed)
    Y = rng.normal(0, 1e-4, (n, 2))
    V = np.zeros_like(Y)
    gains = np.ones_like(Y)
    for it in range(iters):
        sq = (Y ** 2).sum(1)
        num = 1 / (1 + sq[:, None] + sq[None, :] - 2 * Y @ Y.T)
        np.fill_diagonal(num, 0)
        Q = np.maximum(num / num.sum(), 1e-12)
        PP = P * (12 if it < 250 else 1)
        W = (PP - Q) * num
        G = 4 * ((np.diag(W.sum(1)) - W) @ Y)
        mom = 0.5 if it < 250 else 0.8
        gains = (gains + 0.2) * ((G > 0) != (V > 0)) + gains * 0.8 * ((G > 0) == (V > 0))
        gains = np.maximum(gains, 0.01)
        V = mom * V - 200 * gains * G
        Y = Y + V
        Y -= Y.mean(0)
    return Y


def tsne_conv41(path) -> pd.DataFrame:
    convs = load_locomo(path)
    space = TfidfSpace([u.render() for c in convs for u in c.units])
    mem = next(m for m in load_memories(path) if m.conv.conv_id == "conv-41")
    q = next(q for q in mem.conv.queries if q.question == "What are the names of John's children?")
    units = mem.units
    X = space.embed([u.text for u in units] + [q.question])
    keep = np.linalg.norm(X, axis=1) > 0
    Y = np.full((len(X), 2), np.nan)
    Y[keep] = tsne(X[keep])
    sim = X @ X[-1]
    rows = [{"uid": u.uid, "kind": u.kind, "owner": u.owner, "session": u.session,
             "evidence": bool(u.sources & set(q.evidence)) and u.kind == "turn",
             "built_from_evidence": bool(u.sources & set(q.evidence)),
             "cos_to_question": float(sim[i]), "x": Y[i, 0], "y": Y[i, 1], "text": u.text[:120]}
            for i, u in enumerate(units)]
    rows.append({"uid": q.qid, "kind": "question", "owner": "", "session": 0, "evidence": False,
                 "built_from_evidence": False, "cos_to_question": 1.0, "x": Y[-1, 0], "y": Y[-1, 1],
                 "text": q.question})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    a = ap.parse_args()
    convs = load_locomo(a.data)
    rc = recall_curve(convs)
    rc.to_csv(RES / "recall_at_k_curve.csv", index=False)
    me = multievidence_ranks(convs)
    me.to_csv(RES / "multievidence_ranks.csv", index=False)
    ts = tsne_conv41(a.data)
    ts.to_csv(RES / "tsne_conv41_tfidf.csv", index=False)
    print(rc[rc.k.isin([1, 5, 10, 20])].pivot(index="method", columns="k", values="recall").round(4))
    mh = me[me.category == 1]
    print("multi-hop 2+ evidence:", len(mh), "median best", mh.best_rank.median(), "median worst", mh.worst_rank.median())
    print(ts[ts.kind != "turn"].kind.value_counts().to_dict(), "turns", (ts.kind == "turn").sum())


if __name__ == "__main__":
    main()
