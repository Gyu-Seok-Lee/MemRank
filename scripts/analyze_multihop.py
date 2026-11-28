"""Analysis: why do multi-evidence questions fail, and does slate-style selection help?

1. Diagnostics for questions with 2+ evidence turns: rank of the easiest vs. hardest
   evidence turn, query-term overlap of each, and how many sessions the evidence spans.
2. Selection as a slate instead of a ranking: re-select the top-k from the BM25 + RM3
   candidates with (a) MMR (maximal marginal relevance, TF-IDF redundancy penalty) and
   (b) a per-session cap, and (c) two-hop bridging: re-query with the question plus the
   top-1 turn (or, as an oracle ceiling, the best-ranked gold turn) and fuse with RRF.
   Report all-evidence recall@k against plain top-k.

Writes results/multihop_analysis.md and results/multihop_slate.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.data import CATEGORY_NAMES, load_locomo  # noqa: E402
from memrank.metrics import all_evidence_recall_at_k, paired_permutation_test, recall_at_k  # noqa: E402
from memrank.retrievers import BM25RM3, TfidfSpace, rrf, tokenize  # noqa: E402

RES = ROOT / "results"
POOL = 50


def mmr_select(scores: np.ndarray, emb: np.ndarray, k: int, lam: float) -> list[int]:
    cand = list(np.argsort(-scores)[:POOL])
    s = (scores[cand] - scores[cand].min()) / (np.ptp(scores[cand]) + 1e-12)
    chosen: list[int] = []
    while cand and len(chosen) < k:
        if chosen:
            sim = emb[cand] @ emb[chosen].T
            red = sim.max(axis=1)
        else:
            red = np.zeros(len(cand))
        j = int(np.argmax(lam * s - (1 - lam) * red))
        chosen.append(cand.pop(j))
        s = np.delete(s, j)
    return chosen


def session_cap_select(scores: np.ndarray, sessions: list[int], k: int, cap: int) -> list[int]:
    chosen, used = [], {}
    for i in np.argsort(-scores):
        if used.get(sessions[i], 0) < cap:
            chosen.append(int(i))
            used[sessions[i]] = used.get(sessions[i], 0) + 1
        if len(chosen) == k:
            break
    return chosen


def main() -> None:
    convs = load_locomo()
    background = [u.render() for c in convs for u in c.units]
    space = TfidfSpace(background)
    diag, slate = [], []
    for conv in convs:
        uids = [u.uid for u in conv.units]
        idx = {u: i for i, u in enumerate(uids)}
        sess = [u.session for u in conv.units]
        docs = [u.render() for u in conv.units]
        r = BM25RM3(docs)
        emb = space.embed(docs)
        tok = [set(tokenize(d)) for d in docs]
        for q in conv.queries:
            if not q.evidence:
                continue
            sc = r.scores(q.question)
            order = np.argsort(-sc, kind="stable")
            rank = np.empty(len(order), dtype=int)
            rank[order] = np.arange(1, len(order) + 1)
            rel = set(q.evidence)
            qt = set(tokenize(q.question))
            if len(rel) >= 2:
                ranks = sorted(rank[idx[e]] for e in rel)
                ov = sorted((len(qt & tok[idx[e]]) / max(len(qt), 1) for e in rel), reverse=True)
                diag.append({"category": q.category, "n_ev": len(rel),
                             "best_rank": ranks[0], "worst_rank": ranks[-1],
                             "overlap_best": ov[0], "overlap_worst": ov[-1],
                             "sessions": len({sess[idx[e]] for e in rel})})
            # Two-hop bridging: re-query with the question + a retrieved (or gold) turn,
            # then fuse the two rankings with RRF.
            def bridge(seed: int) -> np.ndarray:
                sc2 = r.scores(q.question + " " + conv.units[seed].text)
                return rrf([sc, sc2])
            bridged_auto = bridge(int(order[0]))
            best_gold = min(rel, key=lambda e: rank[idx[e]])
            bridged_oracle = bridge(idx[best_gold])
            for k in (5, 10):
                sel = {"top-k (BM25 + RM3)": [uids[i] for i in order[:k]]}
                for lam in (0.7, 0.85):
                    sel[f"MMR lambda={lam}"] = [uids[i] for i in mmr_select(sc, emb, k, lam)]
                for cap in (1, 2):
                    sel[f"Session cap {cap}"] = [uids[i] for i in session_cap_select(sc, sess, k, cap)]
                sel["Two-hop (seed = top-1 turn)"] = [uids[i] for i in np.argsort(-bridged_auto, kind="stable")[:k]]
                sel["Two-hop (seed = best gold turn, oracle)"] = [uids[i] for i in np.argsort(-bridged_oracle, kind="stable")[:k]]
                for name, chosen in sel.items():
                    slate.append({"qid": q.qid, "category": q.category, "multi": len(rel) >= 2,
                                  "k": k, "method": name,
                                  "R@k": recall_at_k(chosen, rel, k),
                                  "AllR@k": all_evidence_recall_at_k(chosen, rel, k)})

    d = pd.DataFrame(diag)
    s = pd.DataFrame(slate)
    s.to_csv(RES / "multihop_slate.csv", index=False)

    lines = ["# Multi-evidence analysis (BM25 + RM3, text + captions)\n"]
    lines.append(f"Questions with 2+ evidence turns: {len(d)}.\n")
    g = d.groupby(d.category.map(lambda c: f"{c} {CATEGORY_NAMES[c]}")).agg(
        n=("n_ev", "size"), median_best_rank=("best_rank", "median"),
        median_worst_rank=("worst_rank", "median"),
        overlap_best=("overlap_best", "mean"), overlap_worst=("overlap_worst", "mean"),
        mean_sessions=("sessions", "mean")).round(3)
    lines += ["## Easiest vs. hardest evidence turn per question\n",
              "Rank = position in the BM25 + RM3 ranking; overlap = share of question terms "
              "that appear in the turn.\n", g.to_markdown(), ""]

    lines.append("## Slate selection and two-hop bridging: all-evidence recall\n")
    for k in (5, 10):
        sub = s[s.k == k]
        t = sub.pivot_table(index="method", columns="multi", values="AllR@k", aggfunc="mean")
        t.columns = ["single-evidence" if not c else "multi-evidence" for c in t.columns]
        t["R@k (all)"] = sub.groupby("method")["R@k"].mean()
        base = sub[sub.method == "top-k (BM25 + RM3)"].set_index("qid")
        pv = {}
        for m in t.index:
            if m.startswith("top-k"):
                continue
            o = sub[(sub.method == m)].set_index("qid").loc[base.index]
            mm = base.multi.values
            pv[m] = paired_permutation_test(o["AllR@k"].values[mm], base["AllR@k"].values[mm])
        t["p (multi vs top-k)"] = pd.Series(pv)
        lines += [f"### k = {k}\n", t.round(4).to_markdown(), ""]
    lines.append("The oracle two-hop row seeds the second query with a gold turn, so its "
                 "single-evidence column is not meaningful (the seed is the answer); read only "
                 "its multi-evidence column, which is a ceiling for lexical bridging.\n")
    (RES / "multihop_analysis.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
