"""Full rankings (every turn, not only the top 20) for the numbers the slides quote.

The saved rankings (results/rankings_top20.jsonl, results/memory_rankings_top20.jsonl) stop at
rank 20. This script re-runs the same rankers over every LoCoMo turn and saves the full rank of
every evidence turn, so ranks below 20 (for example Sara's turn in conv-41-q40) can be checked.
It first checks that its top 20 equals the saved top 20 for every query and ranker.

Outputs (results/):
  evidence_ranks_full.csv     qid, category, method, evidence turn, its rank among all turns
                              (experiment 1 setup: turns with image captions)
  speaker_signal_ranks.csv    rank of every evidence turn under the turn-level hybrid with the
                              speaker signal at beta = 0, 0.05, 0.1, 0.3 (lambda = 0), as in run_memory.py
  multievidence_ranks_hybrid.csv  best and worst evidence rank per question with 2+ evidence turns,
                              under the hybrid (BM25 + MiniLM, linear, alpha 0.5)
  score_gap_hybrid.csv        per question: hybrid score (min-max, 0-1) of each evidence turn and the
                              score of the turn at rank 5, for evidence vs. non-evidence plots
  full_rankings_check.md      the top-20 agreement check and the conv-41-q40 facts quoted on slides

Usage: python3 scripts/full_rankings.py   (needs the MiniLM copy from scripts/download_models.sh)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from memrank.data import load_locomo  # noqa: E402
from memrank.memory import load_memories, profile_signal, rescore  # noqa: E402
from memrank.retrievers import BM25, BM25RM3, Dense, QLDirichlet, linear_fusion  # noqa: E402

RES = ROOT / "results"
BETAS = (0.0, 0.05, 0.1, 0.3)


def full_rank(scores: np.ndarray) -> np.ndarray:
    """rank[i] = 1-based rank of item i (stable sort on descending score, as memrank.metrics.ranking)."""
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(order), dtype=int)
    r[order] = np.arange(1, len(order) + 1)
    return r


def main() -> None:
    convs = load_locomo()
    saved = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / "rankings_top20.jsonl").open()}
    names = {"BM25": "BM25", "BM25 + RM3": "BM25 + RM3", "QL Dirichlet": "QL Dirichlet",
             "MiniLM": "Dense (minilm)", "Hybrid": "Hybrid linear a=0.5 (BM25 + minilm)"}
    rows, gap, multi, check = [], [], [], {m: [0, 0] for m in names}
    ex = {}
    for conv in convs:
        uids = [u.uid for u in conv.units]
        idx = {u: i for i, u in enumerate(uids)}
        docs = [u.render(use_caption=True) for u in conv.units]
        qs = [q for q in conv.queries if q.evidence]
        texts = [q.question for q in qs]
        S = {"BM25": np.stack([BM25(docs).scores(t) for t in texts]),
             "BM25 + RM3": np.stack([BM25RM3(docs).scores(t) for t in texts]),
             "QL Dirichlet": np.stack([QLDirichlet(docs).scores(t) for t in texts])}
        de = Dense(docs, "minilm")
        S["MiniLM"] = de.encode_queries(texts) @ de.D.T
        S["Hybrid"] = np.stack([linear_fusion(S["BM25"][i], S["MiniLM"][i], 0.5) for i in range(len(qs))])
        for i, q in enumerate(qs):
            ev = sorted(set(q.evidence))
            for m, M in S.items():
                rk = full_rank(M[i])
                top = [uids[j] for j in np.argsort(-M[i], kind="stable")[:20]]
                check[m][0] += 1
                check[m][1] += top == saved[q.qid][names[m]]
                for e in ev:
                    rows.append({"qid": q.qid, "category": q.category, "method": m, "uid": e,
                                 "rank": int(rk[idx[e]]), "n_turns": len(uids)})
                if m == "Hybrid":
                    h = linear_fusion(S["BM25"][i], S["MiniLM"][i], 0.5)
                    srt = np.sort(h)[::-1]
                    for e in ev:
                        gap.append({"qid": q.qid, "category": q.category, "uid": e, "score": float(h[idx[e]]),
                                    "rank": int(rk[idx[e]]), "score_rank5": float(srt[4]),
                                    "score_rank1": float(srt[0])})
                    if len(ev) >= 2:
                        r = sorted(int(rk[idx[e]]) for e in ev)
                        multi.append({"qid": q.qid, "category": q.category, "n_evidence": len(r),
                                      "n_turns": len(uids), "best_rank": r[0], "worst_rank": r[-1]})
            if q.qid == "conv-41-q40":
                ex = {"qid": q.qid, "question": q.question, "evidence": ev, "n_turns": len(uids),
                      "n_sessions": len({u.session for u in conv.units}),
                      "turns_by_speaker": pd.Series([u.speaker for u in conv.units]).value_counts().to_dict(),
                      "ranks": {m: {e: int(full_rank(M[i])[idx[e]]) for e in ev} for m, M in S.items()},
                      "minilm_cosine": {e: round(float(S["MiniLM"][i][idx[e]]), 4) for e in ev},
                      "minilm_cosine_rank": {e: int(full_rank(S["MiniLM"][i])[idx[e]]) for e in ev}}
        print(conv.conv_id, len(uids), "turns", flush=True)

    pd.DataFrame(rows).to_csv(RES / "evidence_ranks_full.csv", index=False)
    pd.DataFrame(gap).to_csv(RES / "score_gap_hybrid.csv", index=False)
    pd.DataFrame(multi).to_csv(RES / "multievidence_ranks_hybrid.csv", index=False)

    # Speaker signal on the turn-level memory index (same units and rendering as run_memory.py).
    msaved = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / "memory_rankings_top20.jsonl").open()}
    srows, mcheck = [], [0, 0]
    for m in load_memories():
        units = m.of(("turn",))
        uids = [u.uid for u in units]
        idx = {u: i for i, u in enumerate(uids)}
        docs = [u.render() for u in units]
        qs = [q for q in m.conv.queries if q.evidence]
        texts = [q.question for q in qs]
        bm = np.stack([BM25(docs).scores(t) for t in texts])
        de = Dense(docs, "minilm")
        dn = de.encode_queries(texts) @ de.D.T
        for i, q in enumerate(qs):
            h = linear_fusion(bm[i], dn[i], 0.5)
            prof = profile_signal(units, q.question, m.speakers)
            top = [uids[j] for j in np.argsort(-h, kind="stable")[:20]]
            mcheck[0] += 1
            mcheck[1] += top == msaved[q.qid]["turn hybrid"]
            for b in BETAS:
                rk = full_rank(rescore(h, None, prof, 0.0, b))
                for e in sorted(set(q.evidence)):
                    if e in idx:
                        srows.append({"qid": q.qid, "category": q.category, "beta": b, "uid": e,
                                      "owner": units[idx[e]].owner, "speaker_named": bool(prof.any()),
                                      "rank": int(rk[idx[e]])})
    pd.DataFrame(srows).to_csv(RES / "speaker_signal_ranks.csv", index=False)

    lines = ["# Full-ranking check", "",
             "Top 20 of this script vs. the saved top 20 (identical lists / queries):", ""]
    lines += [f"- {m}: {ok} / {n}" for m, (n, ok) in check.items()]
    lines += [f"- turn-level memory hybrid (run_memory.py): {mcheck[1]} / {mcheck[0]}", "",
              "## conv-41-q40", "", "```json", json.dumps(ex, indent=1), "```", ""]
    (RES / "full_rankings_check.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
