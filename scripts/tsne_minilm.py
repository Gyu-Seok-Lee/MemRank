"""t-SNE map of one user's memory (conv-41: turns, facts, summaries) in the MiniLM space the hybrid uses.

Same units and rendering as the mixed memory index (memrank.memory, run_memory.py). Each point carries
its MiniLM cosine to the question "What are the names of John's children?" and its rank by that cosine,
so the map can be read together with the exact numbers. t-SNE: scripts/slide_data.py (exact, numpy, seed 0).

Output: results/tsne_conv41_minilm.csv
Usage: python3 scripts/tsne_minilm.py   (needs the MiniLM copy from scripts/download_models.sh)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from memrank.memory import load_memories  # noqa: E402
from memrank.retrievers import get_encoder  # noqa: E402
from slide_data import tsne  # noqa: E402

RES = ROOT / "results"


def main() -> None:
    mem = next(m for m in load_memories() if m.conv.conv_id == "conv-41")
    q = next(q for q in mem.conv.queries if q.question == "What are the names of John's children?")
    units = mem.units
    enc = get_encoder("minilm")
    X = enc.encode([u.render() for u in units] + [q.question], normalize_embeddings=True)
    sim = X[:-1] @ X[-1]
    order = np.argsort(-sim, kind="stable")
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    Y = tsne(X.astype(float))
    ev = set(q.evidence)
    rows = [{"uid": u.uid, "kind": u.kind, "owner": u.owner, "session": u.session,
             "evidence": u.kind == "turn" and u.uid in ev, "built_from_evidence": bool(u.sources & ev),
             "cos_to_question": round(float(sim[i]), 4), "cos_rank_all_units": int(rank[i]),
             "x": Y[i, 0], "y": Y[i, 1], "text": u.text[:120]} for i, u in enumerate(units)]
    rows.append({"uid": q.qid, "kind": "question", "owner": "", "session": 0, "evidence": False,
                 "built_from_evidence": False, "cos_to_question": 1.0, "cos_rank_all_units": 0,
                 "x": Y[-1, 0], "y": Y[-1, 1], "text": q.question})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "tsne_conv41_minilm.csv", index=False)
    print(d[d.evidence | d.built_from_evidence][["uid", "kind", "cos_to_question", "cos_rank_all_units", "x", "y"]])
    print("units", len(units), d.kind.value_counts().to_dict())


if __name__ == "__main__":
    main()
