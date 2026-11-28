"""Hyperparameter sensitivity of the lexical and LSA rankers on LoCoMo turns.

The main tables use standard defaults fixed in advance (BM25 k1 = 1.2, b = 0.75; RM3 5 feedback
turns, 10 terms, original-query weight 0.6; QL mu = 50; LSA 200 dimensions). Here we sweep each
setting over all 1,982 evidence-labeled questions and also report an honest tuned number:
leave-one-conversation-out cross-validation picks the best setting on the other nine conversations
(by NDCG@10) and scores it on the held-out one. If the CV number is close to the default, the
defaults are not leaving much on the table and the comparisons in the README are fair.
(The fusion weight alpha is swept in run_retrieval.py, results/retrieval_alpha_sweep.md.)

Outputs: results/sweep_<ranker>.csv (every setting) and results/hyperparameter_sweeps.md (summary).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.data import load_locomo  # noqa: E402
from memrank.metrics import all_ranking_metrics, ranking  # noqa: E402
from memrank.retrievers import BM25, BM25RM3, QLDirichlet, TfidfSpace, VectorSpace  # noqa: E402

RES = ROOT / "results"

GRIDS = {
    "BM25": ({"k1": 1.2, "b": 0.75},
             [{"k1": k, "b": b} for k, b in itertools.product([0.3, 0.6, 0.9, 1.2, 1.5, 2.0], [0.1, 0.2, 0.3, 0.5, 0.75, 0.9])]),
    "BM25 + RM3": ({"fb_docs": 5, "n_terms": 10, "orig_weight": 0.6},
                   [{"fb_docs": f, "n_terms": n, "orig_weight": w}
                    for f, n, w in itertools.product([3, 5, 10], [5, 10, 20, 40], [0.4, 0.6, 0.8])]),
    "QL Dirichlet": ({"mu": 50.0}, [{"mu": m} for m in [10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0]]),
    "LSA": ({"lsa_dim": 200}, [{"lsa_dim": d} for d in [50, 100, 200, 300, 500, 800, 1200]]),
}


def main() -> None:
    convs = load_locomo()
    data = []
    for c in convs:
        qs = [q for q in c.queries if q.evidence]
        data.append((c, [u.uid for u in c.units], [u.render() for u in c.units], qs))
    background = [d for _, _, docs, _ in data for d in docs]
    rows = []
    for name, (default, grid) in GRIDS.items():
        for setting in grid:
            key = ", ".join(f"{k}={v:g}" for k, v in setting.items())
            space = TfidfSpace(background, lsa_dim=setting["lsa_dim"]) if name == "LSA" else None
            for c, uids, docs, qs in data:
                if name == "BM25":
                    r = BM25(docs, **setting)
                elif name == "BM25 + RM3":
                    r = BM25RM3(docs, **setting)
                elif name == "QL Dirichlet":
                    r = QLDirichlet(docs, **setting)
                else:
                    r = VectorSpace(docs, space, "LSA")
                for q in qs:
                    m = all_ranking_metrics(ranking(r.scores(q.question), uids), set(q.evidence))
                    rows.append({"ranker": name, "setting": key, "default": setting == default,
                                 "conv": c.conv_id, "qid": q.qid, "NDCG@10": m["NDCG@10"], "R@10": m["R@10"]})
            print(f"{name} {key}", flush=True)
    df = pd.DataFrame(rows)
    md = ["# Hyperparameter sensitivity on LoCoMo turns (1,982 questions)\n",
          "Default = the setting used in every other table, fixed in advance. Best = the best single "
          "setting on all questions (optimistic, tuned on the test questions). CV = leave-one-conversation-"
          "out: the setting is picked on nine conversations and scored on the tenth.\n",
          "| Ranker | Default | NDCG@10 default | Best setting | NDCG@10 best | NDCG@10 CV | R@10 default | R@10 CV |",
          "|---|---|---|---|---|---|---|---|"]
    for name, sub in df.groupby("ranker", sort=False):
        per = sub.groupby("setting")[["NDCG@10", "R@10"]].mean()
        per.round(4).sort_values("NDCG@10", ascending=False).to_csv(
            RES / f"sweep_{name.lower().replace(' + ', '_').replace(' ', '_')}.csv")
        dkey = sub[sub["default"]].setting.iloc[0]
        best = per["NDCG@10"].idxmax()
        cv = []
        for conv in sub.conv.unique():
            train = sub[sub.conv != conv].groupby("setting")["NDCG@10"].mean()
            cv.append(sub[(sub.conv == conv) & (sub.setting == train.idxmax())])
        cv = pd.concat(cv)
        md.append(f"| {name} | {dkey} | {per.loc[dkey, 'NDCG@10']:.4f} | {best} | {per.loc[best, 'NDCG@10']:.4f} | "
                  f"{cv['NDCG@10'].mean():.4f} | {per.loc[dkey, 'R@10']:.4f} | {cv['R@10'].mean():.4f} |")
    (RES / "hyperparameter_sweeps.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
