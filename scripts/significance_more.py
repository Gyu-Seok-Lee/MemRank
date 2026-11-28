"""Paired permutation tests for experiment 5 (LongMemEval and PerLTQA), from the saved per-query scores.

Every ranker is compared with BM25 on the same questions and granularity (two-sided paired sign-flip
test, 10,000 flips, seed 0). Reads results/{dataset}_per_query.csv written by run_more_datasets.py and
writes results/more_significance.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.metrics import paired_permutation_test  # noqa: E402

RES = ROOT / "results"
METRICS = ["R@10", "NDCG@10", "MRR"]


def main() -> None:
    md = ["# Experiment 5: each ranker against BM25 (paired permutation test, 10,000 flips)\n",
          "diff = ranker minus BM25 on the same questions; p is two-sided.\n"]
    for ds in ("longmemeval", "perltqa"):
        path = RES / f"{ds}_per_query.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"qid": str, "user": str})
        md += [f"## {ds}\n", "| granularity | ranker | " + " | ".join(f"{m} diff | p" for m in METRICS) + " |",
               "|---|---|" + "---|---|" * len(METRICS)]
        for gran, g in df.groupby("granularity", sort=False):
            base = g[g.method == "BM25"].set_index("qid")
            for method, sub in g.groupby("method", sort=False):
                if method == "BM25":
                    continue
                sub = sub.set_index("qid").loc[base.index]
                cells = []
                for m in METRICS:
                    a, b = sub[m].to_numpy(), base[m].to_numpy()
                    cells.append(f"{a.mean() - b.mean():+.4f} | {paired_permutation_test(a, b):.4f}")
                md.append(f"| {gran} | {method} | " + " | ".join(cells) + " |")
        md.append("")
    (RES / "more_significance.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
