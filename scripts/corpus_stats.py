"""Per-user memory sizes of LongMemEval and PerLTQA (the numbers in the setup table and in docs/).

Writes results/more_corpus_stats.csv: for each dataset and memory unit kind, the number of users and the mean
number of non-empty units per user. A LongMemEval "user" is the chat history behind one question.

Usage: python3 scripts/corpus_stats.py   (needs data/ from scripts/download_more_data.sh; about a minute)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.corpora import load_longmemeval, load_perltqa  # noqa: E402

RES = ROOT / "results"


def main() -> None:
    rows = []
    try:
        data = {"longmemeval": load_longmemeval(), "perltqa": load_perltqa()}
    except FileNotFoundError:
        sys.exit("data missing: run `bash scripts/download_more_data.sh` first")
    for ds, corpora in data.items():
        kinds = sorted({u.kind for c in corpora for u in c.units})
        for k in kinds + ["all"]:
            n = [sum(1 for u in c.units if u.text and (k == "all" or u.kind == k)) for c in corpora]
            rows.append({"dataset": ds, "kind": k, "users": len(corpora), "units_per_user": round(sum(n) / len(n), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "more_corpus_stats.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
