"""Tables for experiment 8: answer quality per reader and memory condition, with paired tests.

Reads results/readers/answers_*.csv (from run_readers.py; the judge column from judge_answers.py if it
has been run) and writes results/readers/summary.md, summary.csv and tests.csv (every paired test with its
raw and Holm-adjusted p). Only questions answered by every
reader are used, so all rows of a table are on the same questions.

  python scripts/summarize_readers.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.data import CATEGORY_NAMES  # noqa: E402
from memrank.metrics import paired_permutation_test  # noqa: E402

RES = ROOT / "results" / "readers"
HYB = "Top-5 Hybrid linear a=0.5 (BM25 + minilm)"
SHORT = {"No memory": "No memory", "Top-5 BM25": "BM25 turns", HYB: "Hybrid turns",
         "Same budget: mixed hybrid": "Mixed memory", "Oracle evidence": "Gold evidence"}
COMPARE = [("BM25 turns", "No memory"), ("Hybrid turns", "BM25 turns"),
           ("Mixed memory", "Hybrid turns"), ("Gold evidence", "Mixed memory")]
ORDER = ["flan-t5-large", "Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct"]


def holm_adjust(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p values (family-wise error over all the tests given)."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def main() -> None:
    df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in sorted(RES.glob("answers_*.csv"))])
    df["condition"] = df.condition.map(SHORT)
    readers = [r for r in ORDER if r in set(df.reader)] + sorted(set(df.reader) - set(ORDER))
    common = set.intersection(*[set(df[df.reader == r].qid) for r in readers])
    df = df[df.qid.isin(common)]
    scores = ["F1", "EM"] + (["judge"] if "judge" in df and df.judge.ne("").all() else [])
    for s in scores:
        df[s] = df[s].astype(float)
    conds = list(SHORT.values())
    n = len(common)

    tab = (df.groupby(["reader", "condition"])[scores].mean()
           .reindex(pd.MultiIndex.from_product([readers, conds])).round(3))
    tab.to_csv(RES / "summary.csv")
    md = [f"# Experiment 8: answer quality across readers ({n} LoCoMo questions, categories 1-4)\n",
          "Same questions, prompts and word budget for every reader; greedy decoding. "
          "F1 and EM are token F1 and exact match after normalization; "
          + ("judge is the share of answers Llama-3.2-3B-Instruct accepts as correct "
             "(see judge_checks.md for its limits)." if "judge" in scores else "no judge column yet."), ""]
    for s in scores:
        wide = tab[s].unstack()[conds].loc[readers]
        md += [f"## {s}\n", wide.to_markdown(), ""]

    tests = []  # (reader, comparison, score, diff, p)
    for r in readers:
        sub = df[df.reader == r]
        for a, b in COMPARE:
            x = sub[sub.condition == a].set_index("qid").sort_index()
            y = sub[sub.condition == b].set_index("qid").sort_index()
            for s in scores:
                tests.append((r, f"{a} vs {b}", s, (x[s] - y[s]).mean(),
                              paired_permutation_test(x[s].values, y[s].values)))
    holm = holm_adjust([t[4] for t in tests])
    fmt = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
    md += ["## Paired permutation tests (10,000 sign flips, same questions)\n",
           f"p is the raw two-sided p (smallest possible 1/10,001); Holm is p adjusted with Holm's method over all "
           f"{len(tests)} tests in this table. Read a difference as significant only when Holm < 0.05.\n",
           "| reader | comparison | " + " | ".join(f"diff {s} | p | Holm" for s in scores) + " |",
           "|---|---|" + "---|---|---|" * len(scores)]
    for i in range(0, len(tests), len(scores)):
        row = tests[i:i + len(scores)]
        cells = [c for t, h in zip(row, holm[i:i + len(scores)]) for c in (f"{t[3]:+.3f}", fmt(t[4]), fmt(h))]
        md.append(f"| {row[0][0]} | {row[0][1]} | " + " | ".join(cells) + " |")
    md.append("")
    pd.DataFrame([dict(zip(["reader", "comparison", "score", "diff", "p"], t), holm=h) for t, h in zip(tests, holm)]
                 ).to_csv(RES / "tests.csv", index=False)

    main_score = "judge" if "judge" in scores else "F1"
    cat = (df.pivot_table(index=["reader", "condition"], columns="category", values=main_score, aggfunc="mean")
           .reindex(pd.MultiIndex.from_product([readers, conds]))
           .rename(columns=lambda c: f"{c} {CATEGORY_NAMES[int(c)]}").round(3))
    cat.index = [f"{r}: {c}" for r, c in cat.index]
    md += [f"## {main_score} by question category\n", cat.to_markdown(), ""]
    (RES / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
