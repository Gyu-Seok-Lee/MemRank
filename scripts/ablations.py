"""One table of ablations: remove or swap one part of the full system and measure the change.

Reads the per-question outputs of experiments 1 to 4 (no model is run) and writes
results/ablations.md and results/ablations.csv; it stops without writing if an input is missing, so the row
numbers never shift. "reference" is the system the row changes (the hybrid, or the mixed index). Every p-value is a paired sign-flip permutation test
(10,000 flips) on the same questions.

  Ranking rows   LoCoMo evidence ranking, from results/retrieval_per_query.csv (run_retrieval.py) and the
                 signal tables of run_memory.py
  Answer rows    Flan-T5-large answer F1 at the same word budget, from results/qa_per_question_*.csv and
                 results/qa_memory_per_question_*.csv (run_qa.py, run_qa_memory.py)

  python scripts/ablations.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.metrics import paired_permutation_test  # noqa: E402

RES = ROOT / "results"
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"
TURNS = f"Top-5 {HYB}"


def paired(df: pd.DataFrame, key: str, full: str, ablated: str, metric: str) -> tuple[float, float, float]:
    a = df[df[key] == full].set_index("qid")[metric].sort_index()
    b = df[df[key] == ablated].set_index("qid")[metric].loc[a.index]
    return float(a.mean()), float(b.mean()), paired_permutation_test(b.values, a.values)


def signal_row(name: str) -> tuple[float, float, float]:
    """Full and ablated NDCG@10 and p for a signal on turns (answerable questions), from run_memory.py."""
    tab = pd.read_csv(RES / "memory_signals_answerable.csv", index_col=[0, 1])
    sig = (RES / "memory_significance.md").read_text()
    m = re.search(rf"\| categories 1-4 \(adversarial excluded\) \| turn \| \+ {name} \| ([+-][\d.]+) \| ([\d.]+) \|", sig)
    return (float(tab.loc[("turn", f"+ {name}"), "NDCG@10"]), float(tab.loc[("turn", "Hybrid"), "NDCG@10"]),
            float(m.group(2)))


def main() -> None:
    rows = []

    def add(group, what, full, abl, p, metric, where):
        rows.append({"group": group, "ablation": what, "metric": metric, "reference": round(full, 4),
                     "ablated": round(abl, 4), "change": round(abl - full, 4), "p": round(p, 4), "where": where})

    rpq = RES / "retrieval_per_query.csv"
    if rpq.exists():
        r = pd.read_csv(rpq)
        tc = r[r.setting == "text+caption"]
        for what, other in (("Hybrid without its dense half (BM25 only)", "BM25"),
                            ("Hybrid without its BM25 half (MiniLM only)", "Dense (minilm)"),
                            ("Linear fusion replaced by rank fusion (RRF)", "Hybrid RRF (BM25 + minilm)")):
            add("ranking", what, *paired(tc, "method", HYB, other, "R@10"), "R@10", "Exp. 1")
        h = r[r.method == HYB]
        add("ranking", "Image captions removed from turns", *paired(h, "setting", "text+caption", "text-only", "R@10"),
            "R@10", "Exp. 1")
    else:
        raise SystemExit("results/retrieval_per_query.csv missing: run scripts/run_retrieval.py first "
                         "(results/ablations.md left unchanged)")
    full, abl, p = signal_row("profile")
    add("ranking", "Profile signal removed (turns, answerable)", full, abl, p, "NDCG@10", "Exp. 3")
    with_rec, base, p = signal_row("recency")
    add("ranking", "Recency signal added (turns, answerable)", base, with_rec, p, "NDCG@10", "Exp. 3")

    qa = sorted(RES.glob("qa_memory_per_question_t5_*.csv"))
    if qa:
        mem = pd.read_csv(qa[0])
        add("answers", "No memory at all", *paired(mem, "condition", TURNS, "No memory", "F1"), "F1", "Exp. 2")
        for what, other in (("Mixed index reduced to turns only", TURNS),
                            ("Mixed index reduced to facts only", "Same budget: fact hybrid"),
                            ("Summaries removed from the mixed index", "Same budget: turn+fact hybrid")):
            add("answers", what, *paired(mem, "condition", "Same budget: mixed hybrid", other, "F1"), "F1", "Exp. 4")
        add("answers", "Profile signal removed before reading (turns)",
            *paired(mem, "condition", "Same budget: turn hybrid + profile (CV on 1-4)", TURNS, "F1"), "F1", "Exp. 4")
    else:
        raise SystemExit("no results/qa_memory_per_question_t5_*.csv: run run_qa.py and run_qa_memory.py first "
                         "(results/ablations.md left unchanged)")

    df = pd.DataFrame(rows)
    df.index = range(1, len(df) + 1)
    df.to_csv(RES / "ablations.csv", index_label="#")
    md = ["# Ablations: one part removed or swapped at a time\n",
          "Ranking rows: LoCoMo evidence ranking (1,982 questions; signal rows on the 1,536 answerable ones, "
          "weights chosen by leave-one-conversation-out CV). Answer rows: Flan-T5-large answer F1, same word "
          "budget, 1,536 questions. p: paired permutation test, 10,000 sign flips.\n",
          df.to_markdown(), ""]
    (RES / "ablations.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
