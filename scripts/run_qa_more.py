"""Experiment 5b: does better memory retrieval give better answers on LongMemEval and PerLTQA?

Same reader and scoring as experiment 2 (Flan-T5-large, greedy, token F1), with four contexts per
question, all cut to the same word budget (default 250 words):
  No memory   the question alone
  BM25        top-ranked units from BM25
  Hybrid      top-ranked units from the BM25 + MiniLM linear hybrid (the MemRank default)
  Oracle      the units the dataset labels as evidence
Units are turns for LongMemEval and memory items for PerLTQA, ranked by run_more_datasets.py.

Questions: all LongMemEval questions with turn labels; a fixed random sample of PerLTQA questions
(seed 0, default 500), because 8,588 questions x 4 contexts would take about 10 hours on our CPU.
Answers are cached in results/qa_more_cache_<backend>.jsonl with the seconds each took.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.corpora import load_longmemeval, load_perltqa  # noqa: E402
from memrank.llm import SYSTEM_PERSONAL, Backend  # noqa: E402
from memrank.memory import MemoryUnit, pack  # noqa: E402
from memrank.metrics import paired_permutation_test, token_f1  # noqa: E402

RES = ROOT / "results"
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"
CONDITIONS = ["No memory", "BM25", "Hybrid", "Oracle"]
HEADER = {"longmemeval": "Memories (each line is one past chat message, with its date):",
          "perltqa": "Memories (each line is one memory about the person: a [profile] entry, a "
                     "[relationship], an [event] or a [dialogue]):"}


def render(u: MemoryUnit, ds: str) -> str:
    if ds == "longmemeval":
        return f"({u.date}) {u.text}"
    return f"[{u.kind}] {u.text}"


def questions(ds: str, n: int | None):
    corpora = load_longmemeval() if ds == "longmemeval" else load_perltqa()
    g = "turn" if ds == "longmemeval" else "item"
    rk = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / f"{ds}_rankings_top20.jsonl").open()}
    items = []
    for c in corpora:
        by_id = {u.uid: u for u in c.units if u.text}
        for q in c.queries:
            if q.qid in rk and q.answer and q.rel.get(g):
                gold = sorted((by_id[x] for x in q.rel[g] if x in by_id), key=lambda u: (u.session, u.uid))
                items.append((q, by_id, rk[q.qid], gold))
    if n and n < len(items):
        items = random.Random(0).sample(items, n)
    return g, items


def main(a: argparse.Namespace) -> None:
    be = Backend(a.backend, a.model)
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", f"{a.backend}_{be.model_name}")
    cache_path = RES / f"qa_more_cache_{tag}.jsonl"
    cache = {}
    if cache_path.exists():
        for l in cache_path.open():
            r = json.loads(l)
            cache[(r["dataset"], r["qid"], r["condition"])] = r
    fout = cache_path.open("a")
    md = [f"# Answer quality on LongMemEval and PerLTQA ({be.model_name}, {a.budget}-word memory budget)\n"]
    for ds in a.datasets:
        g, items = questions(ds, a.n_longmemeval if ds == "longmemeval" else a.n_perltqa)
        print(f"[{ds}] {len(items)} questions", flush=True)
        rows, t0 = [], time.time()
        for i, (q, by_id, rk, gold) in enumerate(items):
            ctx = {"No memory": [],
                   "BM25": pack([by_id[u] for u in rk[f"{g} BM25"]], a.budget),
                   "Hybrid": pack([by_id[u] for u in rk[f"{g} {HYB}"]], a.budget),
                   "Oracle": pack(gold, a.budget)}
            for c in CONDITIONS:
                key = (ds, q.qid, c)
                if key not in cache:
                    s = time.time()
                    pred = be.answer(q.question, [render(u, ds) for u in ctx[c]], HEADER[ds], SYSTEM_PERSONAL)
                    cache[key] = {"dataset": ds, "qid": q.qid, "condition": c, "pred": pred,
                                  "sec": round(time.time() - s, 3)}
                    fout.write(json.dumps(cache[key]) + "\n")
                rel = q.rel[g]
                rows.append({"qid": q.qid, "category": q.category, "condition": c,
                             "F1": token_f1(cache[key]["pred"], q.answer), "sec": cache[key].get("sec"),
                             "words": sum(len(u.text.split()) for u in ctx[c]),
                             "evidence_in_context": float(any(u.uid in rel for u in ctx[c]))})
            fout.flush()
            if (i + 1) % 50 == 0:
                print(f"  [{ds}] {i + 1}/{len(items)}, {time.time() - t0:.0f}s", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(RES / f"qa_more_per_question_{ds}_{tag}.csv", index=False)
        summ = (df.groupby("condition").agg(F1=("F1", "mean"), words=("words", "mean"),
                                            evidence_in_context=("evidence_in_context", "mean"),
                                            sec_per_answer=("sec", "mean"))
                .loc[CONDITIONS].round(4))
        cat = df.pivot_table(index="condition", columns="category", values="F1", aggfunc="mean").loc[CONDITIONS].round(4)
        f1 = df.pivot(index="qid", columns="condition", values="F1")
        tests = pd.DataFrame([
            {"comparison": f"{x} vs. {y}", "mean F1 diff": round(float((f1[x] - f1[y]).mean()), 4),
             "p": paired_permutation_test(f1[x].values, f1[y].values)}
            for x, y in (("BM25", "No memory"), ("Hybrid", "No memory"), ("Hybrid", "BM25"), ("Oracle", "Hybrid"))
        ]).set_index("comparison")
        n_cat = df[df.condition == "No memory"].category.value_counts().to_dict()
        md += [f"## {ds} ({len(items)} questions)\n", summ.to_markdown(), "",
               "F1 by question category (questions: " + ", ".join(f"{k} {v}" for k, v in sorted(n_cat.items())) + ")\n",
               cat.to_markdown(), "", "Paired permutation tests (10,000 sign flips)\n", tests.to_markdown(), ""]
        summ.to_csv(RES / f"qa_more_summary_{ds}_{tag}.csv")
    fout.close()
    (RES / f"qa_more_summary_{tag}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="t5", choices=["hf", "t5", "openai", "anthropic", "dummy"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--datasets", nargs="+", default=["perltqa", "longmemeval"])
    ap.add_argument("--budget", type=int, default=250, help="words of memory per context")
    ap.add_argument("--n-perltqa", type=int, default=500)
    ap.add_argument("--n-longmemeval", type=int, default=None, help="default: all questions")
    main(ap.parse_args())
