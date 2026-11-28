"""Experiment 4: which memory granularity helps the QA consumer most, at the same context size?

For each LoCoMo question (categories 1-4), the reader gets the same number of words of memory
as the top-5 hybrid turns of experiment 2 hold for that question, filled from:
  turns      (= experiment 2's "Top-5 Hybrid linear a=0.5 (BM25 + minilm)", reused from the cache)
  facts      extracted facts ranked by the hybrid
  summaries  session summaries ranked by the hybrid (the last one is cut to fit)
  mixed      all three kinds in one index
  turn+fact  ablation: the mixed index without session summaries
  turns + profile  turns re-ranked with the profile signal (weight chosen by leave-one-conversation-out
                   CV on categories 1-4 in run_memory.py)

Run scripts/run_retrieval.py, scripts/run_qa.py --backend t5 and scripts/run_memory.py first.
Generations share the cache of run_qa.py, so finished answers are never recomputed; with the shipped
cache the script only re-scores and needs neither torch nor the model.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.data import CATEGORY_NAMES  # noqa: E402
from memrank.llm import MIXED_HEADER, LazyBackend, reader_name  # noqa: E402
from memrank.memory import load_memories, pack  # noqa: E402
from memrank.metrics import paired_permutation_test, token_f1  # noqa: E402

RES = ROOT / "results"
TURN_REF = "Top-5 Hybrid linear a=0.5 (BM25 + minilm)"
EXP1_KEY = "Hybrid linear a=0.5 (BM25 + minilm)"


def main(a: argparse.Namespace) -> None:
    try:
        mems = load_memories()
    except FileNotFoundError:
        sys.exit("data missing: run `bash scripts/download_data.sh` first")
    unit = {(m.conv.conv_id, u.uid): u for m in mems for u in m.units}
    exp1 = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / "rankings_top20.jsonl").open()}
    exp3 = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / "memory_rankings_top20.jsonl").open()}
    qs = [q for m in mems for q in m.conv.queries
          if q.category in (1, 2, 3, 4) and q.answer and q.evidence and q.qid in exp3]

    be = LazyBackend(a.backend, a.model)   # the model is loaded only if an answer is not cached
    name = reader_name(a.backend, a.model)
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", f"{a.backend}_{name}")
    cache_path = RES / f"qa_cache_{tag}.jsonl"
    cache = {}
    if cache_path.exists():
        for l in cache_path.open():
            r = json.loads(l)
            cache[(r["qid"], r["condition"])] = r["pred"]
    for ref in ("No memory", TURN_REF, "Oracle evidence"):
        miss = sum((q.qid, ref) not in cache for q in qs)
        if miss:
            sys.exit(f"{miss} answers for '{ref}' missing: run scripts/run_qa.py --backend {a.backend} first")
    new = {f"Same budget: {k}": k for k in a.rankers}
    missing = sum((q.qid, c) not in cache for q in qs for c in new)
    print(f"{missing} answers to generate ({len(qs) * len(new) - missing} cached in {cache_path.name})")
    if a.check:   # used by run_all.sh to skip downloading Flan-T5 when every answer is cached
        sys.exit(1 if missing else 0)
    print(f"{len(qs)} questions; new conditions: {list(new)}")
    fout = cache_path.open("a")

    rows, t0 = [], time.time()
    for i, q in enumerate(qs):
        turns = [unit[(q.conv_id, u)] for u in exp1[q.qid][EXP1_KEY][:5]]
        budget = sum(len(u.text.split()) for u in turns)
        ctx = {"No memory": [], TURN_REF: turns,
               "Oracle evidence": [unit[(q.conv_id, u)] for u in q.evidence]}
        for cname, key in new.items():
            ctx[cname] = pack([unit[(q.conv_id, u)] for u in exp3[q.qid][key]], budget)
        todo = [c for c in new if (q.qid, c) not in cache]
        for c in todo:
            pred = be.answer(q.question, [u.render() for u in ctx[c]], MIXED_HEADER)
            cache[(q.qid, c)] = pred
            fout.write(json.dumps({"qid": q.qid, "condition": c, "pred": pred}) + "\n")
        fout.flush()
        ev = set(q.evidence)
        for cname, units in ctx.items():
            covered = set().union(*[u.sources for u in units]) if units else set()
            rows.append({"qid": q.qid, "category": q.category, "condition": cname,
                         "F1": token_f1(cache[(q.qid, cname)], q.answer),
                         "words": sum(len(u.text.split()) for u in units),
                         "evidence_covered": len(covered & ev) / len(ev)})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(qs)} questions, {time.time() - t0:.0f}s", flush=True)
    fout.close()

    df = pd.DataFrame(rows)
    base = df[df.condition == "No memory"].set_index("qid")["F1"]
    df["utility"] = df.F1 - df.qid.map(base)
    df.to_csv(RES / f"qa_memory_per_question_{tag}.csv", index=False)
    order = ["No memory", TURN_REF, *new, "Oracle evidence"]
    summ = (df.groupby("condition").agg(F1=("F1", "mean"), utility=("utility", "mean"),
                                        helped=("utility", lambda u: (u > 0).mean()),
                                        hurt=("utility", lambda u: (u < 0).mean()),
                                        words=("words", "mean"),
                                        evidence_covered=("evidence_covered", "mean"))
            .loc[order].round(4))
    cat = (df.pivot_table(index="condition", columns="category", values="F1", aggfunc="mean")
           .loc[order].rename(columns=lambda c: f"{c} {CATEGORY_NAMES[c]}").round(4))
    b = df[df.condition == TURN_REF].set_index("qid").F1
    sig = []
    for c in order:
        if c == TURN_REF:
            continue
        o = df[df.condition == c].set_index("qid").F1.loc[b.index]
        sig.append({"condition": c, "mean F1 diff vs turns": round(float((o - b).mean()), 4),
                    "p": paired_permutation_test(o.values, b.values)})
    sig = pd.DataFrame(sig).set_index("condition")
    md = [f"# Memory granularity for the QA consumer ({name}, {len(qs)} questions)\n",
          "Every retrieved condition gets the same number of words per question as the top-5 "
          "hybrid turns. `evidence_covered` counts an evidence turn as covered when a unit built "
          "from it is in the context; a summary covers every turn of its session, so its value "
          "is an upper bound.\n",
          "## Answer F1\n", summ.to_markdown(), "", "## F1 by question category\n", cat.to_markdown(), "",
          "## Paired permutation tests on F1 vs. top-5 hybrid turns (10,000 sign flips)\n",
          sig.to_markdown(), ""]
    (RES / f"qa_memory_summary_{tag}.md").write_text("\n".join(md))
    summ.to_csv(RES / f"qa_memory_summary_{tag}.csv")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="t5", choices=["hf", "t5", "openai", "anthropic", "dummy"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--rankers", nargs="+",
                    default=["fact hybrid", "summary hybrid", "mixed hybrid", "turn+fact hybrid",
                             "turn hybrid + profile (CV on 1-4)"],
                    help="keys of results/memory_rankings_top20.jsonl")
    ap.add_argument("--check", action="store_true", help="exit 0 if every answer is cached, 1 if the model is needed")
    main(ap.parse_args())
