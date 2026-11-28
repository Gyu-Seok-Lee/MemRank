"""Experiment 2: does better memory retrieval help a downstream QA "consumer"?

For each LoCoMo question (categories 1-4, which have gold answers), an LLM answers
  * with no memory,
  * with the top-k turns from each retriever (from results/rankings_top20.jsonl),
  * with the gold evidence turns (oracle upper bound).
We score answers with token F1 (as in the LoCoMo paper) and define the
per-question utility of a memory set as F1(with memory) - F1(no memory).

Run scripts/run_retrieval.py first. Example:
  python scripts/run_qa.py --backend t5            # Flan-T5-large, the four rankers of experiment 2
  python scripts/run_qa.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --n 300
  python scripts/run_qa.py --backend openai --model gpt-4o-mini            # all questions
Generations are cached in results/qa_cache_<backend>_<model>.jsonl so runs resume; when every answer
is cached (as shipped for Flan-T5 with the default --methods), the script only re-scores them and needs
neither torch nor the model. Other --methods (any ranker in rankings_top20.jsonl) generate new answers.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.data import CATEGORY_NAMES, load_locomo  # noqa: E402
from memrank.llm import LazyBackend, reader_name  # noqa: E402
from memrank.metrics import paired_permutation_test, token_f1  # noqa: E402

RES = ROOT / "results"
# The four rankers of experiment 2 (the same list run_all.sh passes); every answer for them is cached.
DEFAULT_METHODS = ["BM25", "BM25 + RM3", "Dense (minilm)", "Hybrid linear a=0.5 (BM25 + minilm)"]


def main(a: argparse.Namespace) -> None:
    try:
        convs = load_locomo()
    except FileNotFoundError:
        sys.exit("data missing: run `bash scripts/download_data.sh` first")
    unit = {(c.conv_id, u.uid): u for c in convs for u in c.units}
    rk_path = RES / "rankings_top20.jsonl"
    if not rk_path.exists():
        sys.exit("results/rankings_top20.jsonl missing: run scripts/run_retrieval.py first")
    rankings = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in rk_path.open()}
    available = next(iter(rankings.values())).keys()
    methods = a.methods or DEFAULT_METHODS
    missing = [m for m in methods if m not in available]
    if missing:
        sys.exit(f"methods not in rankings file: {missing}. Available: {list(available)}")

    qs = [q for c in convs for q in c.queries
          if q.category in (1, 2, 3, 4) and q.answer and q.evidence and q.qid in rankings]
    if a.n and a.n < len(qs):  # stratified sample by category, fixed seed
        rng = random.Random(a.seed)
        by = {}
        for q in qs:
            by.setdefault(q.category, []).append(q)
        sample = []
        for cat, lst in sorted(by.items()):
            k = max(1, round(a.n * len(lst) / len(qs)))
            sample += rng.sample(lst, min(k, len(lst)))
        qs = sample
    print(f"{len(qs)} questions x {len(methods) + 2} conditions, backend={a.backend}")

    be = LazyBackend(a.backend, a.model)   # the model is loaded only if an answer is not cached
    name = reader_name(a.backend, a.model)
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", f"{a.backend}_{name}")
    cache_path = RES / f"qa_cache_{tag}.jsonl"
    cache = {}
    if cache_path.exists():
        for l in cache_path.open():
            r = json.loads(l)
            cache[(r["qid"], r["condition"])] = r["pred"]
    names = ["No memory", *[f"Top-{a.k} {m}" for m in methods], "Oracle evidence"]
    missing = sum((q.qid, c) not in cache for q in qs for c in names)
    print(f"{missing} answers to generate ({len(qs) * len(names) - missing} cached in {cache_path.name})")
    if a.check:   # used by run_all.sh to skip downloading Flan-T5 when every answer is cached
        sys.exit(1 if missing else 0)
    fout = cache_path.open("a")

    rows = []
    t0 = time.time()
    for i, q in enumerate(qs):
        conds = {"No memory": []}
        for m in methods:
            conds[f"Top-{a.k} {m}"] = rankings[q.qid][m][: a.k]
        conds["Oracle evidence"] = q.evidence
        todo = [c for c in conds if (q.qid, c) not in cache]
        if todo:
            preds = be.answer_batch([(q.question, [unit[(q.conv_id, u)].render() for u in conds[c]])
                                     for c in todo])
            for c, pred in zip(todo, preds):
                cache[(q.qid, c)] = pred
                fout.write(json.dumps({"qid": q.qid, "condition": c, "pred": pred}) + "\n")
            fout.flush()
        for cname, uids in conds.items():
            key = (q.qid, cname)
            hit = len(set(uids) & set(q.evidence)) / len(q.evidence) if uids else 0.0
            rows.append({"qid": q.qid, "category": q.category, "condition": cname,
                         "pred": cache[key], "gold": q.answer, "F1": token_f1(cache[key], q.answer),
                         "evidence_recall_in_context": hit,
                         "n_evidence": len(q.evidence)})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(qs)} questions, {time.time() - t0:.0f}s", flush=True)
    fout.close()

    df = pd.DataFrame(rows)
    base = df[df.condition == "No memory"].set_index("qid")["F1"]
    df["utility"] = df["F1"] - df["qid"].map(base)
    df.to_csv(RES / f"qa_per_question_{tag}.csv", index=False)

    order = list(dict.fromkeys(df.condition))
    summ = df.groupby("condition").agg(F1=("F1", "mean"), utility=("utility", "mean"),
                                       evidence_recall=("evidence_recall_in_context", "mean"),
                                       helped=("utility", lambda u: (u > 0).mean()),
                                       hurt=("utility", lambda u: (u < 0).mean())).loc[order].round(4)
    cat = (df.pivot_table(index="condition", columns="category", values="F1", aggfunc="mean")
           .loc[order].rename(columns=lambda c: f"{c} {CATEGORY_NAMES[c]}").round(4))

    # Is retrieval relevance the same thing as utility? Compare utility when the
    # retrieved context contains evidence vs. when it does not (retrieved conditions only).
    ret = df[df.condition.str.startswith("Top-")]
    ret = ret.assign(has_evidence=ret.evidence_recall_in_context > 0)
    rel_util = (ret.groupby(["condition", "has_evidence"])["utility"].agg(["mean", "count"])
                .round(4))
    corr = ret.groupby("condition").apply(
        lambda g: np.corrcoef(g.evidence_recall_in_context, g.utility)[0, 1]
        if g.evidence_recall_in_context.std() > 0 and g.utility.std() > 0 else float("nan"),
        include_groups=False).round(4)

    # Does having ALL evidence matter more than having SOME? (multi-evidence questions)
    multi = ret[ret.n_evidence >= 2].assign(coverage=lambda x: pd.cut(
        x.evidence_recall_in_context, [-0.01, 0.0, 0.999, 1.0], labels=["none", "partial", "all"]))
    cov = (multi.groupby("coverage", observed=True)
           .agg(F1=("F1", "mean"), utility=("utility", "mean"), count=("F1", "size")).round(4))

    # Which retrieval measure predicts answer quality on multi-evidence questions:
    # the fraction of evidence in context (recall) or having all of it (all-evidence)?
    pred = []
    for cname, g in multi.groupby("condition"):
        allin = (g.evidence_recall_in_context >= 0.999).astype(float)
        r = lambda x: np.corrcoef(x, g.F1)[0, 1] if x.std() > 0 and g.F1.std() > 0 else float("nan")  # noqa: E731
        pred.append({"condition": cname, "questions": len(g),
                     "r(F1, recall in context)": r(g.evidence_recall_in_context),
                     "r(F1, all evidence in context)": r(allin)})
    pred = pd.DataFrame(pred).set_index("condition").round(4)
    oracle_multi = df[(df.condition == "Oracle evidence") & (df.n_evidence >= 2)].F1.mean()

    # Paired permutation tests on F1 against top-k BM25 (same questions)
    ref = f"Top-{a.k} BM25"
    sig = []
    if ref in order:
        b = df[df.condition == ref].set_index("qid").F1
        for c in order:
            if c == ref:
                continue
            o = df[df.condition == c].set_index("qid").F1.loc[b.index]
            sig.append({"condition": c, "mean F1 diff vs " + ref: round(float((o - b).mean()), 4),
                        "p": paired_permutation_test(o.values, b.values)})
    sig = pd.DataFrame(sig).set_index("condition") if sig else pd.DataFrame()

    md = [f"# QA consumer experiment ({name}, {len(qs)} questions, top-{a.k})\n",
          "## Answer F1 and utility vs. no memory\n", summ.to_markdown(), "",
          "## F1 by question category\n", cat.to_markdown(), "",
          "## Utility when the retrieved context does / does not contain gold evidence\n",
          rel_util.to_markdown(), "",
          "## Pearson correlation between evidence recall in context and utility\n",
          corr.to_frame("r").to_markdown(), "",
          "## Multi-evidence questions: answer F1 by evidence coverage of the retrieved context\n",
          cov.to_markdown(), "",
          f"Oracle evidence on the same multi-evidence questions: F1 {oracle_multi:.4f}.\n",
          "## Multi-evidence questions: which retrieval measure tracks answer F1\n",
          pred.to_markdown(), "",
          "## Paired permutation tests on answer F1 (10,000 sign flips)\n",
          sig.to_markdown() if len(sig) else "(no BM25 condition)", ""]
    (RES / f"qa_summary_{tag}.md").write_text("\n".join(md))
    summ.to_csv(RES / f"qa_summary_{tag}.csv")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="t5", choices=["hf", "t5", "openai", "anthropic", "dummy"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--methods", nargs="*", default=None,
                    help="retrievers to test (names as in retrieval_main.md); default: the four of experiment 2")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n", type=int, default=0, help="stratified sample size; 0 = all 1,536 questions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="exit 0 if every answer is cached, 1 if the model is needed")
    main(ap.parse_args())
