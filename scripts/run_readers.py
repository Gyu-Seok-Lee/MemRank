"""Experiment 8: do the retrieval findings hold for other LLM readers?

The same questions are answered by several readers under the same five memory conditions:
  No memory | top-5 BM25 turns | top-5 hybrid (BM25 + MiniLM) turns |
  mixed memory (turns, facts, summaries) at the same word budget as the hybrid turns | gold evidence turns.
The prompts are the ones of experiments 2 and 4 (memrank/llm.py), decoding is greedy, and answers are
cached in results/qa_cache_<backend>_<model>.jsonl (shared with run_qa.py, so Flan-T5-large reuses its
answers). The question set is a stratified sample (by category, fixed seed) of the 1,536 questions of
experiment 2, the same sample for every reader.

  python scripts/run_readers.py --backend t5                                      # Flan-T5-large
  python scripts/run_readers.py --backend hf --model data/models/Llama-3.2-1B-Instruct --dtype bf16
  python scripts/run_readers.py --backend hf --model meta-llama/Llama-3.1-8B-Instruct  # on a GPU

Run scripts/run_retrieval.py and scripts/run_memory.py first; scripts/summarize_readers.py makes the table.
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

from memrank.data import load_locomo  # noqa: E402
from memrank.llm import MIXED_HEADER, TURN_HEADER, Backend  # noqa: E402
from memrank.memory import load_memories, pack  # noqa: E402
from memrank.metrics import exact_match, token_f1  # noqa: E402

RES = ROOT / "results"
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"
CONDITIONS = ["No memory", "Top-5 BM25", f"Top-5 {HYB}", "Same budget: mixed hybrid", "Oracle evidence"]


def sample_questions(qs: list, n: int, seed: int) -> list:
    """Stratified sample by category with a fixed seed (the procedure of run_qa.py --n)."""
    if not n or n >= len(qs):
        return qs
    rng, by = random.Random(seed), {}
    for q in qs:
        by.setdefault(q.category, []).append(q)
    out = []
    for _, lst in sorted(by.items()):
        k = max(1, round(n * len(lst) / len(qs)))
        out += rng.sample(lst, min(k, len(lst)))
    return out


def contexts(q, turn_unit, mem_unit, exp1, exp3) -> dict[str, tuple[list[str], str]]:
    """The memory lines and prompt header of each condition for one question."""
    turns = [turn_unit[(q.conv_id, u)] for u in exp1[q.qid][HYB][:5]]
    budget = sum(len(mem_unit[(q.conv_id, u.uid)].text.split()) for u in turns)
    mixed = pack([mem_unit[(q.conv_id, u)] for u in exp3[q.qid]["mixed hybrid"]], budget)
    return {"No memory": ([], TURN_HEADER),
            "Top-5 BM25": ([turn_unit[(q.conv_id, u)].render() for u in exp1[q.qid]["BM25"][:5]], TURN_HEADER),
            f"Top-5 {HYB}": ([u.render() for u in turns], TURN_HEADER),
            "Same budget: mixed hybrid": ([u.render() for u in mixed], MIXED_HEADER),
            "Oracle evidence": ([turn_unit[(q.conv_id, u)].render() for u in q.evidence], TURN_HEADER)}


def main(a: argparse.Namespace) -> None:
    convs, mems = load_locomo(), load_memories()
    turn_unit = {(c.conv_id, u.uid): u for c in convs for u in c.units}
    mem_unit = {(m.conv.conv_id, u.uid): u for m in mems for u in m.units}
    exp1 = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / "rankings_top20.jsonl").open()}
    exp3 = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / "memory_rankings_top20.jsonl").open()}
    qs = [q for c in convs for q in c.queries
          if q.category in (1, 2, 3, 4) and q.answer and q.evidence and q.qid in exp1 and q.qid in exp3]
    qs = sample_questions(qs, a.n, a.seed)

    if a.backend == "t5":
        name = "flan-t5-large"
    else:
        name = Path(a.model).name if a.model else a.model   # same cache name whether or not the folder exists yet
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", f"{a.backend}_{name}")
    cache_path = RES / f"qa_cache_{tag}.jsonl"
    cache = {}
    if cache_path.exists():
        for l in cache_path.open():
            r = json.loads(l)
            cache[(r["qid"], r["condition"])] = r["pred"]
    todo = [(q, c) for q in qs for c in CONDITIONS if (q.qid, c) not in cache]
    print(f"{len(qs)} questions x {len(CONDITIONS)} conditions, reader {name}: {len(todo)} answers to generate",
          flush=True)
    if a.check:   # used by run_all.sh to skip downloading a model whose answers are all cached
        sys.exit(1 if todo else 0)
    be = Backend(a.backend, a.model, dtype=a.dtype) if todo else None   # load the model only when needed
    with cache_path.open("a") as fout:
        t0 = time.time()
        for i, (q, c) in enumerate(todo):
            lines, header = contexts(q, turn_unit, mem_unit, exp1, exp3)[c]
            pred = be.answer(q.question, lines, header)
            cache[(q.qid, c)] = pred
            fout.write(json.dumps({"qid": q.qid, "condition": c, "pred": pred}) + "\n")
            fout.flush()
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  {i + 1}/{len(todo)}  {el / (i + 1):.2f} s/answer", flush=True)

    rows = [{"reader": name, "qid": q.qid, "category": q.category, "condition": c, "gold": q.answer,
             "pred": cache[(q.qid, c)], "F1": token_f1(cache[(q.qid, c)], q.answer),
             "EM": exact_match(cache[(q.qid, c)], q.answer)} for q in qs for c in CONDITIONS]
    out = RES / "readers"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"answers_{tag}.csv", index=False)
    print(df.groupby("condition", sort=False)[["F1", "EM"]].mean().round(4).to_markdown())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="t5", choices=["t5", "hf", "openai", "anthropic"])
    ap.add_argument("--model", default=None, help="local folder or model id (hf, openai, anthropic)")
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp16", "fp32"],
                    help="hf only; default fp16 on a GPU, fp32 on a CPU (bf16 is fast on CPUs with AMX)")
    ap.add_argument("--n", type=int, default=500, help="stratified sample of the 1,536 questions; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="exit 0 if every answer is cached, 1 if the model is needed")
    main(ap.parse_args())
