"""LLM-judge accuracy for the answers of experiment 8 (a second answer score next to token F1 and EM).

Token F1 and exact match punish correct answers worded differently from the gold answer: "in May 2023"
or "the summer of 2023" for a gold "May 2023" or "summer 2023" gets F1 0.8 and EM 0. A judge model reads
the question, the gold answer and the predicted answer and says whether the prediction is correct. To keep it cheap and
deterministic on a CPU, the judge does not generate text: it reads one forward pass and compares the
probability of " Yes" against " No" for the next token.

Judge: Llama-3.2-3B-Instruct (local, bf16), the largest model that fits this machine. Limits: a 3B judge
is far weaker than the GPT-4-class judges used in papers, and it is also one of the readers, so it may
favor its own wording. The prompt carries four one-line examples (date format, name order, a missing
name, "I don't know"), chosen on made-up answers before any reader output was judged.

Version 2 (the one reported). The first version accepted 44 of 100 randomly drawn answers (the development
set in results/readers/judge_audit.csv) when 27 were labeled correct, mostly answers such as "I don't have
that information" or a wrong item from the right category; many of its P(Yes) were exactly 0.5 because the Yes and No logits rounded to the same
bf16 value. Version 2 adds one rule to the prompt (an answer saying the information is not known is No),
computes the two logits in fp32, gives left-padded rows their true positions, and counts an answer as
correct only when P(Yes) > 0.5. Its cache is a new file, so the two versions never mix.

The script reports two sanity checks (the gold answer judged against itself, and "I don't know" as the
prediction) and the agreement with exact match. scripts/audit_judge.py compares the judge, EM and F1 with
the blind labels: the held-out set (results/readers/judge_audit_heldout.csv, drawn after v2 was frozen) and
the development set used to design v2. The v1 judgments are kept in judge_cache_<judge>_v1.jsonl for that check.

  python scripts/judge_answers.py                     # judges every results/readers/answers_*.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results" / "readers"

PROMPT = ("You are grading a short answer to a question about a long conversation.\n"
          "Mark it correct if it gives the same facts as the gold answer. Wording, word order, date format "
          "and extra detail do not matter; a wrong, different or missing fact does. An answer that says the "
          "information is not known or not given is No.\n"
          "Examples: gold \"7 May 2023\", predicted \"May 7, 2023\": Yes. gold \"Kyle and Sara\", "
          "predicted \"Sara and Kyle\": Yes. gold \"Kyle and Sara\", predicted \"Kyle\": No. "
          "gold \"painting\", predicted \"I don't know\": No.\n\n"
          "Question: {q}\nGold answer: {gold}\nPredicted answer: {pred}\n\n"
          "Is the predicted answer correct? Reply with Yes or No.")


class Judge:
    """P(Yes) from one forward pass of a local chat model."""
    def __init__(self, path: str, dtype: str = "bf16"):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.tok = AutoTokenizer.from_pretrained(path)
        dt = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype]
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.lm = AutoModelForCausalLM.from_pretrained(path, dtype=dt).to(self.dev).eval()
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]
        self.tok.padding_side = "left"  # so the last position is the next token for every row
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def p_yes(self, items: list[tuple[str, str, str]]) -> list[float]:
        """P(Yes) for a batch of (question, gold, prediction), left-padded into one forward pass."""
        texts = [self.tok.apply_chat_template(
                     [{"role": "user", "content": PROMPT.format(q=q, gold=g, pred=p or "(empty)")}],
                     add_generation_prompt=True, tokenize=False, date_string="26 Jul 2024")
                 for q, g, p in items]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
        # Positions count real tokens only, so a left-padded row is scored as if it were alone.
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with self.torch.no_grad():
            h = self.lm.model(**enc, position_ids=pos).last_hidden_state[:, -1].float()
            # Yes/No logits in fp32: in bf16 they often round to the same value (P(Yes) exactly 0.5).
            w = self.lm.lm_head.weight[[self.yes, self.no]].float()
        return (h @ w.T).softmax(1)[:, 0].tolist()


def main(a: argparse.Namespace) -> None:
    from memrank.data import load_locomo
    questions = {q.qid: q.question for c in load_locomo() for q in c.queries}
    cache_path = RES / f"judge_cache_{Path(a.judge).name}_v2.jsonl"  # v2: prompt with the abstention rule
    cache = {}
    if cache_path.exists():
        for l in cache_path.open():
            r = json.loads(l)
            cache[(r["qid"], r["gold"], r["pred"])] = r["p_yes"]
    files = sorted(RES.glob("answers_*.csv"))
    dfs = [pd.read_csv(f, keep_default_na=False) for f in files]
    items = {(r.qid, r.gold, r.pred) for d in dfs for r in d.itertuples()}
    golds = {(r.qid, r.gold) for d in dfs for r in d.itertuples()}
    checks = {(qid, g, g) for qid, g in golds} | {(qid, g, "I don't know") for qid, g in golds}
    todo = sorted((items | checks) - set(cache))
    print(f"{len(files)} readers, {len(items)} distinct answers, {len(todo)} to judge", flush=True)
    if a.check:   # used by run_all.sh to skip downloading the judge when every judgment is cached
        sys.exit(1 if todo else 0)
    if todo:
        j = Judge(a.judge, a.dtype)
        with cache_path.open("a") as f:
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                for (qid, g, p), py in zip(chunk, j.p_yes([(questions[qid], g, p) for qid, g, p in chunk])):
                    cache[(qid, g, p)] = py
                    f.write(json.dumps({"qid": qid, "gold": g, "pred": p, "p_yes": py}) + "\n")
                f.flush()
                if (i // a.batch + 1) % 25 == 0:
                    print(f"  {i + len(chunk)}/{len(todo)}", flush=True)
    for f, d in zip(files, dfs):
        d["judge"] = [float(cache[(r.qid, r.gold, r.pred)] > 0.5) for r in d.itertuples()]
        d.to_csv(f, index=False)
    gold_ok = sum(cache[(q, g, g)] > 0.5 for q, g in golds) / len(golds)
    idk_ok = sum(cache[(q, g, "I don't know")] > 0.5 for q, g in golds) / len(golds)
    allr = pd.concat(dfs)
    agree = ((allr.judge == 1) == (allr.EM == 1)).mean()
    em_yes = allr[allr.EM == 1].judge.mean()
    j_rate, em_rate = allr.judge.mean(), (allr.EM == 1).mean()
    md = ["# LLM-judge sanity checks\n",
          f"Judge: {Path(a.judge).name}, P(Yes) > 0.5 counts as correct; {len(golds)} questions.\n",
          f"- Gold answer judged against itself: accepted for {gold_ok:.1%} of questions.",
          f"- \"I don't know\" as the prediction: accepted for {idk_ok:.1%} of questions.",
          f"- Exact-match answers accepted by the judge: {em_yes:.1%}.",
          f"- Over all {len(allr):,} answers the judge accepts {j_rate:.1%} and exact match {em_rate:.1%}; they agree on "
          f"{agree:.1%}. The judge is meant to accept more than EM (correct answers worded differently); how many of "
          "its extra acceptances are right is measured in judge_audit.md.", ""]
    (RES / "judge_checks.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", default=str(ROOT / "data" / "models" / "Llama-3.2-3B-Instruct"))
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--batch", type=int, default=8, help="answers judged per forward pass")
    ap.add_argument("--check", action="store_true", help="exit 0 if every judgment is cached, 1 if the model is needed")
    main(ap.parse_args())
