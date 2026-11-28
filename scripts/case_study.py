"""Case study: concrete questions where MemRank's choices help and where they fail.

Every case is picked by a fixed rule from the saved results (no hand-picking), so a rerun gives the
same cases. For each one we print the question, the gold answer and evidence, the top-5 memories
each ranker returned (* marks evidence), and the reader's answers.

  A  LoCoMo: the hybrid finds the evidence that BM25 misses (BM25 answer F1 0, hybrid F1 1)
  B  LoCoMo: mixed memory answers a question that turns alone cannot (turns F1 0, mixed F1 1)
  C  LoCoMo: the profile signal fails on an adversarial question that names the wrong person
  D  LongMemEval: the hybrid misses the evidence (none in its top 10) though the oracle answers
  E  LongMemEval: the hybrid ranks the evidence into its top 5 and answers where BM25 does not
Among the questions that fit a rule we take the one with the shortest question text.
Writes results/case_study.md. Needs the outputs of run_retrieval.py, run_qa.py, run_memory.py,
run_qa_memory.py, run_more_datasets.py and run_qa_more.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.corpora import load_longmemeval  # noqa: E402
from memrank.data import CATEGORY_NAMES  # noqa: E402
from memrank.memory import load_memories, profile_signal  # noqa: E402
from memrank.metrics import token_f1  # noqa: E402

RES = ROOT / "results"
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"
T5 = "t5_flan-t5-large"


def jl(path: Path) -> dict:
    return {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in path.open()}


def short(t: str, n: int = 150) -> str:
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " ..."


def block(title, q, answer, evidence, lists, answers, note) -> list[str]:
    out = [f"## {title}\n", f"**Question:** {q}  ", f"**Gold answer:** {answer}\n", "**Evidence:**\n"]
    out += [f"- `{uid}` {short(t, 220)}" for uid, t in evidence]
    for name, items in lists:
        out += ["", f"**Top 5, {name}** (* = evidence):\n"]
        out += [f"{i}. {'*' if ev else ' '} `{uid}` {short(t)}" for i, (uid, t, ev) in enumerate(items, 1)]
    if answers:
        out += ["", "**Reader answers (token F1):** " + "; ".join(f"{k}: \"{v}\" ({f:.2f})" for k, v, f in answers)]
    return out + ["", f"**What it shows:** {note}", ""]


def locomo_cases() -> list[str]:
    mems = load_memories()
    unit = {(m.conv.conv_id, u.uid): u for m in mems for u in m.units}
    spk = {m.conv.conv_id: m.speakers for m in mems}
    turns_of = {m.conv.conv_id: m.of("turn") for m in mems}
    qs = {q.qid: q for m in mems for q in m.conv.queries}
    r1, r3 = jl(RES / "rankings_top20.jsonl"), jl(RES / "memory_rankings_top20.jsonl")
    cache = {}
    for l in (RES / f"qa_cache_{T5}.jsonl").open():
        r = json.loads(l)
        cache[(r["qid"], r["condition"])] = r["pred"]

    def top(qid, ids, evs):
        q = qs[qid]
        return [(u, unit[(q.conv_id, u)].text, bool(unit[(q.conv_id, u)].sources & evs)) for u in ids[:5]]

    def f1(qid, cond):
        return token_f1(cache.get((qid, cond), ""), qs[qid].answer)

    out = []
    # A: hybrid beats BM25
    cand = []
    for qid, q in qs.items():
        if q.category not in (1, 2, 3, 4) or len(q.evidence) != 1 or qid not in r1:
            continue
        ev = set(q.evidence)
        if ev & set(r1[qid]["BM25"][:5]) or not ev & set(r1[qid][HYB][:5]):
            continue
        if f1(qid, "Top-5 BM25") == 0 and f1(qid, f"Top-5 {HYB}") == 1:
            cand.append(qid)
    qid = min(cand, key=lambda x: len(qs[x].question))
    q, ev = qs[qid], set(qs[qid].evidence)
    out += block(f"A. LoCoMo `{qid}` ({CATEGORY_NAMES[q.category]}): the hybrid finds what BM25 misses",
                 q.question, q.answer, [(e, unit[(q.conv_id, e)].text) for e in q.evidence],
                 [("BM25", top(qid, r1[qid]["BM25"], ev)), ("hybrid (BM25 + MiniLM)", top(qid, r1[qid][HYB], ev))],
                 [(k, cache[(qid, c)], f1(qid, c)) for k, c in (("BM25 top 5", "Top-5 BM25"), ("hybrid top 5", f"Top-5 {HYB}"))],
                 f"{len(cand)} answerable single-evidence questions fit this rule. The evidence turn shares "
                 "few words with the question, so BM25 ranks it low; MiniLM matches its meaning and the "
                 "linear fusion lifts it into the top 5.")
    # B: mixed beats turns
    cand = []
    for qid, q in qs.items():
        if q.category not in (1, 2, 3, 4) or qid not in r3:
            continue
        if f1(qid, f"Top-5 {HYB}") == 0 and f1(qid, "Same budget: mixed hybrid") == 1:
            if any(u.startswith("F") and unit[(q.conv_id, u)].sources & set(q.evidence)
                   for u in r3[qid]["mixed hybrid"][:3]):
                cand.append(qid)
    qid = min(cand, key=lambda x: len(qs[x].question))
    q, ev = qs[qid], set(qs[qid].evidence)
    out += block(f"B. LoCoMo `{qid}` ({CATEGORY_NAMES[q.category]}): an extracted fact answers what turns cannot",
                 q.question, q.answer, [(e, unit[(q.conv_id, e)].text) for e in q.evidence],
                 [("turns (hybrid)", top(qid, r1[qid][HYB], ev)), ("mixed memory (hybrid)", top(qid, r3[qid]["mixed hybrid"], ev))],
                 [(k, cache[(qid, c)], f1(qid, c)) for k, c in
                  (("turns", f"Top-5 {HYB}"), ("mixed, same word budget", "Same budget: mixed hybrid"))],
                 f"{len(cand)} answerable questions fit this rule. A fact restates the evidence in one "
                 "self-contained sentence with the person's name, so it ranks high and leaves room in the "
                 "word budget for more evidence.")
    # C: profile signal fails on an adversarial question
    cand = []
    for qid, q in qs.items():
        if q.category != 5 or qid not in r3 or not q.evidence:
            continue
        named = [s for s in spk[q.conv_id] if s.lower() in q.question.lower()]
        owners = {unit[(q.conv_id, e)].owner for e in q.evidence if (q.conv_id, e) in unit}
        if len(named) != 1 or named[0] in owners:
            continue
        base, prof = r3[qid]["turn hybrid"], r3[qid]["turn hybrid + profile (CV on 1-4)"]
        hit_b = [i for i, u in enumerate(base) if u in q.evidence]
        hit_p = [i for i, u in enumerate(prof) if u in q.evidence]
        if hit_b and hit_b[0] < 5 and (not hit_p or hit_p[0] >= 5):
            cand.append(qid)
    qid = min(cand, key=lambda x: len(qs[x].question))
    q, ev = qs[qid], set(qs[qid].evidence)
    sig = profile_signal(turns_of[q.conv_id], q.question, spk[q.conv_id])
    out += block(f"C. LoCoMo `{qid}` (adversarial): the profile signal boosts the wrong person",
                 q.question, q.answer or "(adversarial: the event happened to the other speaker)",
                 [(e, unit[(q.conv_id, e)].text) for e in q.evidence],
                 [("turns (hybrid)", top(qid, r3[qid]["turn hybrid"], ev)),
                  ("turns (hybrid + profile signal)", top(qid, r3[qid]["turn hybrid + profile (CV on 1-4)"], ev))],
                 [],
                 f"{len(cand)} adversarial questions fit this rule. The question names one speaker, so the "
                 f"signal adds a bonus to that speaker's {int(sig.sum())} turns, but the evidence was said by "
                 "the other speaker and drops out of the top 5.")
    return out


def lme_cases() -> list[str]:
    qa = RES / f"qa_more_cache_{T5}.jsonl"
    if not (RES / "longmemeval_rankings_top20.jsonl").exists() or not qa.exists():
        return []
    cache = {}
    for l in qa.open():
        r = json.loads(l)
        if r["dataset"] == "longmemeval":
            cache[(r["qid"], r["condition"])] = r["pred"]
    if not cache:
        return []
    rk = jl(RES / "longmemeval_rankings_top20.jsonl")
    corp = {c.user: c for c in load_longmemeval()}
    out = []

    def items(c, ids, rel):
        by = {u.uid: u for u in c.units}
        return [(u, f"({by[u].date}) {by[u].text}", u in rel) for u in ids[:5]]

    def f1(qid, cond):
        return token_f1(cache.get((qid, cond), ""), corp[qid].queries[0].answer)

    rules = [
        ("D", "the hybrid misses the evidence",
         lambda qid, rel: not set(rk[qid][f"turn {HYB}"][:10]) & rel and f1(qid, "Hybrid") == 0 and f1(qid, "Oracle") >= 0.8,
         "None of the evidence messages reaches the hybrid's top 10. The question uses different words "
         "from the evidence and a 50-session history holds many similar messages, so near misses fill the "
         "context; the oracle shows the reader could answer with the right message."),
        ("E", "the hybrid answers where BM25 does not",
         lambda qid, rel: (f1(qid, "BM25") == 0 and f1(qid, "Hybrid") >= 0.8
                           and set(rk[qid][f"turn {HYB}"][:5]) & rel and not set(rk[qid]["turn BM25"][:5]) & rel),
         "BM25 ranks messages that repeat the question's common words; the dense half of the hybrid lifts "
         "the evidence message into the top 5, and the reader answers from it."),
    ]
    for tag, what, ok, note in rules:
        cand = [qid for qid in rk if qid in corp and (qid, "Hybrid") in cache and corp[qid].queries[0].rel.get("turn")
                and ok(qid, corp[qid].queries[0].rel["turn"])]
        if not cand:
            continue
        qid = min(cand, key=lambda x: len(corp[x].queries[0].question))
        c, q = corp[qid], corp[qid].queries[0]
        rel = q.rel["turn"]
        by = {u.uid: u for u in c.units}
        out += block(f"{tag}. LongMemEval `{qid}` ({q.category}): {what}", q.question, q.answer,
                     [(u, f"({by[u].date}) {by[u].text}") for u in sorted(rel)],
                     [("BM25", items(c, rk[qid]["turn BM25"], rel)), ("hybrid", items(c, rk[qid][f"turn {HYB}"], rel))],
                     [(k, cache[(qid, k)], f1(qid, k)) for k in ("BM25", "Hybrid", "Oracle")],
                     f"{len(cand)} questions fit this rule. {note}")
    return out


def main() -> None:
    md = ["# Case study\n",
          "Each case is chosen by a fixed rule (see scripts/case_study.py), taking the shortest question "
          "that fits, so the examples are reproducible rather than hand-picked. Texts are shortened "
          "with \"...\".\n"]
    md += locomo_cases() + lme_cases()
    (RES / "case_study.md").write_text("\n".join(md).replace("\u2014", "... "))  # LoCoMo text uses em-dashes
    print("\n".join(md))


if __name__ == "__main__":
    main()
