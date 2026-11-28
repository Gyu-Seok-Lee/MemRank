"""Numbers and example texts that the presentation quotes and that no other script saves.

Most numbers on the slides are read straight from the results files of the experiment scripts
(see slides/numbers.csv for the full list). This script computes the remaining ones from the data
and from those results files, so that every number shown can be regenerated.

Outputs (results/):
  slide_numbers.csv     key, value, how it is computed
  slide_examples.json   the example questions, turns, contexts and answers drawn in the figures
  ablation_ci.csv       95% bootstrap intervals for the ablation changes (results/ablations.csv), plus three
                        rows seen from the evaluated configuration (12-14)

Usage: python3 scripts/slide_numbers.py   (needs data/locomo10.json; no model is run)
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from memrank.memory import load_memories, pack  # noqa: E402
from memrank.metrics import exact_match, paired_permutation_test, token_f1  # noqa: E402
from memrank.retrievers import tokenize  # noqa: E402

RES = ROOT / "results"
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"
T5 = "t5_flan-t5-large"
ROWS: list[tuple[str, float, str]] = []


def put(key: str, value, how: str) -> None:
    ROWS.append((key, float(value), how))


def jl(name: str) -> dict:
    return {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / name).open()}


def date_of(s: str) -> datetime:
    return datetime.strptime(s.split(" on ")[1], "%d %B, %Y")


def unit_dict(u, rank=None) -> dict:
    d = {"uid": u.uid, "kind": u.kind, "owner": u.owner, "session": u.session, "date": u.date,
         "text": u.text, "words": len(u.text.split())}
    if rank is not None:
        d["rank"] = rank
    return d


PL_CASE = "Xia Tong|relationship|27"   # PerLTQA: BM25 puts the evidence low, MiniLM and the hybrid put it first


def _pl_case() -> dict:
    """Question, gold answer, evidence item and BM25's first item for PL_CASE. Needs data/perltqa_*.json
    (scripts/download_more_data.sh); without them the entry already in slide_examples.json is kept."""
    from memrank.corpora import PERLTQA_MEM, PERLTQA_QA, load_perltqa
    if not (PERLTQA_QA.exists() and PERLTQA_MEM.exists()):
        return json.loads((RES / "slide_examples.json").read_text())["perltqa-case"]
    corpus = next(c for c in load_perltqa() if c.user == PL_CASE.split("|")[0])
    q = next(x for x in corpus.queries if x.qid == PL_CASE)
    U = {u.uid: u for u in corpus.units}
    top = jl("perltqa_rankings_top20.jsonl")[PL_CASE]["item BM25"][0]
    gold = sorted(q.rel["item"])[0]
    return {"qid": PL_CASE, "question": q.question, "gold": q.answer,
            "evidence": {"uid": gold, "kind": U[gold].kind, "text": U[gold].text},
            "bm25_first": {"uid": top, "kind": U[top].kind, "text": U[top].text}}


def main() -> None:
    mems = {m.conv.conv_id: m for m in load_memories()}
    rk, mrk = jl("rankings_top20.jsonl"), jl("memory_rankings_top20.jsonl")
    pred = {}
    for l in (RES / f"qa_cache_{T5}.jsonl").open():
        r = json.loads(l)
        pred[(r["qid"], r["condition"])] = r["pred"]
    ranks = pd.read_csv(RES / "evidence_ranks_full.csv")
    ex: dict = {}

    def q_of(qid):
        m = mems[qid.rsplit("-q", 1)[0]]
        return m, [q for q in m.conv.queries if q.qid == qid][0], {u.uid: u for u in m.units}

    # ---------------------------------------------------------------- corpus sizes
    words = {k: [] for k in ("turn", "fact", "summary")}
    for m in mems.values():
        for u in m.units:
            words[u.kind].append(len(u.text.split()))
    for k, v in words.items():
        put(f"unit_words_mean_{k}", np.mean(v), f"mean words per LoCoMo {k} (all 10 users)")
        put(f"units_per_user_{k}", len(v) / len(mems), f"mean number of {k}s per LoCoMo user")
    put("locomo_users", len(mems), "LoCoMo conversations (one user memory each)")

    # ---------------------------------------------------------------- running example conv-41-q40
    m, q, U = q_of("conv-41-q40")
    turns = [u for u in m.units if u.kind == "turn"]
    put("conv41_turns", len(turns), "turns in conv-41")
    put("conv41_sessions", m.n_sessions, "sessions in conv-41")
    put("conv41_facts", sum(u.kind == "fact" for u in m.units), "facts in conv-41")
    put("conv41_summaries", sum(u.kind == "summary" for u in m.units), "session summaries in conv-41")
    for s in m.speakers:
        put(f"conv41_turns_{s}", sum(u.owner == s for u in turns), f"turns by {s} in conv-41")
    ev = [U[e] for e in q.evidence]
    put("q40_gap_days", (date_of(ev[1].date) - date_of(ev[0].date)).days, "days between the two evidence turns")
    put("q40_gap_months", round((date_of(ev[1].date) - date_of(ev[0].date)).days / 30.44),
        "the same gap in whole months (days / 30.44, rounded)")
    r = rk["conv-41-q40"]
    put("q40_rankers", len(r), "rankers in rankings_top20.jsonl")
    put("q40_rankers_sara_top20", sum("D22:7" in v for v in r.values()),
        "rankers with D22:7 (Sara) in their top 20")
    put("q40_rankers_kyle_top20", sum("D8:4" in v for v in r.values()), "rankers with D8:4 (Kyle) in their top 20")
    qtok = set(tokenize(q.question))
    shared = {e.uid: sorted(qtok & set(tokenize(e.text))) for e in ev}
    for e in ev:
        put(f"q40_shared_stems_{e.uid}", len(shared[e.uid]), f"question stems also in {e.uid}")
    put("q40_question_stems", len(qtok), "content stems in the question (memrank tokenizer)")
    hyb_top = r[HYB][:5]
    ex["conv-41-q40"] = {
        "question": q.question, "gold": q.answer, "speakers": list(m.speakers),
        "evidence": [unit_dict(e) for e in ev], "question_stems": sorted(qtok), "shared_stems": shared,
        "hybrid_top5": [unit_dict(U[u], i + 1) for i, u in enumerate(hyb_top)],
        "pred_hybrid_turns": pred[("conv-41-q40", f"Top-5 {HYB}")],
        "pred_gold": pred[("conv-41-q40", "Oracle evidence")],
    }
    # mixed-memory context at the same budget (experiment 4) for the case study
    mq = pd.read_csv(RES / f"qa_memory_per_question_{T5}.csv")
    budget = int(mq[(mq.qid == "conv-41-q40") & (mq.condition == f"Top-5 {HYB}")].words.iloc[0])
    mixed_ids = mrk["conv-41-q40"]["mixed hybrid"]
    ctx = pack([U[u] for u in mixed_ids], budget)
    ex["conv-41-q40"]["budget"] = budget
    ex["conv-41-q40"]["mixed_context"] = [unit_dict(u) for u in ctx]
    ex["conv-41-q40"]["pred_mixed"] = pred.get(("conv-41-q40", "Same budget: mixed hybrid"))
    put("q40_mixed_units", len(ctx), "units in the mixed context of conv-41-q40")
    put("q40_mixed_has_D8_4", any("D8:4" in u.sources for u in ctx), "mixed context holds a unit built from D8:4")
    put("q40_mixed_has_D22_7", any("D22:7" in u.sources for u in ctx), "mixed context holds a unit built from D22:7")

    # background snippets (one user's memory over months)
    ex["background"] = [unit_dict(U[u]) for u in ("D1:6", "D8:4", "D15:9", "D17:11")]

    # ---------------------------------------------------------------- C1 / step 1: conv-49-q0
    m, q, U = q_of("conv-49-q0")
    row = mq[(mq.qid == "conv-49-q0")]
    budget = int(row[row.condition == f"Top-5 {HYB}"].words.iloc[0])
    turns5 = [U[u] for u in rk["conv-49-q0"][HYB][:5]]
    mixed = pack([U[u] for u in mrk["conv-49-q0"]["mixed hybrid"]], budget)
    evset = set(q.evidence)
    ex["conv-49-q0"] = {
        "question": q.question, "gold": q.answer, "speakers": list(m.speakers), "budget": budget,
        "evidence": q.evidence,
        "turns_context": [dict(unit_dict(u, i + 1), is_evidence=u.uid in evset) for i, u in enumerate(turns5)],
        "mixed_context": [dict(unit_dict(u, i + 1), is_evidence=bool(u.sources & evset)) for i, u in enumerate(mixed)],
        "pred_turns": pred[("conv-49-q0", f"Top-5 {HYB}")],
        "pred_mixed": pred[("conv-49-q0", "Same budget: mixed hybrid")],
    }
    put("q0_49_mixed_units", len(mixed), "units in the mixed context of conv-49-q0")
    put("q0_49_turn_units", len(turns5), "turns in the turns-only context of conv-49-q0")
    put("q0_49_first_evidence_turn_pos", next(i + 1 for i, u in enumerate(turns5) if u.uid in evset),
        "position of the first evidence turn in the turns-only context")
    put("q0_49_mixed_evidence_units", sum(bool(u.sources & evset) for u in mixed),
        "mixed units built from an evidence turn")
    put("q0_49_turns_evidence_units", sum(u.uid in evset for u in turns5), "evidence turns in the turns-only context")

    # ---------------------------------------------------------------- step 2 ladder: conv-47-q127
    m, q, U = q_of("conv-47-q127")
    lists = {}
    for name, key in (("BM25", "BM25"), ("MiniLM", "Dense (minilm)"), ("Hybrid", HYB)):
        lists[name] = [dict(unit_dict(U[u], i + 1), is_evidence=u in q.evidence)
                       for i, u in enumerate(rk["conv-47-q127"][key][:6])]
    ex["conv-47-q127"] = {"question": q.question, "gold": q.answer, "speakers": list(m.speakers),
                          "evidence": [unit_dict(U[e]) for e in q.evidence], "top6": lists,
                          "pred": {"BM25": pred[("conv-47-q127", "Top-5 BM25")],
                                   "MiniLM": pred[("conv-47-q127", "Top-5 Dense (minilm)")],
                                   "Hybrid": pred[("conv-47-q127", f"Top-5 {HYB}")]}}

    # complementarity of BM25 and MiniLM (hit = an evidence turn in the top 10)
    pq = pd.read_csv(RES / "retrieval_per_query.csv")
    pq = pq[pq.setting == "text+caption"]
    hit = {k: pq[pq.method == v].set_index("qid")["R@10"] > 0 for k, v in
           (("bm25", "BM25"), ("minilm", "Dense (minilm)"), ("hybrid", HYB))}
    b, d, h = hit["bm25"], hit["minilm"].reindex(hit["bm25"].index), hit["hybrid"].reindex(hit["bm25"].index)
    put("comp_questions", len(b), "LoCoMo questions with evidence")
    put("comp_bm25_only", (b & ~d).sum(), "questions where BM25 has evidence in its top 10 and MiniLM does not")
    put("comp_minilm_only", (~b & d).sum(), "questions where MiniLM has evidence in its top 10 and BM25 does not")
    put("comp_bm25_only_hybrid", (b & ~d & h).sum(), "... of those (BM25 only), the hybrid also has it")
    put("comp_minilm_only_hybrid", (~b & d & h).sum(), "... of those (MiniLM only), the hybrid also has it")
    put("comp_minilm_only_dropped", (~b & d & ~h).sum(), "... of those (MiniLM only), the hybrid does not have it")
    put("comp_neither", (~b & ~d).sum(), "neither has evidence in its top 10")
    put("comp_neither_hybrid", (~b & ~d & h).sum(), "... of those, the hybrid has it")

    # ---------------------------------------------------------------- step 3: speaker signal examples
    sr = pd.read_csv(RES / "speaker_signal_ranks.csv")
    m, q, U = q_of("conv-30-q91")
    ex["conv-30-q91"] = {"question": q.question, "gold": q.answer, "category": q.category,
                         "speakers": list(m.speakers), "evidence": [unit_dict(U[e]) for e in q.evidence]}
    # the turn that moves to the top at beta = 0.3: rank the turn-level hybrid list again is not saved,
    # so we quote only the evidence ranks (speaker_signal_ranks.csv)

    # ---------------------------------------------------------------- evaluation example metrics
    # (recomputed from the two full ranks, as a check of retrieval_per_query.csv)
    r3 = int(ranks[(ranks.qid == "conv-41-q40") & (ranks.method == "Hybrid") & (ranks.uid == "D8:4")]["rank"].iloc[0])
    r162 = int(ranks[(ranks.qid == "conv-41-q40") & (ranks.method == "Hybrid") & (ranks.uid == "D22:7")]["rank"].iloc[0])
    put("q40_ndcg10_from_ranks", (1 / np.log2(r3 + 1) + (1 / np.log2(r162 + 1) if r162 <= 10 else 0))
        / (1 + 1 / np.log2(3)), "NDCG@10 from the two hybrid ranks (binary gains)")
    put("q40_r5", ((r3 <= 5) + (r162 <= 5)) / 2, "Recall@5 from the two hybrid ranks")
    put("q40_allr5", float(r3 <= 5 and r162 <= 5), "all-evidence Recall@5 from the two hybrid ranks")
    put("q40_mrr", 1 / min(r3, r162), "reciprocal rank of the first evidence turn (hybrid)")
    put("q40_mrr_denominator", min(r3, r162), "rank of the first evidence turn (hybrid)")
    q40 = ex["conv-41-q40"]
    put("q40_f1_hybrid_turns", token_f1(q40["pred_hybrid_turns"], q40["gold"]),
        "token F1 of the Flan-T5 answer from the top-5 hybrid turns")
    put("q40_f1_gold", token_f1(q40["pred_gold"], q40["gold"]), "token F1 of the Flan-T5 answer from the gold turns")
    put("q40_em_hybrid_turns", exact_match(q40["pred_hybrid_turns"], q40["gold"]),
        "exact match of the Flan-T5 answer from the top-5 hybrid turns")

    # ---------------------------------------------------------------- answers: multi-hop with gold evidence
    for reader in ("t5_flan-t5-large", "hf_Llama-3.2-1B-Instruct", "hf_Llama-3.2-3B-Instruct",
                   "hf_Meta-Llama-3-8B-Instruct", "hf_Qwen2.5-7B-Instruct"):
        a = pd.read_csv(RES / "readers" / f"answers_{reader}.csv")
        g = a[(a.condition == "Oracle evidence") & (a.category == 1)]
        name = reader.split("_", 1)[1]
        put(f"gold_multihop_f1_{name}", g.F1.mean(), f"{name}, gold evidence, multi-hop, 500-question set: mean F1")
        put(f"gold_multihop_judge_{name}", g.judge.mean(), f"{name}, gold evidence, multi-hop: judge accuracy")
        put(f"gold_multihop_n_{name}", len(g), "multi-hop questions in the 500-question set")
        if reader == "t5_flan-t5-large":
            put("readers_questions", a.qid.nunique(), "questions in the reader comparison")

    # ---------------------------------------------------------------- answers: how many readers each test holds for
    tests = pd.read_csv(RES / "readers" / "tests.csv")
    put("readers_n", tests.reader.nunique(), "readers in results/readers/tests.csv")
    put("readers_holm_family", len(tests), "tests in the Holm family of results/readers/tests.csv")
    for comp, tag in (("Mixed memory vs Hybrid turns", "mixed_vs_hybrid"), ("Hybrid turns vs BM25 turns", "hybrid_vs_bm25")):
        for score in ("judge", "F1", "EM"):
            t = tests[(tests.comparison == comp) & (tests.score == score)]
            put(f"readers_{tag}_{score}_sig", int(((t.holm < 0.05) & (t["diff"] > 0)).sum()),
                f"readers where {comp} on {score} is positive with Holm p < .05")
    acc = pd.read_csv(RES / "readers" / "summary.csv")
    acc.columns = ["reader", "condition"] + list(acc.columns[2:])
    for cond, tag in (("No memory", "none"), ("Mixed memory", "mixed")):
        v = acc[acc.condition == cond].judge
        put(f"readers_judge_{tag}_min", v.min(), f"lowest judge accuracy over readers, {cond}")
        put(f"readers_judge_{tag}_max", v.max(), f"highest judge accuracy over readers, {cond}")

    # ---------------------------------------------------------------- judge precision / recall (held-out audit)
    lab = pd.read_csv(RES / "readers" / "judge_audit_heldout.csv")
    judged = pd.concat(pd.read_csv(p) for p in sorted((RES / "readers").glob("answers_*.csv")))
    cmap = {"Top-5 BM25": "Top-5 BM25", f"Top-5 {HYB}": f"Top-5 {HYB}"}
    j = lab.merge(judged[["reader", "qid", "condition", "judge", "EM", "F1"]], on=["reader", "qid", "condition"],
                  how="left")
    assert j.judge.notna().all(), "every audited answer must have a judge score"
    for name, acc in (("judge", j.judge > 0.5), ("em", j.EM > 0.5), ("f1", j.F1 >= 0.5)):
        tp = (acc & (j.label == 1)).sum()
        put(f"audit_{name}_agree", (acc == (j.label == 1)).sum(), f"held-out audit: {name} agrees with the label")
        put(f"audit_{name}_precision", tp / acc.sum(), f"held-out audit: {name} precision (accepted and labeled correct)")
        put(f"audit_{name}_recall", tp / (j.label == 1).sum(), f"held-out audit: {name} recall of labeled-correct answers")
    put("audit_n", len(j), "answers in the held-out audit")
    put("audit_correct", (j.label == 1).sum(), "audited answers labeled correct")
    self3 = j[j.reader == "Llama-3.2-3B-Instruct"]
    put("audit_self_n", len(self3), "audited answers written by Llama-3.2-3B (the judge model)")
    put("audit_self_agree", ((self3.judge > 0.5) == (self3.label == 1)).sum(),
        "... of those, the judge agrees with the label")

    # ---------------------------------------------------------------- multi-hop ranks under the hybrid
    mh = pd.read_csv(RES / "multievidence_ranks_hybrid.csv")
    c1 = mh[mh.category == 1]
    put("mh_n", len(c1), "multi-hop questions with 2+ evidence turns")
    put("mh_median_best", c1.best_rank.median(), "median rank of the best-ranked evidence turn (hybrid)")
    put("mh_median_worst", c1.worst_rank.median(), "median rank of the worst-ranked evidence turn (hybrid)")
    put("mh_share_best_top5", (c1.best_rank <= 5).mean(), "share with at least one evidence turn in the top 5")
    put("mh_share_worst_top5", (c1.worst_rank <= 5).mean(), "share with every evidence turn in the top 5")
    put("mh_share_worst_top20", (c1.worst_rank <= 20).mean(), "share with every evidence turn in the top 20")
    put("mh_median_turns", c1.n_turns.median(), "median number of turns of those users")
    sl = pd.read_csv(RES / "multihop_slate.csv")
    sl = sl[sl.multi & (sl.k == 10)]
    put("slate_n", sl.qid.nunique(), "questions with 2+ evidence turns in the slate experiment (BM25 + RM3, categories 1-5)")
    put("slate_n_multihop", sl[sl.category == 1].qid.nunique(), "... of those, multi-hop (category 1)")

    # ---------------------------------------------------------------- LongMemEval case 8e91e7d9
    lp = pd.read_csv(RES / "longmemeval_per_query.csv")
    c = lp[(lp.qid == "8e91e7d9") & (lp.granularity == "turn")].set_index("method")
    for k, v in (("bm25", "BM25"), ("minilm", "Dense (minilm)"), ("hybrid", HYB)):
        put(f"lme_d_first_rank_{k}", round(1 / c.loc[v, "MRR"]), f"8e91e7d9: rank of the first evidence turn, {v} (1 / MRR)")
    lme_case = _lme_case(RES / "case_study.md")
    ex["lme-8e91e7d9"] = lme_case

    # ---------------------------------------------------------------- PerLTQA case (a relationship question)
    pl = pd.read_csv(RES / "perltqa_per_query.csv")
    c = pl[pl.qid == PL_CASE].set_index("method")
    for k, v in (("bm25", "BM25"), ("minilm", "Dense (minilm)"), ("hybrid", HYB)):
        put(f"pl_case_rank_{k}", round(1 / c.loc[v, "MRR"]), f"{PL_CASE}: rank of the evidence item, {v} (1 / MRR)")
    ex["perltqa-case"] = _pl_case()

    # ---------------------------------------------------------------- answer F1 by ranker (1,536 questions)
    qa = pd.read_csv(RES / f"qa_per_question_{T5}.csv").pivot(index="qid", columns="condition", values="F1")
    h = qa[f"Top-5 {HYB}"]
    for k, v in (("bm25", "Top-5 BM25"), ("rm3", "Top-5 BM25 + RM3"), ("minilm", "Top-5 Dense (minilm)")):
        put(f"qa_f1_hybrid_minus_{k}", (h - qa[v]).mean(), f"F1 of hybrid top 5 minus {v} (1,536 questions)")
        put(f"qa_f1_hybrid_vs_{k}_p", paired_permutation_test(h.to_numpy(), qa[v].to_numpy()),
            f"paired permutation p, hybrid vs {v} (10,000 sign flips, seed 0)")

    # ---------------------------------------------------------------- temporal questions by memory unit (same budget)
    tq = mq[mq.category == 2].groupby("condition")["F1"].mean()
    for k, v in (("summary", "Same budget: summary hybrid"), ("turnfact", "Same budget: turn+fact hybrid"),
                 ("mixed", "Same budget: mixed hybrid")):
        put(f"units_temporal_f1_{k}", tq[v], f"Flan-T5 F1 on temporal questions (category 2), {v}")
    put("units_temporal_n", int((mq[mq.condition == "Same budget: mixed hybrid"].category == 2).sum()),
        "temporal questions (category 2) in the 1,536-question set")

    # ---------------------------------------------------------------- question counts of each answer run
    put("answerable_questions", qa.shape[0], "LoCoMo questions read by Flan-T5 (adversarial excluded)")
    for ds in ("longmemeval", "perltqa"):
        m = pd.read_csv(RES / f"qa_more_per_question_{ds}_{T5}.csv")
        put(f"{ds}_reader_questions", m.qid.nunique(), f"{ds} questions read by Flan-T5")

    # ---------------------------------------------------------------- ablation intervals
    _ablation_ci(pq, mq)

    pd.DataFrame(ROWS, columns=["key", "value", "how"]).to_csv(RES / "slide_numbers.csv", index=False)
    (RES / "slide_examples.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False))
    print(f"wrote {len(ROWS)} numbers to results/slide_numbers.csv and {len(ex)} examples")


def _lme_case(md: Path) -> dict:
    """The LongMemEval case written by scripts/case_study.py (the LongMemEval data are not needed here)."""
    t = md.read_text()
    sec = t.split("## D. LongMemEval `8e91e7d9`")[1].split("\n## ")[0]
    out = {"qid": "8e91e7d9", "question": re.search(r"\*\*Question:\*\* (.*?)\s*$", sec, re.M).group(1),
           "gold": re.search(r"\*\*Gold answer:\*\* (.*?)\s*$", sec, re.M).group(1)}
    item = re.compile(r"`([^`]+)` \(([^)]+\)[^)]*)\) (user|assistant): (.*)")
    ev = sec.split("**Evidence:**")[1].split("**Top 5")[0]
    out["evidence"] = [dict(zip(("uid", "date", "role", "text"), m.groups())) for m in item.finditer(ev)]
    hyb = sec.split("**Top 5, hybrid**")[1].split("**Reader")[0]
    out["hybrid_top5"] = [dict(zip(("uid", "date", "role", "text"), m.groups())) for m in item.finditer(hyb)]
    ans = re.search(r"BM25: \"(.*?)\" \(([\d.]+)\); Hybrid: \"(.*?)\" \(([\d.]+)\); Oracle: \"(.*?)\" \(([\d.]+)\)", sec)
    out["pred"] = {"BM25": ans.group(1), "Hybrid": ans.group(3), "Oracle": ans.group(5)}
    return out


def _ablation_ci(pq: pd.DataFrame, mq: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> None:
    """95% percentile bootstrap interval of the mean paired change for each row of ablations.csv."""
    rng = np.random.default_rng(seed)
    a = pd.read_csv(RES / "ablations.csv")
    tc = pq.set_index("qid")
    base = tc[tc.method == HYB]

    def per_q(method, metric, setting="text+caption"):
        d = pd.read_csv(RES / "retrieval_per_query.csv")
        return d[(d.method == method) & (d.setting == setting)].set_index("qid")[metric]

    sweep = pd.read_csv(RES / "memory_signal_sweep.csv")
    sweep = sweep[(sweep.granularity == "turn") & (sweep.category != 5)]
    cv = pd.read_csv(RES / "memory_signal_cv_choices.csv")

    def cv_scores(variant):
        """Per-question NDCG@10 of the turn-level hybrid under the leave-one-conversation-out choice."""
        ch = cv[(cv.granularity == "turn") & (cv.variant == variant) & (cv.questions == "answerable")]
        parts = []
        for _, r in ch.iterrows():
            s = sweep[(sweep.conv == r.held_out) & np.isclose(sweep.lam, r.lam) & np.isclose(sweep.beta, r.beta)]
            parts.append(s.set_index("qid")["NDCG@10"])
        return pd.concat(parts)

    qa = mq.pivot(index="qid", columns="condition", values="F1")
    rows = []
    for _, r in a.iterrows():
        name = r["ablation"]
        if name.startswith("Hybrid without its dense"):
            ref, abl = base["R@10"], per_q("BM25", "R@10")
        elif name.startswith("Hybrid without its BM25"):
            ref, abl = base["R@10"], per_q("Dense (minilm)", "R@10")
        elif name.startswith("Linear fusion replaced"):
            ref, abl = base["R@10"], per_q("Hybrid RRF (BM25 + minilm)", "R@10")
        elif name.startswith("Image captions removed"):
            ref, abl = base["R@10"], per_q(HYB, "R@10", "text-only")
        elif name.startswith("Profile signal removed (turns"):
            ref, abl = cv_scores("+ profile"), sweep[np.isclose(sweep.lam, 0) & np.isclose(sweep.beta, 0)].set_index("qid")["NDCG@10"]
        elif name.startswith("Recency signal added"):
            ref = sweep[np.isclose(sweep.lam, 0) & np.isclose(sweep.beta, 0)].set_index("qid")["NDCG@10"]
            abl = cv_scores("+ recency")
        else:
            col = {"No memory at all": ("Top-5 " + HYB, "No memory"),
                   "Mixed index reduced to turns only": ("Same budget: mixed hybrid", "Top-5 " + HYB),
                   "Mixed index reduced to facts only": ("Same budget: mixed hybrid", "Same budget: fact hybrid"),
                   "Summaries removed from the mixed index": ("Same budget: mixed hybrid", "Same budget: turn+fact hybrid"),
                   "Profile signal removed before reading (turns)": ("Same budget: turn hybrid + profile (CV on 1-4)",
                                                                    "Top-5 " + HYB)}[name]
            ref, abl = qa[col[0]], qa[col[1]]
        ref, abl = ref.align(abl, join="inner")
        diff = (abl - ref).to_numpy()
        boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"#": r["#"], "ablation": name, "metric": r["metric"], "change": diff.mean(),
                     "ci_low": lo, "ci_high": hi, "questions": len(diff), "change_in_ablations_csv": r["change"]})
    out = pd.DataFrame(rows)
    assert np.allclose(out.change.round(4), out.change_in_ablations_csv, atol=1.5e-4), out
    out["p"] = a.set_index("#").loc[out["#"], "p"].to_numpy()
    out["reference"] = a.set_index("#").loc[out["#"], "reference"].to_numpy()
    # The same comparisons seen from the evaluated configuration (lambda = beta = 0, mixed memory):
    # adding the optional speaker signal is row 5 / 11 with the sign flipped (same two-sided p), and
    # "no memory" is also measured from mixed memory (row 7 measures it from hybrid turns).
    extra = []
    for src_id, new_id, name in ((5, 12, "Speaker signal added (turns, answerable)"),
                                 (11, 13, "Speaker signal added before reading (turns)")):
        r = out[out["#"] == src_id].iloc[0]
        extra.append({"#": new_id, "ablation": name, "metric": r.metric, "change": -r.change,
                      "ci_low": -r.ci_high, "ci_high": -r.ci_low, "questions": r.questions,
                      "change_in_ablations_csv": np.nan, "p": r.p,
                      "reference": a.set_index("#").loc[src_id, "ablated"]})
    ref, abl = qa["Same budget: mixed hybrid"].align(qa["No memory"], join="inner")
    diff = (abl - ref).to_numpy()
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    extra.append({"#": 14, "ablation": "No memory instead of mixed memory", "metric": "F1", "change": diff.mean(),
                  "ci_low": lo, "ci_high": hi, "questions": len(diff), "change_in_ablations_csv": np.nan,
                  "p": paired_permutation_test(abl.to_numpy(), ref.to_numpy()), "reference": ref.mean()})
    out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    out.to_csv(RES / "ablation_ci.csv", index=False)


if __name__ == "__main__":
    main()
