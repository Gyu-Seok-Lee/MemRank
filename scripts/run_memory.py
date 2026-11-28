"""Experiment 3: personal memory at three granularities, plus recency and profile signals.

Corpus per user (conversation): turns, extracted facts and session summaries (see memrank/memory.py).
For each granularity (and all three mixed in one index, plus turns + facts without summaries as an
ablation of the mixed index) we rank with BM25, dense (MiniLM) and the
BM25 + dense linear hybrid, and score against evidence-derived relevance.

Then, on the hybrid, we add the two lightweight signals from the proposal:
  recency  later sessions score higher           (weight lambda)
  profile  memories about the person asked about (weight beta)
Weights are chosen by leave-one-conversation-out cross-validation on NDCG@10, so no weight is
tuned on the conversation it is scored on. The full sweep is also saved.

Outputs (results/):
  memory_granularity.{csv,md}     ranking metrics per granularity and method
  memory_signals.{csv,md}         hybrid vs. + recency / + profile / + both (cross-validated)
  memory_signals_answerable.*     the same, tuned and scored on categories 1-4 only
  memory_signals_by_category*.md  NDCG@10 per question category for the same four rankers
  memory_signal_sweep.csv         every (granularity, lambda, beta) on all queries
  memory_significance.md          paired permutation tests for the signals
  memory_rankings_top20.jsonl     top-20 unit ids per query and ranker (input to run_qa_memory.py)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.data import CATEGORY_NAMES  # noqa: E402
from memrank.memory import (KINDS, load_memories, profile_signal, recency_signal,  # noqa: E402
                            relevant, rescore)
from memrank.metrics import all_ranking_metrics, paired_permutation_test, ranking  # noqa: E402
from memrank.retrievers import BM25, Dense, dense_available, linear_fusion  # noqa: E402

RES = ROOT / "results"
GRANS = {"turn": ("turn",), "fact": ("fact",), "summary": ("summary",), "mixed": KINDS,
         "turn+fact": ("turn", "fact")}  # ablation: the mixed index without session summaries
COLS = ["R@1", "R@5", "R@10", "NDCG@10", "MRR"]


def main(a: argparse.Namespace) -> None:
    RES.mkdir(exist_ok=True)
    mems = load_memories()
    dense_ok = dense_available(a.dense)
    print(f"dense model {a.dense}: {'available' if dense_ok else 'missing, hybrid = BM25 only'}")
    grid = [float(x) for x in a.grid]

    rows, sweep, rankings, allrank, conv_qids = [], [], {}, {}, {}
    for m in mems:
        t0 = time.time()
        qs = [q for q in m.conv.queries if q.evidence]
        texts = [q.question for q in qs]
        for gname, kinds in GRANS.items():
            units = m.of(kinds)
            uids = [u.uid for u in units]
            docs = [u.render() for u in units]
            bm = np.stack([BM25(docs).scores(t) for t in texts])
            scores = {"BM25": bm}
            if dense_ok:
                de = Dense(docs, a.dense)
                dn = de.encode_queries(texts) @ de.D.T
                scores[f"Dense ({a.dense})"] = dn
                scores["Hybrid"] = np.stack([linear_fusion(bm[i], dn[i], 0.5) for i in range(len(qs))])
            else:
                scores["Hybrid"] = bm
            rec = recency_signal(units, m.n_sessions)
            for i, q in enumerate(qs):
                rel = relevant(units, q.evidence)
                base = dict(qid=q.qid, conv=m.conv.conv_id, category=q.category,
                            granularity=gname, n_units=len(units), n_rel=len(rel))
                conv_qids.setdefault(m.conv.conv_id, set()).add(q.qid)
                for meth, S in scores.items():
                    ranked = ranking(S[i], uids)
                    if rel:
                        rows.append({**base, "method": meth, **all_ranking_metrics(ranked, rel)})
                    if meth == "Hybrid":
                        rankings.setdefault(q.qid, {})[f"{gname} hybrid"] = ranked[:20]
                prof = profile_signal(units, q.question, m.speakers)
                for lam, beta in itertools.product(grid, grid):
                    ranked = ranking(rescore(scores["Hybrid"][i], rec, prof, lam, beta), uids)
                    allrank[(q.qid, gname, lam, beta)] = ranked[:20]
                    if rel:
                        met = all_ranking_metrics(ranked, rel)
                        sweep.append({**base, "lam": lam, "beta": beta,
                                      **{k: met[k] for k in COLS}})
        print(f"{m.conv.conv_id}: {len(m.units)} units, {len(qs)} queries, {time.time() - t0:.1f}s",
              flush=True)

    df = pd.DataFrame(rows)
    sw = pd.DataFrame(sweep)
    df.to_csv(RES / "memory_per_query.csv", index=False)
    sw.to_csv(RES / "memory_signal_sweep.csv", index=False)

    order_m = list(dict.fromkeys(df.method))
    gran = df.groupby(["granularity", "method"])[COLS].mean()
    gran.insert(0, "queries", df.groupby(["granularity", "method"]).size())
    gran.insert(1, "units", df.groupby(["granularity", "method"]).n_units.sum()
                / df.groupby(["granularity", "method"]).size())
    gran = gran.reindex(pd.MultiIndex.from_product([list(GRANS), order_m])).dropna().round(4)
    gran["units"] = gran["units"].round(0).astype(int)
    gran["queries"] = gran["queries"].astype(int)
    _save(gran, "memory_granularity",
          "Ranking metrics per memory granularity (relevance from evidence turns; "
          "'units' = average corpus size per user)")

    # Leave-one-conversation-out choice of (lambda, beta) for each signal set, in two scopes:
    #   all         every evidence-labeled question
    #   answerable  categories 1-4 only. Adversarial questions (category 5) deliberately ask about
    #               the wrong speaker, which a "who is this about" signal should not be tuned on,
    #               and the QA experiment uses categories 1-4 only.
    convs = sorted(sw.conv.unique())
    variants = {"Hybrid": lambda l, b: l == 0 and b == 0,
                "+ recency": lambda l, b: b == 0,
                "+ profile": lambda l, b: l == 0,
                "+ recency + profile": lambda l, b: True}
    vorder = list(variants)
    names = {c: f"{c} {CATEGORY_NAMES[c]}" for c in CATEGORY_NAMES}
    scopes = {"all": (1, 2, 3, 4, 5), "answerable": (1, 2, 3, 4)}
    chosen, sig_lines = [], [
        "# Paired permutation tests: hybrid + signal vs. hybrid (NDCG@10, 10,000 sign flips)\n",
        "| questions | granularity | variant | mean diff | p |", "|---|---|---|---|---|"]
    for scope, cats in scopes.items():
        ss = sw[sw.category.isin(cats)]
        sig_rows = []
        for g in GRANS:
            sg = ss[ss.granularity == g]
            for vname, ok in variants.items():
                cand = sg[[ok(l, b) for l, b in zip(sg.lam, sg.beta)]]
                means = cand.groupby(["conv", "lam", "beta"])["NDCG@10"].agg(["sum", "count"])
                for held in convs:
                    train = means.drop(index=held, level="conv").groupby(["lam", "beta"]).sum()
                    best = (train["sum"] / train["count"]).idxmax()
                    chosen.append({"questions": scope, "granularity": g, "variant": vname,
                                   "held_out": held, "lam": best[0], "beta": best[1]})
                    test = cand[(cand.conv == held) & (cand.lam == best[0]) & (cand.beta == best[1])]
                    sig_rows += [{**r, "variant": vname} for r in test.to_dict("records")]
                    if vname != "Hybrid":
                        key = f"{g} hybrid {vname}" + ("" if scope == "all" else " (CV on 1-4)")
                        for qid in conv_qids[held]:
                            rankings[qid][key] = allrank[(qid, g, best[0], best[1])]
        sig = pd.DataFrame(sig_rows)
        ch = pd.DataFrame([c for c in chosen if c["questions"] == scope])
        suffix = "" if scope == "all" else "_answerable"
        what = "all questions" if scope == "all" else "categories 1-4 (adversarial excluded)"
        tab = sig.groupby(["granularity", "variant"])[COLS].mean()
        tab = tab.reindex(pd.MultiIndex.from_product([list(GRANS), vorder])).round(4)
        picks = (ch.groupby(["granularity", "variant"])
                 .apply(lambda x: ", ".join(sorted({f"({l:g}, {b:g})" for l, b in zip(x.lam, x.beta)})),
                        include_groups=False))
        tab["chosen (lambda, beta)"] = picks.reindex(tab.index)
        _save(tab, f"memory_signals{suffix}",
              f"Recency and profile signals on the hybrid ranker, {what} (weights chosen by "
              "leave-one-conversation-out CV on NDCG@10 over the same questions)")
        bycat = (sig.pivot_table(index=["granularity", "variant"], columns="category",
                                 values="NDCG@10", aggfunc="mean")
                 .reindex(pd.MultiIndex.from_product([list(GRANS), vorder]))
                 .rename(columns=names).round(4))
        _save(bycat, f"memory_signals_by_category{suffix}", f"NDCG@10 by question category, {what}")
        for g in GRANS:
            b = sig[(sig.granularity == g) & (sig.variant == "Hybrid")].set_index("qid")["NDCG@10"]
            for v in vorder[1:]:
                o = sig[(sig.granularity == g) & (sig.variant == v)].set_index("qid")["NDCG@10"].loc[b.index]
                sig_lines.append(f"| {what} | {g} | {v} | {(o - b).mean():+.4f} | "
                                 f"{paired_permutation_test(o.values, b.values):.4f} |")
        print(tab.to_markdown())
    pd.DataFrame(chosen).to_csv(RES / "memory_signal_cv_choices.csv", index=False)
    (RES / "memory_significance.md").write_text("\n".join(sig_lines) + "\n")

    with open(RES / "memory_rankings_top20.jsonl", "w") as f:
        for qid, r in rankings.items():
            f.write(json.dumps({"qid": qid, "rankings": r}) + "\n")
    print(gran.to_markdown())
    print("\n".join(sig_lines))


def _save(tab: pd.DataFrame, name: str, title: str) -> None:
    tab.to_csv(RES / f"{name}.csv")
    (RES / f"{name}.md").write_text(f"# {title}\n\n{tab.to_markdown()}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="minilm")
    ap.add_argument("--grid", nargs="+", default=["0", "0.05", "0.1", "0.2", "0.3", "0.5"])
    main(ap.parse_args())
