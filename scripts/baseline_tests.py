"""Fairer baseline comparisons for the main retrieval table.

1. CV-tuned lexical baselines on LoCoMo. run_sweeps.py found that leave-one-conversation-out CV picks
   the same setting in every fold (BM25 k1 = 0.3, b = 0.1; RM3 3 feedback turns, 40 terms, weight 0.4),
   so here we run those settings on every question, plus the hybrid with the tuned BM25 inside
   (alpha = 0.5, nothing tuned on the hybrid itself).
2. The hybrid (BM25 + MiniLM, linear, alpha 0.5) tested against the strongest other ranker in each
   column of the main table, not only against BM25 (paired sign-flip permutation test, 10,000 flips).
3. User-level check on LoCoMo (10 users): how many users improve, and an exact sign-flip test that
   flips whole users instead of single questions (2^10 = 1,024 sign patterns).

Outputs: results/tuned_baselines_per_query.csv, results/baseline_tests.md, results/tables/baseline_tests.csv
Usage: python3 scripts/baseline_tests.py [--reuse]   (--reuse reads tuned_baselines_per_query.csv; needs the MiniLM copy from scripts/download_models.sh)
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from memrank.data import load_locomo  # noqa: E402
from memrank.metrics import all_ranking_metrics, paired_permutation_test, ranking  # noqa: E402
from memrank.retrievers import BM25, BM25RM3, Dense, linear_fusion  # noqa: E402

RES = ROOT / "results"
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"
LABEL = {"BM25": "BM25", "BM25 + RM3": "BM25 + RM3", "QL Dirichlet": "QL (Dirichlet)", "TF-IDF cosine": "TF-IDF",
         "LSA": "LSA", "Dense (glove)": "GloVe avg.", "Dense (minilm)": "MiniLM",
         "Hybrid RRF (BM25 + LSA)": "RRF (BM25, LSA)", "Hybrid linear a=0.5 (BM25 + LSA)": "Linear (BM25, LSA)",
         "Hybrid RRF (BM25 + minilm)": "RRF (BM25, MiniLM)", HYB: "Linear (BM25, MiniLM)",
         "BM25 (CV-tuned)": "BM25, CV-tuned", "BM25 + RM3 (CV-tuned)": "BM25 + RM3, CV-tuned",
         "Hybrid (tuned BM25 + MiniLM)": "Linear (tuned BM25, MiniLM)"}


def tuned_runs() -> pd.DataFrame:
    if "--reuse" in sys.argv and (RES / "tuned_baselines_per_query.csv").exists():
        return pd.read_csv(RES / "tuned_baselines_per_query.csv")
    rows = []
    for conv in load_locomo():
        uids = [u.uid for u in conv.units]
        docs = [u.render(use_caption=True) for u in conv.units]
        qs = [q for q in conv.queries if q.evidence]
        bm = BM25(docs, k1=0.3, b=0.1)
        rm = BM25RM3(docs, fb_docs=3, n_terms=40, orig_weight=0.4)
        de = Dense(docs, "minilm")
        dn = de.encode_queries([q.question for q in qs]) @ de.D.T
        for i, q in enumerate(qs):
            sb = bm.scores(q.question)
            for name, s in (("BM25 (CV-tuned)", sb), ("BM25 + RM3 (CV-tuned)", rm.scores(q.question)),
                            ("Hybrid (tuned BM25 + MiniLM)", linear_fusion(sb, dn[i], 0.5))):
                rows.append({"qid": q.qid, "conv": conv.conv_id, "category": q.category, "method": name,
                             **all_ranking_metrics(ranking(s, uids), set(q.evidence))})
        print(conv.conv_id, flush=True)
    return pd.DataFrame(rows)


def _md(t: pd.DataFrame) -> str:
    head = "| " + " | ".join([t.index.name or ""] + list(t.columns)) + " |"
    rows = ["| " + " | ".join([str(i)] + [f"{v:.4f}" for v in r]) + " |" for i, r in t.iterrows()]
    return "\n".join([head, "|" + "---|" * (len(t.columns) + 1)] + rows)


def user_signflip(d: pd.Series, users: pd.Series) -> float:
    """Exact two-sided test flipping the sign of whole users' question differences together."""
    g = pd.DataFrame({"d": d.to_numpy(), "u": users.to_numpy()}).groupby("u")["d"].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].sum()
    obs = abs(s.sum() / n)
    null = [abs((np.array(f) * s).sum() / n) for f in itertools.product([-1, 1], repeat=len(s))]
    return float(np.mean(np.array(null) >= obs - 1e-12))


def main() -> None:
    tuned = tuned_runs()
    tuned.to_csv(RES / "tuned_baselines_per_query.csv", index=False)

    loc = pd.read_csv(RES / "retrieval_per_query.csv")
    loc = loc[loc.setting == "text+caption"]
    loc = pd.concat([loc, tuned.assign(setting="text+caption")], ignore_index=True)
    lme = pd.read_csv(RES / "longmemeval_per_query.csv")
    lme = lme[lme.granularity == "turn"]
    per = pd.read_csv(RES / "perltqa_per_query.csv")
    per = per[per.granularity == "item"]
    out, lines = [], ["# Hybrid vs. its strongest competitor", "",
                      "Hybrid = Linear (BM25, MiniLM), alpha 0.5, untuned BM25 inside. Paired sign-flip permutation "
                      "test over questions (10,000 flips, seed 0). 'Runner-up' = the best other ranker with default "
                      "settings in that column; CV-tuned rows exist for LoCoMo only.", "",
                      "| Dataset | Metric | Hybrid | Compared with | Its value | Diff | p |", "|---|---|---|---|---|---|---|"]
    for ds, df in (("LoCoMo", loc), ("LongMemEval", lme), ("PerLTQA", per)):
        for metric in ("R@10", "NDCG@10"):
            piv = df.pivot_table(index="qid", columns="method", values=metric)
            h = piv[HYB]
            default = [c for c in piv.columns if c != HYB and "CV-tuned" not in c and "tuned BM25" not in c]
            runner = piv[default].mean().idxmax()
            comps = [runner] + [c for c in ("BM25 + RM3 (CV-tuned)", "BM25 (CV-tuned)", "Hybrid (tuned BM25 + MiniLM)")
                                if c in piv.columns]
            for c in comps:
                d = h - piv[c]
                p = paired_permutation_test(h.to_numpy(), piv[c].to_numpy())
                rec = dict(dataset=ds, metric=metric, hybrid=h.mean(), compared=LABEL.get(c, c),
                           role="runner-up (default settings)" if c == runner else "tuned",
                           value=piv[c].mean(), diff=d.mean(), p=p, queries=len(piv))
                out.append(rec)
                lines.append(f"| {ds} | {metric} | {h.mean():.4f} | {rec['compared']}"
                             f"{' (runner-up)' if c == runner else ''} | {piv[c].mean():.4f} | {d.mean():+.4f} | {p:.4f} |")
    lines += ["", "## LoCoMo, user level (10 users)", "",
              "Users improved = users whose mean over their own questions is higher for the hybrid. "
              "p (users) flips whole users together, so it does not treat ~200 questions of one user as independent.", "",
              "| Metric | Hybrid vs. | Mean diff | Users improved | p (questions) | p (users, exact) |", "|---|---|---|---|---|---|"]
    conv = loc.drop_duplicates("qid").set_index("qid")["conv"]
    for metric in ("R@10", "NDCG@10"):
        piv = loc.pivot_table(index="qid", columns="method", values=metric)
        for c in ("BM25", "BM25 + RM3", "BM25 + RM3 (CV-tuned)"):
            d = piv[HYB] - piv[c]
            per_user = d.groupby(conv.reindex(d.index)).mean()
            pq = paired_permutation_test(piv[HYB].to_numpy(), piv[c].to_numpy())
            pu = user_signflip(d, conv.reindex(d.index))
            out.append(dict(dataset="LoCoMo users", metric=metric, hybrid=piv[HYB].mean(), compared=LABEL.get(c, c),
                            role="user level", value=piv[c].mean(), diff=d.mean(), p=pu, queries=len(piv),
                            users_improved=int((per_user > 0).sum())))
            lines.append(f"| {metric} | {LABEL.get(c, c)} | {d.mean():+.4f} | {(per_user > 0).sum()} of 10 | {pq:.4f} | {pu:.4f} |")
    lines += ["", "## Tuned hybrid vs. tuned RM3 (LoCoMo, both with CV-tuned lexical settings)", "",
              "| Metric | Linear (tuned BM25, MiniLM) | BM25 + RM3, CV-tuned | Diff | p (questions) | Users improved | p (users) |",
              "|---|---|---|---|---|---|---|"]
    for metric in ("R@10", "NDCG@10"):
        piv = loc.pivot_table(index="qid", columns="method", values=metric)
        a, b = piv["Hybrid (tuned BM25 + MiniLM)"], piv["BM25 + RM3 (CV-tuned)"]
        d = a - b
        per_user = d.groupby(conv.reindex(d.index)).mean()
        pq = paired_permutation_test(a.to_numpy(), b.to_numpy())
        pu = user_signflip(d, conv.reindex(d.index))
        out.append(dict(dataset="LoCoMo", metric=metric, hybrid=a.mean(), compared="BM25 + RM3, CV-tuned",
                        role="tuned hybrid vs tuned RM3", value=b.mean(), diff=d.mean(), p=pq, queries=len(piv),
                        users_improved=int((per_user > 0).sum()), p_users=pu))
        lines.append(f"| {metric} | {a.mean():.4f} | {b.mean():.4f} | {d.mean():+.4f} | {pq:.4f} | {(per_user > 0).sum()} of 10 | {pu:.4f} |")
    tm = tuned.groupby("method")[["R@10", "NDCG@10", "MRR", "AllR@10"]].mean().round(4)
    lines += ["", "## CV-tuned runs on LoCoMo (means over 1,982 questions)", "", _md(tm), ""]
    (RES / "baseline_tests.md").write_text("\n".join(lines) + "\n")
    (RES / "tables").mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(RES / "tables" / "baseline_tests.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
