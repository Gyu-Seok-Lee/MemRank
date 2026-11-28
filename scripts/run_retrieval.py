"""Experiment 1: evidence-turn retrieval on LoCoMo.

For each conversation, the memory corpus is its dialogue turns. Each QA item
with evidence labels is a query; the evidence turns are the relevant units.

Outputs (in results/):
  retrieval_per_query.csv   one row per (query, method, setting)
  retrieval_main.{csv,md}   overall metrics per method (captions on)
  retrieval_by_category.{csv,md}  R@10 per question category
  retrieval_caption_ablation.{csv,md}  text-only vs text+image caption
  retrieval_alpha_sweep.csv  linear fusion weight sweep
  retrieval_significance.md  paired permutation tests
  rankings_top20.jsonl       top-20 turn ids per query (input to run_qa.py)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.data import CATEGORY_NAMES, load_locomo, stats  # noqa: E402
from memrank.metrics import all_ranking_metrics, paired_permutation_test, ranking  # noqa: E402
from memrank.retrievers import (BM25, BM25RM3, Dense, QLDirichlet, TfidfSpace,  # noqa: E402
                                VectorSpace, dense_available, linear_fusion, rrf)

RES = ROOT / "results"
METRIC_COLS = ["R@1", "R@5", "R@10", "R@20", "AllR@5", "AllR@10", "AllR@20", "NDCG@10", "MRR"]


def run(dense_models: list[str], fuse_with: str | None, alphas: list[float], lsa_dim: int) -> None:
    RES.mkdir(exist_ok=True)
    convs = load_locomo()
    st = stats(convs)
    print("Data:", st)
    (RES / "data_stats.json").write_text(json.dumps(st, indent=2))

    dense_ok = [m for m in dense_models if dense_available(m)]
    if fuse_with is None or (fuse_with != "LSA" and fuse_with not in dense_ok):
        fuse_with = "LSA"
    dense_name = {m: f"Dense ({m})" for m in dense_ok}
    fuse_name = dense_name.get(fuse_with, fuse_with)
    print(f"Dense models: {dense_ok or 'none'}; hybrid fuses BM25 with {fuse_name}")

    rows = []
    rankings = {}
    sweep_rows = []
    for use_caption in (True, False):
        setting = "text+caption" if use_caption else "text-only"
        # LSA / TF-IDF background space: all turns of all conversations (unsupervised).
        background = [u.render(use_caption=use_caption) for c in convs for u in c.units]
        tfidf = TfidfSpace(background)
        lsa = TfidfSpace(background, lsa_dim=lsa_dim)
        for conv in convs:
            t0 = time.time()
            uids = [u.uid for u in conv.units]
            docs = [u.render(use_caption=use_caption) for u in conv.units]
            qs = [q for q in conv.queries if q.evidence]
            texts = [q.question for q in qs]

            score_sets: dict[str, np.ndarray] = {}  # method -> (n_q, n_docs)
            for name, r in (("BM25", BM25(docs)), ("BM25 + RM3", BM25RM3(docs)),
                            ("QL Dirichlet", QLDirichlet(docs))):
                score_sets[name] = np.stack([r.scores(t) for t in texts])
            for name, sp in (("TF-IDF cosine", tfidf), ("LSA", lsa)):
                vs = VectorSpace(docs, sp, name)
                score_sets[name] = vs.encode_queries(texts) @ vs.D.T
            for m in dense_ok:
                de = Dense(docs, m)
                score_sets[dense_name[m]] = de.encode_queries(texts) @ de.D.T
            sp = score_sets["BM25"]
            # Hybrids: BM25 + LSA always; BM25 + the fusion partner too if it is a dense model.
            partners = ["LSA"] + ([fuse_with] if fuse_name != "LSA" else [])
            for p in partners:
                other = score_sets[dense_name.get(p, p)]
                score_sets[f"Hybrid RRF (BM25 + {p})"] = np.stack(
                    [rrf([sp[i], other[i]]) for i in range(len(qs))])
                score_sets[f"Hybrid linear a=0.5 (BM25 + {p})"] = np.stack(
                    [linear_fusion(sp[i], other[i], 0.5) for i in range(len(qs))])
            dn = score_sets[fuse_name]

            for meth, S in score_sets.items():
                for i, q in enumerate(qs):
                    ranked = ranking(S[i], uids)
                    met = all_ranking_metrics(ranked, set(q.evidence))
                    rows.append({"qid": q.qid, "conv": conv.conv_id, "category": q.category,
                                 "n_evidence": len(q.evidence), "method": meth,
                                 "setting": setting, **met})
                    if use_caption:
                        rankings.setdefault(q.qid, {})[meth] = ranked[:20]
            if use_caption:
                for a in alphas:
                    for i, q in enumerate(qs):
                        ranked = ranking(linear_fusion(sp[i], dn[i], a), uids)
                        sweep_rows.append({"alpha": a, "qid": q.qid,
                                           **all_ranking_metrics(ranked, set(q.evidence))})
            print(f"[{setting}] {conv.conv_id}: {len(conv.units)} turns, {len(qs)} queries, "
                  f"{time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / "retrieval_per_query.csv", index=False)
    with open(RES / "rankings_top20.jsonl", "w") as f:
        for qid, r in rankings.items():
            f.write(json.dumps({"qid": qid, "rankings": r}) + "\n")

    main = df[df.setting == "text+caption"]
    order = list(dict.fromkeys(main.method))
    tab = main.groupby("method")[METRIC_COLS].mean().loc[order].round(4)
    tab.insert(0, "queries", main.groupby("method").size().loc[order])
    _save(tab, "retrieval_main", "Evidence-turn retrieval on LoCoMo (all 10 conversations, text + image captions)")

    cat = (main.pivot_table(index="method", columns="category", values="R@10", aggfunc="mean")
           .loc[order].rename(columns=lambda c: f"{c} {CATEGORY_NAMES.get(c, '')}").round(4))
    cnt = main[main.method == order[0]].groupby("category").size()
    cat.columns = [f"{c} (n={cnt.iloc[i]})" for i, c in enumerate(cat.columns)]
    _save(cat, "retrieval_by_category", "Recall@10 by question category")

    # All-evidence recall: does the top-k contain EVERY evidence turn?
    names = {c: f"{c} {CATEGORY_NAMES.get(c, '')}" for c in CATEGORY_NAMES}
    allcat = []
    for k in (5, 10, 20):
        t = main.pivot_table(index="method", columns="category", values=f"AllR@{k}", aggfunc="mean")
        t = t.loc[order].rename(columns=names)
        t.insert(0, "all", main.groupby("method")[f"AllR@{k}"].mean().loc[order])
        t.insert(0, "k", k)
        allcat.append(t)
    allcat = pd.concat(allcat).round(4)
    _save(allcat, "retrieval_all_evidence_by_category",
          "All-evidence recall@k (top-k contains every evidence turn) by question category")

    # Gap between recall@10 and all-evidence recall@10, by category and by #evidence turns
    gap = main.groupby(["method", "category"])[["R@10", "AllR@10"]].mean()
    gap["gap"] = gap["R@10"] - gap["AllR@10"]
    gap = gap.round(4).reset_index()
    gap["category"] = gap["category"].map(names)
    gap["method"] = pd.Categorical(gap["method"], order)
    gap = gap.sort_values(["method", "category"]).set_index(["method", "category"])
    _save(gap, "retrieval_recall_gap_by_category",
          "Recall@10 vs. all-evidence recall@10 by category")
    nev = main.assign(n_ev=main.n_evidence.clip(upper=4).map(lambda n: "4+" if n >= 4 else str(n)))
    byn = nev.pivot_table(index="method", columns="n_ev", values="AllR@10", aggfunc="mean").loc[order]
    cnt_n = nev[nev.method == order[0]].groupby("n_ev").size()
    byn.columns = [f"{c} evidence (n={cnt_n[c]})" for c in byn.columns]
    _save(byn.round(4), "retrieval_all_evidence_by_n_evidence",
          "All-evidence recall@10 by number of evidence turns per question")

    abl = (df.groupby(["method", "setting"])[["R@10", "NDCG@10", "MRR"]].mean()
           .unstack("setting").round(4))
    abl.columns = [f"{m} ({s})" for m, s in abl.columns]
    _save(abl.loc[order], "retrieval_caption_ablation",
          "Effect of adding BLIP-2 image captions to memory units")

    # caption effect restricted to queries whose evidence is an image turn
    img_uids = {(c.conv_id, u.uid) for c in convs for u in c.units if u.caption}
    q_img = {q.qid for c in convs for q in c.queries
             if q.evidence and any((c.conv_id, e) in img_uids for e in q.evidence)}
    sub = df[df.qid.isin(q_img)]
    abl2 = (sub.groupby(["method", "setting"])["R@10"].mean().unstack("setting").round(4))
    abl2["delta"] = (abl2["text+caption"] - abl2["text-only"]).round(4)
    _save(abl2.loc[order], "retrieval_caption_ablation_imgq",
          f"Recall@10 on the {len(q_img)} queries whose evidence includes an image-sharing turn")

    sw = pd.DataFrame(sweep_rows).groupby("alpha")[METRIC_COLS].mean().round(4)
    sw.index.name = f"alpha (BM25 + {fuse_with})"
    sw.to_csv(RES / "retrieval_alpha_sweep.csv")
    sw.to_markdown(RES / "retrieval_alpha_sweep.md")

    # significance: each method vs BM25 on NDCG@10 and R@10
    lines = ["# Paired permutation tests vs BM25 (text + caption, 10,000 sign flips)\n",
             "| method | metric | mean diff | p-value |", "|---|---|---|---|"]
    base = main[main.method == "BM25"].set_index("qid")
    for m in order[1:]:
        other = main[main.method == m].set_index("qid").loc[base.index]
        for met in ("NDCG@10", "R@10"):
            p = paired_permutation_test(other[met].values, base[met].values)
            lines.append(f"| {m} | {met} | {other[met].mean() - base[met].mean():+.4f} | {p:.4f} |")
    (RES / "retrieval_significance.md").write_text("\n".join(lines) + "\n")
    print(tab.to_markdown())


def _save(tab: pd.DataFrame, name: str, title: str) -> None:
    tab.to_csv(RES / f"{name}.csv")
    (RES / f"{name}.md").write_text(f"# {title}\n\n{tab.to_markdown()}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", nargs="+", default=["minilm", "glove"],
                    help="dense models to run; the reported tables use minilm and glove. bge-small and "
                         "e5-small also work when Hugging Face is reachable")
    ap.add_argument("--fuse-with", default="minilm",
                    help="second ranker for the hybrids (default minilm, as in the reported tables); "
                         "falls back to LSA if it is not available")
    ap.add_argument("--lsa-dim", type=int, default=200)
    ap.add_argument("--alphas", nargs="+", type=float,
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a = ap.parse_args()
    run(a.dense, a.fuse_with, a.alphas, a.lsa_dim)
