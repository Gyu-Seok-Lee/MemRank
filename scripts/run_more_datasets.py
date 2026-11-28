"""Experiment 5: the same rankers and signals on two more personal-memory datasets.

  LongMemEval-S  470 questions (abstention questions left out), each over its own ~50-session
                 user-assistant chat history; ranked at turn and at session granularity
  PerLTQA        8,593 questions about 32 people; ranked over each person's profile, relationship,
                 event and dialogue memories

For every user corpus and granularity we run the rankers of experiment 1 (BM25, BM25 + RM3,
QL Dirichlet, TF-IDF, LSA, MiniLM, GloVe, and the RRF / linear hybrids of BM25 with LSA and with
MiniLM) and score them against the dataset's own relevance labels (see memrank/corpora.py).

Signals on top of the BM25 + MiniLM hybrid, with weights chosen by cross-validation on NDCG@10
from {0, 0.05, 0.1, 0.2, 0.3, 0.5}:
  LongMemEval  recency (later sessions score higher), 5-fold CV over questions (seed 0)
  PerLTQA      profile signal (memories about a person the question names), leave-one-person-out CV

Outputs (results/), with <ds> = longmemeval or perltqa:
  <ds>_retrieval_main.{csv,md}       metrics per granularity and ranker
  <ds>_retrieval_by_category.{csv,md} NDCG@10 and R@10 per question category
  <ds>_signals.{csv,md}              hybrid vs. hybrid + signal (cross-validated), with p-values
  <ds>_signal_per_query.csv          per question: NDCG@10 of the hybrid and of hybrid + signal (CV weight)
  <ds>_per_query.csv                 one row per (query, granularity, ranker)
  <ds>_rankings_top20.jsonl          top-20 unit ids per query (input to run_qa_more.py)
Dense embeddings are cached in data/cache/ so a rerun does not re-encode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.corpora import load_longmemeval, load_perltqa, person_signal, session_recency  # noqa: E402
from memrank.memory import rescore  # noqa: E402
from memrank.metrics import all_ranking_metrics, paired_permutation_test, ranking  # noqa: E402
from memrank.retrievers import (BM25, BM25RM3, QLDirichlet, TfidfSpace, VectorSpace,  # noqa: E402
                                dense_available, get_encoder, linear_fusion, rrf)

RES = ROOT / "results"
CACHE = ROOT / "data" / "cache"
COLS = ["R@1", "R@5", "R@10", "AllR@10", "NDCG@10", "MRR"]
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"


def embed_all(texts: list[str], key: str, tag: str) -> dict[str, np.ndarray]:
    """Embed each distinct text once (sorted by length to keep padding small); cache on disk."""
    uniq = sorted(set(texts), key=len)
    h = hashlib.sha256("\x00".join(uniq).encode()).hexdigest()[:12]
    f = CACHE / f"{tag}_{key}_{h}.npy"
    if f.exists():
        E = np.load(f)
    else:
        t0 = time.time()
        enc = get_encoder(key)
        E = np.vstack([enc.encode(uniq[i:i + 2048], batch_size=32, normalize_embeddings=True)
                       for i in range(0, len(uniq), 2048)]).astype(np.float32)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, E)
        print(f"  encoded {len(uniq)} texts with {key} in {time.time() - t0:.0f}s", flush=True)
    return dict(zip(uniq, E))


def score_corpus(docs, texts, tfidf, lsa, emb):
    S = {}
    for name, r in (("BM25", BM25(docs)), ("BM25 + RM3", BM25RM3(docs)), ("QL Dirichlet", QLDirichlet(docs))):
        S[name] = np.stack([r.scores(t) for t in texts])
    for name, sp in (("TF-IDF cosine", tfidf), ("LSA", lsa)):
        vs = VectorSpace(docs, sp, name)
        S[name] = vs.encode_queries(texts) @ vs.D.T
    for key, (D, Q) in emb.items():
        S[f"Dense ({key})"] = np.stack([Q[t] for t in texts]) @ np.stack([D[d] for d in docs]).T
    bm = S["BM25"]
    for p in ["LSA"] + (["minilm"] if "minilm" in emb else []):
        o = S["LSA" if p == "LSA" else f"Dense ({p})"]
        S[f"Hybrid RRF (BM25 + {p})"] = np.stack([rrf([bm[i], o[i]]) for i in range(len(texts))])
        S[f"Hybrid linear a=0.5 (BM25 + {p})"] = np.stack(
            [linear_fusion(bm[i], o[i], 0.5) for i in range(len(texts))])
    return S


def run_dataset(ds: str, corpora, grans: dict[str, tuple[str, ...]], signal: str, folds) -> None:
    rows, sig_rows, rankings = [], [], {}
    dense_keys = [k for k in ("minilm", "glove") if dense_available(k)]
    for g, kinds in grans.items():
        t0 = time.time()
        all_units = [u for c in corpora for u in c.units if u.kind in kinds and u.text]
        rng = random.Random(0)
        uniq_docs = sorted({u.text for u in all_units})
        background = rng.sample(uniq_docs, min(5000, len(uniq_docs)))
        tfidf, lsa = TfidfSpace(background), TfidfSpace(background, lsa_dim=200)
        qtexts = [q.question for c in corpora for q in c.queries]
        emb = {k: (embed_all(uniq_docs, k, f"{ds}_{g}"), embed_all(qtexts, k, f"{ds}_q")) for k in dense_keys}
        print(f"[{ds}/{g}] indexes ready in {time.time() - t0:.0f}s", flush=True)
        for ci, c in enumerate(corpora):
            units = [u for u in c.units if u.kind in kinds and u.text]
            uids, docs = [u.uid for u in units], [u.text for u in units]
            have = set(uids)
            qs = [q for q in c.queries if q.rel.get(g) and q.rel[g] & have]
            if not qs:
                continue
            S = score_corpus(docs, [q.question for q in qs], tfidf, lsa, emb)
            for meth, M in S.items():
                for i, q in enumerate(qs):
                    rk = ranking(M[i], uids)
                    rows.append({"qid": q.qid, "user": c.user, "category": q.category, "granularity": g,
                                 "method": meth, "n_rel": len(q.rel[g] & have),
                                 **all_ranking_metrics(rk, q.rel[g] & have)})
                    if meth in ("BM25", HYB):
                        rankings.setdefault(q.qid, {})[f"{g} {meth}"] = rk[:20]
            if HYB in S:
                for i, q in enumerate(qs):
                    if signal == "recency":
                        sv = session_recency(units, c.n_sessions)
                    else:
                        sv = person_signal(units, q.question, c.people)
                    for w in GRID:
                        s = rescore(S[HYB][i], sv, sv, lam=w, beta=0) if signal == "recency" else \
                            rescore(S[HYB][i], None, sv, beta=w)
                        rk = ranking(s, uids)
                        m = all_ranking_metrics(rk, q.rel[g] & have)
                        sig_rows.append({"qid": q.qid, "user": c.user, "fold": folds(c.user, q.qid),
                                         "category": q.category, "granularity": g, "w": w, **m})
            if (ci + 1) % 100 == 0 or ci + 1 == len(corpora):
                print(f"  [{ds}/{g}] {ci + 1}/{len(corpora)} users, {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{ds}_per_query.csv", index=False)
    with open(RES / f"{ds}_rankings_top20.jsonl", "w") as f:
        for qid, r in rankings.items():
            f.write(json.dumps({"qid": qid, "rankings": r}) + "\n")
    order = list(dict.fromkeys(df.method))
    tab = df.groupby(["granularity", "method"], sort=False)[COLS].mean().round(4)
    tab.insert(0, "queries", df.groupby(["granularity", "method"], sort=False).size())
    _save(tab, f"{ds}_retrieval_main", f"{ds}: ranking each user's memory (all rankers)")
    cat = (df[df.method.isin(["BM25", "Dense (minilm)", HYB])]
           .pivot_table(index=["granularity", "method"], columns="category", values="NDCG@10", aggfunc="mean")
           .round(4))
    cnt = df[df.method == "BM25"].groupby(["granularity", "category"]).size().unstack()
    _save(cat, f"{ds}_retrieval_by_category",
          f"{ds}: NDCG@10 by question category (questions per category: "
          + "; ".join(f"{g}: " + ", ".join(f"{k} {int(v)}" for k, v in r.dropna().items())
                      for g, r in cnt.iterrows()) + ")")

    # signals: cross-validated weight, paired test vs. the hybrid
    sig = pd.DataFrame(sig_rows)
    lines, per_q = [], []
    for g in grans:
        sg = sig[sig.granularity == g]
        if sg.empty:
            continue
        picked = []
        for fo in sorted(sg.fold.unique()):
            train = sg[sg.fold != fo].groupby("w")["NDCG@10"].mean()
            w = float(train.idxmax())
            picked.append(sg[(sg.fold == fo) & (sg.w == w)].assign(picked=w))
        cv = pd.concat(picked).set_index("qid").sort_index()
        base = sg[sg.w == 0.0].set_index("qid").loc[cv.index]
        per_q += [{"qid": q, "granularity": g, "category": cv.at[q, "category"], "w_picked": cv.at[q, "picked"],
                   "NDCG@10 hybrid": base.at[q, "NDCG@10"], "NDCG@10 + signal (CV)": cv.at[q, "NDCG@10"]}
                  for q in cv.index]
        for met in ("NDCG@10", "R@10", "MRR"):
            p = paired_permutation_test(cv[met].values, base[met].values)
            lines.append({"granularity": g, "signal": signal, "metric": met,
                          "hybrid": round(base[met].mean(), 4), "+ signal (CV)": round(cv[met].mean(), 4),
                          "diff": round(cv[met].mean() - base[met].mean(), 4), "p": round(p, 4),
                          "weights picked": ", ".join(str(x) for x in sorted(cv.picked.unique()))})
        for catg, sub in cv.groupby("category"):
            b = base.loc[sub.index]
            lines.append({"granularity": g, "signal": signal, "metric": f"NDCG@10 [{catg}, n={len(sub)}]",
                          "hybrid": round(b["NDCG@10"].mean(), 4),
                          "+ signal (CV)": round(sub["NDCG@10"].mean(), 4),
                          "diff": round(sub["NDCG@10"].mean() - b["NDCG@10"].mean(), 4),
                          "p": round(paired_permutation_test(sub["NDCG@10"].values, b["NDCG@10"].values), 4),
                          "weights picked": ""})
    pd.DataFrame(per_q).to_csv(RES / f"{ds}_signal_per_query.csv", index=False)
    st = pd.DataFrame(lines).set_index(["granularity", "metric"])
    _save(st, f"{ds}_signals", f"{ds}: {signal} signal on the BM25 + MiniLM hybrid (weight by cross-validation)")
    sig.groupby(["granularity", "w"])[COLS].mean().round(4).to_csv(RES / f"{ds}_signal_sweep.csv")
    print(tab.to_markdown())
    print(st.to_markdown())


def _save(tab: pd.DataFrame, name: str, title: str) -> None:
    tab.to_csv(RES / f"{name}.csv")
    (RES / f"{name}.md").write_text(f"# {title}\n\n{tab.to_markdown()}\n")


def main(a: argparse.Namespace) -> None:
    RES.mkdir(exist_ok=True)
    if "longmemeval" in a.datasets:
        lme = load_longmemeval(limit=a.limit)
        rnd = random.Random(0)
        fold = {c.user: rnd.randrange(5) for c in lme}
        run_dataset("longmemeval", lme, {"turn": ("turn",), "session": ("session",)}, "recency",
                    lambda user, qid: fold[user])
    if "perltqa" in a.datasets:
        pl = load_perltqa()
        run_dataset("perltqa", pl, {"item": ("profile", "relationship", "event", "dialogue")}, "profile",
                    lambda user, qid: user)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["perltqa", "longmemeval"])
    ap.add_argument("--limit", type=int, default=None, help="LongMemEval: first N questions only (testing)")
    main(ap.parse_args())
