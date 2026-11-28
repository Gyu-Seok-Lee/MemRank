"""Experiment 6: how much does each ranker cost? Build time, index size and query latency.

For each dataset we build every ranker's index over each user's memory, exactly as experiments 1
and 5 do, and time it on this machine (results/efficiency.md records the CPU). Nothing is cached:
dense embeddings are computed fresh here.

  LoCoMo        turns of all 10 conversations, all answerable questions
  LongMemEval   turns and sessions of 20 users (questions picked with seed 0)
  PerLTQA       memory items of all 32 people, up to 50 questions per person (seed 0)

Columns
  build s / user     seconds to index one user's memory (TF-IDF and LSA: projecting the user's
                     memories into a space fitted once on a background sample; that one-off fit is
                     reported in its own row)
  index MB / user    size of the per-user index: pickled object for BM25 / RM3 / QL (token
                     counts and statistics), the document matrix for TF-IDF / LSA / dense
  ms / query         scoring all of one user's memories for a question and sorting them,
                     including encoding the question for the vector methods
  Hybrids add up their two parts plus fusion, which is timed too.
With --reader, it also times the Flan-T5-large reader on 20 questions per dataset with the hybrid's
250-word context (LoCoMo: the top-5 hybrid turns of experiment 2).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memrank.corpora import load_longmemeval, load_perltqa  # noqa: E402
from memrank.memory import load_memories, pack  # noqa: E402
from memrank.retrievers import (BM25, BM25RM3, QLDirichlet, TfidfSpace, VectorSpace,  # noqa: E402
                                dense_available, get_encoder, linear_fusion, rrf)

RES = ROOT / "results"


def users_locomo():
    out = []
    for m in load_memories():
        qs = [q.question for q in m.conv.queries if q.category in (1, 2, 3, 4) and q.evidence]
        out.append(([u.text for u in m.of("turn")], qs))
    return {"LoCoMo (turns)": out}


def users_longmemeval(n_users: int):
    lme = load_longmemeval()
    pick = random.Random(0).sample(lme, n_users)
    return {f"LongMemEval ({g}s)": [([u.text for u in c.of(g) if u.text], [q.question for q in c.queries])
                                    for c in pick] for g in ("turn", "session")}


def users_perltqa(per_user: int):
    rng = random.Random(0)
    out = []
    for c in load_perltqa():
        qs = [q.question for q in c.queries]
        out.append(([u.text for u in c.units if u.text], rng.sample(qs, min(per_user, len(qs)))))
    return {"PerLTQA (items)": out}


def mb(nbytes: int) -> float:
    return nbytes / 2**20


def measure(name: str, users, enc) -> list[dict]:
    rows = []
    background = random.Random(0).sample(sorted({d for docs, _ in users for d in docs}),
                                         min(5000, len({d for docs, _ in users for d in docs})))
    t = time.perf_counter()
    tfidf = TfidfSpace(background)
    t_tfidf = time.perf_counter() - t
    t = time.perf_counter()
    lsa = TfidfSpace(background, lsa_dim=200)
    t_lsa = time.perf_counter() - t
    rows.append({"dataset": name, "method": "TF-IDF space fit (once)", "build s / user": round(t_tfidf, 2)})
    rows.append({"dataset": name, "method": "LSA space fit (once, SVD)", "build s / user": round(t_lsa, 2)})

    acc: dict[str, dict[str, list[float]]] = {}

    def add(m, build=None, size=None, q_ms=None):
        a = acc.setdefault(m, {"build": [], "size": [], "q": []})
        if build is not None:
            a["build"].append(build)
        if size is not None:
            a["size"].append(size)
        if q_ms is not None:
            a["q"].extend(q_ms)

    for docs, qs in users:
        scores = {}
        for m, cls in (("BM25", BM25), ("BM25 + RM3", BM25RM3), ("QL Dirichlet", QLDirichlet)):
            t = time.perf_counter()
            r = cls(docs)
            add(m, build=time.perf_counter() - t, size=len(pickle.dumps(r)))
            lat, S = [], []
            for q in qs:
                t = time.perf_counter()
                s = r.scores(q)
                np.argsort(-s)
                lat.append((time.perf_counter() - t) * 1000)
                S.append(s)
            add(m, q_ms=lat)
            scores[m] = S
        for m, sp in (("TF-IDF cosine", tfidf), ("LSA", lsa)):
            t = time.perf_counter()
            vs = VectorSpace(docs, sp, m)
            add(m, build=time.perf_counter() - t, size=vs.D.nbytes)
            lat, S = [], []
            for q in qs:
                t = time.perf_counter()
                s = vs.D @ vs.encode_queries([q])[0]
                np.argsort(-s)
                lat.append((time.perf_counter() - t) * 1000)
                S.append(s)
            add(m, q_ms=lat)
            scores[m] = S
        for key, e in enc.items():
            m = f"Dense ({key})"
            t = time.perf_counter()
            D = e.encode(docs, batch_size=32, normalize_embeddings=True).astype(np.float32)
            add(m, build=time.perf_counter() - t, size=D.nbytes)
            lat, S = [], []
            for q in qs:
                t = time.perf_counter()
                s = D @ e.encode([q], normalize_embeddings=True)[0]
                np.argsort(-s)
                lat.append((time.perf_counter() - t) * 1000)
                S.append(s)
            add(m, q_ms=lat)
            scores[m] = S
        fuse = [("LSA", "LSA")] + ([("minilm", "Dense (minilm)")] if "minilm" in enc else [])
        for p, other in fuse:
            for label, f in (("RRF", lambda a, b: rrf([a, b])), ("linear a=0.5", lambda a, b: linear_fusion(a, b, 0.5))):
                lat = []
                for i in range(len(qs)):
                    t = time.perf_counter()
                    np.argsort(-f(scores["BM25"][i], scores[other][i]))
                    lat.append((time.perf_counter() - t) * 1000)
                parts = acc["BM25"], acc[other]
                n = len(qs)
                m = f"Hybrid {label} (BM25 + {p})"
                add(m, q_ms=[parts[0]["q"][-n + i] + parts[1]["q"][-n + i] + lat[i] for i in range(n)])
    n_docs = np.mean([len(d) for d, _ in users])
    for m, a in acc.items():
        if a["build"]:
            build, size = float(np.mean(a["build"])), mb(float(np.mean(a["size"])))
        else:  # hybrid: the two indexes it needs
            p = "LSA" if "LSA" in m else "Dense (minilm)"
            build = float(np.mean(acc["BM25"]["build"]) + np.mean(acc[p]["build"]))
            size = mb(float(np.mean(acc["BM25"]["size"]) + np.mean(acc[p]["size"])))
        rows.append({"dataset": name, "method": m, "users": len(users), "memories / user": round(n_docs),
                     "queries": len(a["q"]), "build s / user": round(build, 3),
                     "index MB / user": round(size, 3), "ms / query": round(float(np.mean(a["q"])), 2),
                     "ms / query (p95)": round(float(np.percentile(a["q"], 95)), 2)})
    return rows


def reader_latency(n: int) -> list[dict]:
    from memrank.llm import SYSTEM, SYSTEM_PERSONAL, TURN_HEADER, Backend
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_qa_more import HEADER, questions, render  # noqa: E402
    be = Backend("t5")
    rows = []
    mems = load_memories()
    unit = {(m.conv.conv_id, u.uid): u for m in mems for u in m.units}
    rk = {json.loads(l)["qid"]: json.loads(l)["rankings"] for l in (RES / "rankings_top20.jsonl").open()}
    qs = [q for m in mems for q in m.conv.queries if q.category in (1, 2, 3, 4) and q.evidence and q.qid in rk]
    sample = random.Random(0).sample(qs, n)
    lat = []
    for q in sample:
        ctx = [unit[(q.conv_id, u)].render() for u in rk[q.qid]["Hybrid linear a=0.5 (BM25 + minilm)"][:5]]
        t = time.perf_counter()
        be.answer(q.question, ctx, TURN_HEADER, SYSTEM)
        lat.append(time.perf_counter() - t)
    rows.append({"dataset": "LoCoMo (turns)", "method": "Reader: Flan-T5-large, top-5 hybrid turns",
                 "queries": n, "ms / query": round(1000 * float(np.mean(lat)), 0),
                 "ms / query (p95)": round(1000 * float(np.percentile(lat, 95)), 0)})
    for ds, label in (("longmemeval", "LongMemEval (turns)"), ("perltqa", "PerLTQA (items)")):
        g, items = questions(ds, n)
        lat = []
        for q, by_id, r, _ in items:
            ctx = [render(u, ds) for u in pack([by_id[u] for u in r[f"{g} Hybrid linear a=0.5 (BM25 + minilm)"]], 250)]
            t = time.perf_counter()
            be.answer(q.question, ctx, HEADER[ds], SYSTEM_PERSONAL)
            lat.append(time.perf_counter() - t)
        rows.append({"dataset": label, "method": "Reader: Flan-T5-large, 250-word hybrid context",
                     "queries": n, "ms / query": round(1000 * float(np.mean(lat)), 0),
                     "ms / query (p95)": round(1000 * float(np.percentile(lat, 95)), 0)})
    return rows


def main(a: argparse.Namespace) -> None:
    enc = {k: get_encoder(k) for k in ("minilm", "glove") if dense_available(k)}
    for e in enc.values():  # warm up so model loading is not counted
        e.encode(["warm up"], normalize_embeddings=True)
    rows = []
    for name, users in {**users_locomo(), **users_longmemeval(a.lme_users), **users_perltqa(a.perltqa_q)}.items():
        print(f"[{name}] {len(users)} users", flush=True)
        rows += measure(name, users, enc)
    if a.reader:
        rows += reader_latency(a.reader_n)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "efficiency.csv", index=False)
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():  # the CPU's model name on Linux
        cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")), cpu)
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30 if hasattr(os, "sysconf") else float("nan")
    md = [f"# Efficiency on one machine ({cpu}, {os.cpu_count()} cores, {ram:.1f} GiB RAM, no GPU, single process)\n",
          "Per-user build time and index size, and per-query latency (mean and 95th percentile). "
          "Hybrids need both indexes, so their build time and size are the sum of their parts.\n"]
    for name, sub in df.groupby("dataset", sort=False):
        md += [f"## {name}\n", sub.drop(columns="dataset").dropna(axis=1, how="all").to_markdown(index=False), ""]
    (RES / "efficiency.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lme-users", type=int, default=20)
    ap.add_argument("--perltqa-q", type=int, default=50, help="questions timed per PerLTQA person")
    ap.add_argument("--reader", action="store_true", help="also time the Flan-T5 reader")
    ap.add_argument("--reader-n", type=int, default=20)
    main(ap.parse_args())
