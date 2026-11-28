"""Paper-style (booktabs) tables for the slides, built only from files already in results/.

New numbers computed here: paired permutation tests of every ranker against BM25 for the main
retrieval table (10,000 sign flips, memrank.metrics.paired_permutation_test, seed 0), with a Holm
correction over the 10 rankers within each column. Everything else is copied from existing tables.

Writes results/tables/*.csv and *.tex.   Run:  python3 scripts/slide_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from memrank.metrics import paired_permutation_test  # noqa: E402

RES = ROOT / "results"
OUT = RES / "tables"
OUT.mkdir(exist_ok=True)

RANKERS = [  # (group, name in results, short label)
    ("Lexical", "BM25", "BM25"),
    ("Lexical", "BM25 + RM3", "BM25 + RM3"),
    ("Lexical", "QL Dirichlet", "QL (Dirichlet)"),
    ("Vector space", "TF-IDF cosine", "TF-IDF"),
    ("Vector space", "LSA", "LSA"),
    ("Vector space", "Dense (glove)", "GloVe avg."),
    ("Dense", "Dense (minilm)", "MiniLM"),
    ("Hybrid", "Hybrid RRF (BM25 + LSA)", "RRF (BM25, LSA)"),
    ("Hybrid", "Hybrid linear a=0.5 (BM25 + LSA)", "Linear (BM25, LSA)"),
    ("Hybrid", "Hybrid RRF (BM25 + minilm)", "RRF (BM25, MiniLM)"),
    ("Hybrid", "Hybrid linear a=0.5 (BM25 + minilm)", "Linear (BM25, MiniLM)"),
]


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * ps[idx])
        adj[idx] = min(1.0, run)
    return adj


def load_cols():
    loc = pd.read_csv(RES / "retrieval_per_query.csv")
    loc = loc[loc.setting == "text+caption"]
    lme = pd.read_csv(RES / "longmemeval_per_query.csv")
    lme = lme[lme.granularity == "turn"]
    per = pd.read_csv(RES / "perltqa_per_query.csv")
    per = per[per.granularity == "item"]
    cols = [("LoCoMo", "R@10", loc), ("LoCoMo", "NDCG@10", loc), ("LoCoMo", "MRR", loc),
            ("LongMemEval", "R@10", lme), ("LongMemEval", "NDCG@10", lme),
            ("PerLTQA", "R@10", per), ("PerLTQA", "NDCG@10", per)]
    return cols


def main_table():
    rows = []
    for ds, metric, df in load_cols():
        piv = df.pivot_table(index="qid", columns="method", values=metric)
        base = piv["BM25"].to_numpy()
        ps, diffs = [], []
        for _, name, _ in RANKERS[1:]:
            v = piv[name].to_numpy()
            ps.append(paired_permutation_test(v, base))
            diffs.append(float(np.mean(v - base)))
        adj = holm(ps)
        for (g, name, lab) in RANKERS:
            v = float(piv[name].mean())
            if name == "BM25":
                p = h = np.nan
                d = 0.0
            else:
                i = [r[1] for r in RANKERS[1:]].index(name)
                p, h, d = ps[i], adj[i], diffs[i]
            rows.append(dict(dataset=ds, metric=metric, group=g, ranker=lab, queries=len(piv), mean=v,
                             diff_vs_bm25=d, p=p, holm=h))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "retrieval_main_sig.csv", index=False)
    return t


def fmt(v, nd=3):
    return f"{v:.{nd}f}".lstrip("0") if v < 1 else f"{v:.{nd}f}"


def main_tex(t):
    cols = list(dict.fromkeys(zip(t.dataset, t.metric)))
    lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
             r" & & \multicolumn{3}{c}{LoCoMo} & \multicolumn{2}{c}{LongMemEval-S} & \multicolumn{2}{c}{PerLTQA} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Type & Ranker & " + " & ".join(m for _, m in cols) + r" \\", r"\midrule"]
    last_g = None
    for g, _, lab in RANKERS:
        cells = []
        for ds, m in cols:
            col = t[(t.dataset == ds) & (t.metric == m)]
            vals = col.set_index("ranker")["mean"]
            # rank on the values as printed (3 decimals) so that ties look like ties
            order = vals.round(3).sort_values(ascending=False)
            best = order.iloc[0]
            second = order[order < best].iloc[0]
            r = col.set_index("ranker").loc[lab]
            s = fmt(r["mean"])
            v = round(r["mean"], 3)
            if v == best:
                s = r"\textbf{" + s + "}"
            elif v == second:
                s = r"\underline{" + s + "}"
            if lab != "BM25" and r["holm"] < 0.05 and r["diff_vs_bm25"] > 0:
                s += r"$^\dagger$"
            cells.append(s)
        gl = g if g != last_g else ""
        if g != last_g and last_g is not None:
            lines.append(r"\midrule")
        last_g = g
        lines.append(f"{gl} & {lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Evidence retrieval. LoCoMo: 1{,}982 questions, turns with image captions; "
              r"LongMemEval-S: 470 questions, turn level; PerLTQA: 8{,}588 questions, memory items. "
              r"Best in bold, second underlined. $^\dagger$: better than BM25, paired permutation test "
              r"(10{,}000 sign flips), Holm-corrected over the 10 rankers in each column, $p<0.05$.}",
              r"\label{tab:retrieval}", r"\end{table}"]
    (OUT / "retrieval_main.tex").write_text("\n".join(lines) + "\n")


READER_NAMES = {"flan-t5-large": "Flan-T5-large"}


def _mark(vals, v, nd=3):
    """Bold the best and underline the second-best value of a column (on the printed values)."""
    ranked = sorted({round(x, nd) for x in vals}, reverse=True)
    s = f"{v:.{nd}f}"
    if round(v, nd) == ranked[0]:
        return r"\textbf{" + s + "}"
    if len(ranked) > 1 and round(v, nd) == ranked[1]:
        return r"\underline{" + s + "}"
    return s


def readers_tex():
    s = pd.read_csv(RES / "readers" / "summary.csv", index_col=[0, 1])
    tests = pd.read_csv(RES / "readers" / "tests.csv")
    lines = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lccccc}", r"\toprule",
             r"Reader & None & BM25 turns & Hybrid turns & Mixed (ours) & Gold \\", r"\midrule"]
    for score in ("judge", "F1", "EM"):
        lines.append(r"\multicolumn{6}{l}{\textit{" + {"judge": "LLM-judge accuracy", "F1": "Token F1",
                                                          "EM": "Exact match"}[score] + r"}} \\")
        for rd in s.index.get_level_values(0).unique():
            r = s.loc[rd][score]
            conds = ["No memory", "BM25 turns", "Hybrid turns", "Mixed memory"]
            cells = [_mark([r[c] for c in conds], r[c]) for c in conds]
            t = tests[(tests.reader == rd) & (tests.comparison == "Mixed memory vs Hybrid turns") & (tests.score == score)]
            if len(t) and t.iloc[0].holm < 0.05 and t.iloc[0]["diff"] > 0:
                cells[3] += r"$^\dagger$"
            cells.append(r"\textcolor{gray}{%.3f}" % r["Gold evidence"])
            lines.append(f"{READER_NAMES.get(rd, rd)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Answers of five readers (Flan-T5 and the two Llama-3.2 models on CPU, Llama-3-8B and Qwen2.5-7B on GPU) "
              r"on the same 500 LoCoMo questions (stratified, seed 0), "
              r"same $\sim$150-word budget. Best retrieval condition in bold, second underlined; gold evidence (grey) is an "
              r"upper bound, not a system. $^\dagger$: better than hybrid turns, paired permutation test (10{,}000 sign flips), "
              r"Holm-corrected over all 60 reader tests, $p<0.05$ (results/readers/tests.csv). GPU-reader judge scores were not audited by hand.}", r"\label{tab:readers}", r"\end{table}"]
    (OUT / "readers.tex").write_text("\n".join(lines) + "\n")


UNIT_ROWS = [  # (condition in the csv, label, is a retrieved system)
    ("No memory", r"\textit{No memory}", False),
    ("Top-5 Hybrid linear a=0.5 (BM25 + minilm)", "Turns (top 5)", True),
    ("Same budget: fact hybrid", "Facts", True),
    ("Same budget: summary hybrid", "Session summaries", True),
    ("Same budget: turn+fact hybrid", "Turns + facts", True),
    ("Same budget: mixed hybrid", "Turns + facts + summaries (ours)", True),
    ("Same budget: turn hybrid + profile (CV on 1-4)", "Turns + profile signal", True),
    ("Oracle evidence", r"\textit{Gold evidence turns}", False),
]


def units_tex():
    """Answer F1 by memory unit at the same word budget (Flan-T5-large, 1,536 answerable LoCoMo questions).
    Daggers: paired permutation test against top-5 turns on per-question F1, Holm over the 5 other rows."""
    q = pd.read_csv(RES / "qa_memory_per_question_t5_flan-t5-large.csv")
    piv = q.pivot_table(index="condition", columns="category", values="F1", aggfunc="mean")
    allf = q.groupby("condition").F1.mean()
    words = q.groupby("condition").words.mean()
    base = UNIT_ROWS[1][0]
    wide = q.pivot_table(index="qid", columns="condition", values="F1")
    others = [r[0] for r in UNIT_ROWS if r[2] and r[0] != base]
    ps = [paired_permutation_test(wide[c].values, wide[base].values) for c in others]
    adj = dict(zip(others, holm(ps)))
    sysrows = [r[0] for r in UNIT_ROWS if r[2]]
    cats = [1, 2, 3, 4]
    lines = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lccccc c}", r"\toprule",
             r" & \multicolumn{4}{c}{F1 by question type} & & \\", r"\cmidrule(lr){2-5}",
             r"Memory units & Multi-hop & Temporal & Open-dom. & Single-hop & All F1 & Words \\", r"\midrule"]
    for cond, lab, is_sys in UNIT_ROWS:
        if cond == "Oracle evidence":
            lines.append(r"\midrule")
        cells = []
        for k in cats:
            v = piv.loc[cond, k]
            cells.append(_mark([piv.loc[c, k] for c in sysrows], v) if is_sys else r"\textcolor{gray}{%.3f}" % v)
        v = allf[cond]
        cell = _mark([allf[c] for c in sysrows], v) if is_sys else r"\textcolor{gray}{%.3f}" % v
        if cond in adj and adj[cond] < 0.05 and v > allf[base]:
            cell += r"$^\dagger$"
        cells.append(cell)
        cells.append(f"{words[cond]:.0f}")
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
        if cond == "No memory":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Answer F1 (Flan-T5-large) when the index holds different memory units, all ranked by the hybrid and "
              r"cut to the same word budget as the top-5 hybrid turns; 1{,}536 answerable LoCoMo questions. Best in bold, "
              r"second underlined. $^\dagger$: better than turns, paired permutation test (10{,}000 sign flips), Holm over the "
              r"five other rows, $p<0.05$. No sweep over budgets was run.}", r"\label{tab:units}", r"\end{table}"]
    (OUT / "memory_units.tex").write_text("\n".join(lines) + "\n")
    return dict(zip(others, ps)), adj


def ablations_tex():
    a = pd.read_csv(RES / "ablations.csv")
    lines = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{llcccc}", r"\toprule",
             r"Ablation & Metric & Full & Ablated & $\Delta$ & $p$ \\", r"\midrule"]
    last = None
    for _, r in a.iterrows():
        if last is not None and r["group"] != last:
            lines.append(r"\midrule")
        last = r["group"]
        p = "$<$0.001" if r["p"] < 0.001 else f"{r['p']:.2f}"
        lines.append(f"{r['ablation']} & {r['metric']} & {r['reference']:.3f} & {r['ablated']:.3f} & "
                     f"{r['change']:+.3f} & {p} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\caption{One part removed or swapped at a time "
              r"(results/ablations.md).}", r"\end{table}"]
    (OUT / "ablations.tex").write_text("\n".join(lines) + "\n")


def lambda_beta_grid():
    """Mean NDCG@10 for every (lambda, beta) of the signal sweep: LoCoMo turns, hybrid ranker,
    the 1,536 answerable questions (categories 1-4). Also written: how often leave-one-conversation-out
    CV picked each value (memory_signal_cv_choices.csv)."""
    d = pd.read_csv(RES / "memory_signal_sweep.csv")
    t = d[(d.granularity == "turn") & (d.category != 5)]
    g = t.groupby(["lam", "beta"]).agg(questions=("qid", "nunique"), ndcg10=("NDCG@10", "mean"),
                                       r10=("R@10", "mean")).reset_index()
    base = g[(g.lam == 0) & (g.beta == 0)].ndcg10.iloc[0]
    g["delta_ndcg10"] = g.ndcg10 - base
    g.to_csv(OUT / "lambda_beta_turn_answerable.csv", index=False)


if __name__ == "__main__":
    t = main_table()
    main_tex(t)
    readers_tex()
    units_tex()
    ablations_tex()
    lambda_beta_grid()
    print(t.pivot_table(index="ranker", columns=["dataset", "metric"], values="mean").round(4).to_string())
    print(t[t.holm < 0.05][["dataset", "metric", "ranker", "diff_vs_bm25", "holm"]].to_string())
