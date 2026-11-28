"""Result tables and charts for the MemRank deck (the slides, and extra figures used in docs/).

    python3 figs_results.py OUT_DIR [name ...]

Every number drawn here is read from a file in results/ through nums.N / nums.K (or recorded as a
design constant through tick / S), so scripts/check_numbers.py can trace it. No emoji in charts or
tables; in charts, purple marks MemRank's configuration only, grays are baselines (see svgkit and README).
"""
from __future__ import annotations

import math
import sys

import pandas as pd

from figcommon import *  # noqa: F401,F403
from figcommon import nums, tick, note, M, sub, fit_words
from plotkit import (Axes, Table, colorbar, ramp, lerp, luminance, marker_at, spread_labels, SEQ, DIV_POS,
                     DIV_NEG, GRID, AX, SERIES_STYLE)

RES = nums.RES
RET = "tables/retrieval_main_sig.csv"
BT = "tables/baseline_tests.csv"
READ = "readers/summary.csv"
RT = "readers/tests.csv"
QAM = "qa_memory_summary_t5_flan-t5-large.csv"
ABL = "ablations.csv"
ACI = "ablation_ci.csv"
SIG = "memory_significance.md"
LMS = "longmemeval_signals.csv"
DAGGER = "†"


def marks(vals, higher=True):
    """Paper-table marks for shown values: bold the best, underline the second best (ties share a mark)."""
    num = [float(str(v).replace("%", "").replace("−", "-")) for v in vals]
    order = sorted(set(num), reverse=higher)
    out = []
    for v in num:
        if v == order[0]:
            out.append({"bold": True})
        elif len(order) > 1 and v == order[1]:
            out.append({"underline": True})
        else:
            out.append({})
    return out


def mark_note(c, x, y, rest="", best="best", second="second best"):
    """Caption under a paper table: 'Bold: best; underline: second best' + rest (serif, muted)."""
    head = [("Bold", {"weight": 700}), (f": {best}; ", {})]
    c.rich(x, y, head + [("underline", {}), (f": {second}" + (f"; {rest}" if rest else "."), {})],
           size=FS_S, family=SERIF, color=MUTED)
    x0 = x + c.rich_width(head, FS_S, SERIF)
    x1 = x0 + c.rich_width([("underline", {})], FS_S, SERIF)
    c.line(x0, y + 2.6, x1, y + 2.6, stroke=MUTED, sw=SW_HAIR, cap="butt")




def p3(v):
    return nums.fmt(v, "p3")


def dag(p):
    return DAGGER if p < 0.05 else ""


# ======================================================================== setup
def _datasets_table(c, y0):
    """Datasets table (shared by tab_setup and the slide table)."""
    t = Table(c, 0, y0, [130, 150, 150, 190, 260], ["l", "r", "r", "l", "l"], size=FS_M)
    t.toprule()
    t.row(["", ("retrieval questions", {"align": "r"}), ("memories / user", {"align": "r"}), "memory unit",
           "questions read by a reader"], size=FS_S)
    t.midrule()
    loco_q = N(RET, {"dataset": "LoCoMo", "metric": "R@10", "ranker": "BM25"}, "queries", "int")
    lme_q = N(RET, {"dataset": "LongMemEval", "metric": "R@10", "ranker": "BM25"}, "queries", "int")
    per_q = N(RET, {"dataset": "PerLTQA", "metric": "R@10", "ranker": "BM25"}, "queries", "int")
    lm = f"{K('units_per_user_turn', 'int')} turns"
    lmx = sum(float(nums.value("slide_numbers.csv", {"key": f"units_per_user_{u}"}, "value"))
              for u in ("turn", "fact", "summary"))
    K("units_per_user_fact", "int")
    K("units_per_user_summary", "int")
    cs = "more_corpus_stats.csv"   # full-data means over all users (efficiency.csv only times 20 histories)
    lmm = N(cs, {"dataset": "longmemeval", "kind": "turn"}, "units_per_user", "int") + " turns"
    pm = N(cs, {"dataset": "perltqa", "kind": "all"}, "units_per_user", "int") + " items"
    nusers = K("locomo_users")
    t.row(["LoCoMo", loco_q, lm, "turn, fact, summary",
           f"{K('answerable_questions')} (Flan-T5); {K('readers_questions')} ({K('readers_n')} readers)"])
    t.row(["", "", (f"{S(nums.fmt(lmx, 'int'), 'sum of units_per_user_turn, _fact and _summary (results/slide_numbers.csv)')} units, mixed", {"color": MUTED}), "", ""], size=FS_S)
    t.row(["LongMemEval", lme_q, lmm, "turn, session",
           f"{K('longmemeval_reader_questions')} (Flan-T5)"])
    perq = N("qa_more_summary_t5_flan-t5-large.md", {"_section": "perltqa", "condition": "Hybrid"}, "F1", "p3")
    per_n = K("perltqa_reader_questions")
    t.row(["PerLTQA", per_q, pm, "memory item", f"{per_n} (Flan-T5)"])
    t.bottomrule()
    return t, nusers



def fig_tab_datasets():
    """Slide table: the three datasets, nothing else."""
    at("fig:tab_datasets")
    c = Canvas(880, 220)
    t, _ = _datasets_table(c, 4)
    c.h = t.cy + 4
    return c



def fig_tab_setup():
    """Datasets and test protocol."""
    at("fig:tab_setup")
    W = 880
    c = Canvas(W, 400)
    c.text(0, 18, "Three personal-memory datasets", size=FS_L, weight=700)
    t, nusers = _datasets_table(c, 34)
    y = t.cy + 20
    note(c, 0, y, f"Per-user means. LoCoMo has {nusers} users (one long two-person chat each). Relevance: the "
         "evidence turns each dataset gives; a LoCoMo fact or summary is relevant when it was built from an "
         "evidence turn. MSC, planned in the proposal, has no evidence labels.", width=W, color=INK, size=FS_S)
    y += 52
    c.text(0, y, "Models and settings", size=FS_L, weight=700)
    y += 8
    sets = [
        ("Rankers", f"BM25 k₁ = {S('1.2', 'BM25 default (memrank/retrievers.py)')}, b = {S('0.75', 'BM25 default')}; "
                    f"RM3 {S('5', 'RM3 feedback turns')} turns, {S('10', 'RM3 terms')} terms, weight "
                    f"{S('0.6', 'RM3 original-query weight')}; QL Dirichlet μ = {S('50', 'QL mu')}; MiniLM = "
                    "all-MiniLM-L6-v2. Tuned rows: leave-one-user-out CV on LoCoMo."),
        ("Readers", f"greedy decoding, at most {S('32', 'max_new_tokens (memrank/llm.py)')} new tokens. Budget B: "
                    f"LoCoMo per question (mean {N(QAM, 'Top-5 Hybrid linear a=0.5 (BM25 + minilm)', 'words', 'f0')} words); LongMemEval and PerLTQA "
                    f"{S('250', 'word budget on LongMemEval and PerLTQA (run_qa_more.py)')} words."),
    ]
    for head, body in sets:
        y += 20
        c.rich(0, y, [(head, {"weight": 700})], size=FS_S)
        n = c.para(80, y, body, W - 80, size=FS_S, lh=1.35)
        y += (n - 1) * FS_S * 1.35
    y += 30
    c.text(0, y, "How we compare", size=FS_L, weight=700)
    y += 14
    cells = [
        ("Paired test", f"sign-flip permutation, {S('10,000', 'permutation count')} flips per comparison"),
        ("Holm", f"{DAGGER}: Holm p < {S('.05', 'significance level')} within the table's family "
                 f"(readers: {K('readers_holm_family')} tests)"),
        ("Adversarial", "LoCoMo category 5 asks about things nobody said; kept in retrieval"),
        ("Hardware", f"one {S('4', 'CPU cores, efficiency.md header')}-core Xeon CPU; the "
                     f"{S('8B and 7B', 'reader model sizes (names)')} readers on one A100 GPU"),
    ]
    cw = (W - 3 * 16) / 4
    hmax = 0
    for k, (head, body) in enumerate(cells):
        x = k * (cw + 16)
        c.line(x, y, x + cw, y, stroke=INK, sw=SW_LINE, cap="butt")
        c.text(x, y + 20, head, size=FS_S, weight=700)
        n = c.para(x, y + 38, body, cw, size=FS_S, lh=1.35)
        hmax = max(hmax, 38 + (n - 1) * FS_S * 1.35)
    c.h = y + hmax + 2
    return c


# ===================================================================== retrieval
SHORT = [("BM25", "BM25"), ("BM25 + RM3", "BM25 + RM3"), ("QL (Dirichlet)", "Query likelihood"),
         ("TF-IDF", "TF-IDF"), ("MiniLM", "MiniLM (dense)"), ("Linear (BM25, MiniLM)", "Hybrid BM25 + MiniLM")]
FULL = [("BM25", "BM25"), ("BM25 + RM3", "BM25 + RM3"), ("QL (Dirichlet)", "Query likelihood"),
        ("TF-IDF", "TF-IDF"), ("LSA", "LSA"), ("GloVe avg.", "GloVe average"), ("MiniLM", "MiniLM (dense)"),
        ("RRF (BM25, LSA)", "RRF BM25 + LSA"), ("Linear (BM25, LSA)", "Linear BM25 + LSA"),
        ("RRF (BM25, MiniLM)", "RRF BM25 + MiniLM"), ("Linear (BM25, MiniLM)", "Hybrid BM25 + MiniLM")]
DS = ["LoCoMo", "LongMemEval", "PerLTQA"]
MET = ["R@10", "NDCG@10"]
OURS_RANKER = "Linear (BM25, MiniLM)"


def _retrieval_table(c, x, y, rows, tuned, size=FS_M, rowh=None, metrics=MET):
    """Booktabs table: rows = [(ranker id, label)], tuned = include the CV-tuned LoCoMo rows."""
    raw = pd.read_csv(RES / RET)
    cols = [(d, m) for d in DS for m in metrics]
    vals = {}
    for r, _ in rows:
        for d, m in cols:
            vals[(r, d, m)] = float(raw[(raw.ranker == r) & (raw.dataset == d) & (raw.metric == m)]["mean"].iloc[0])
    tuned_rows = []
    if tuned:
        bt = pd.read_csv(RES / BT)
        for key, lab in [("BM25 + RM3, CV-tuned", "BM25 + RM3, tuned"),
                         ("Linear (tuned BM25, MiniLM)", "Hybrid, tuned BM25")]:
            tuned_rows.append((key, lab))
            for m in metrics:
                v = bt[(bt.dataset == "LoCoMo") & (bt.metric == m) & (bt.compared == key) & (bt.role == "tuned")]
                vals[(key, "LoCoMo", m)] = float(v["value"].iloc[0])
    allr = [r for r, _ in rows] + [r for r, _ in tuned_rows]
    rank = {}
    for d, m in cols:
        vs = sorted({round(vals[(r, d, m)], 3) for r in allr if (r, d, m) in vals}, reverse=True)
        rank[(d, m)] = vs
    lw = 220 if size == FS_M else 200
    cw = 110 if size == FS_M else 113
    t = Table(c, x, y, [lw] + [cw] * len(cols), ["l"] + ["r"] * len(cols), size=size, rowh=rowh)
    t.toprule()
    t.span_header([(1 + i * len(metrics), len(metrics) + i * len(metrics), d) for i, d in enumerate(DS)],
                  size=size)
    t.row([""] + [(m, {"align": "r"}) for _, m in cols], size=FS_S)
    t.midrule()

    def cells(r, src_key):
        out = []
        for d, m in cols:
            if (r, d, m) not in vals:
                out.append(("–", {"color": FAINT}))
                continue
            v = vals[(r, d, m)]
            if src_key == "ret":
                s = N(RET, {"dataset": d, "metric": m, "ranker": r}, "mean", "p3")
                h = float(raw[(raw.ranker == r) & (raw.dataset == d) & (raw.metric == m)]["holm"].iloc[0]) \
                    if r != "BM25" else 1.0
                sup = DAGGER if h < 0.05 else None
            else:
                s = N(BT, {"dataset": d, "metric": m, "compared": r, "role": "tuned"}, "value", "p3")
                sup = None
            st = {}
            if round(v, 3) == rank[(d, m)][0]:
                st["bold"] = True
            elif len(rank[(d, m)]) > 1 and round(v, 3) == rank[(d, m)][1]:
                st["underline"] = True
            if sup:
                st["sup"] = sup
            out.append((s, st))
        return out

    for r, lab in rows:
        ours = r == OURS_RANKER
        t.row([lab] + cells(r, "ret"))
    if tuned_rows:
        t.midrule()
        t.group("Weights tuned by leave-one-conversation-out CV (LoCoMo only)")
        for r, lab in tuned_rows:
            t.row([lab] + cells(r, "bt"))
    t.bottomrule()
    return t


def fig_tab_retrieval_short():
    at("fig:tab_retrieval_short")
    W = 880
    c = Canvas(W, 420)
    t = _retrieval_table(c, 0, 4, SHORT, tuned=True)
    y = t.cy + 22
    bm = N(BT, {"dataset": "LoCoMo", "metric": "R@10", "compared": "BM25 + RM3, CV-tuned", "role": "tuned"},
           "diff", "d3")
    bp = N(BT, {"dataset": "LoCoMo", "metric": "R@10", "compared": "BM25 + RM3, CV-tuned", "role": "tuned"},
           "p", "pval")
    nm = N(BT, {"dataset": "LoCoMo", "metric": "NDCG@10", "compared": "BM25 + RM3, CV-tuned", "role": "tuned"},
           "diff", "d3")
    npv = N(BT, {"dataset": "LoCoMo", "metric": "NDCG@10", "compared": "BM25 + RM3, CV-tuned", "role": "tuned"},
            "p", "pval")
    tn = N(BT, {"dataset": "LoCoMo", "metric": "NDCG@10", "compared": "BM25 + RM3, CV-tuned",
                "role": "tuned hybrid vs tuned RM3"}, "diff", "d3")
    tp = N(BT, {"dataset": "LoCoMo", "metric": "NDCG@10", "compared": "BM25 + RM3, CV-tuned",
                "role": "tuned hybrid vs tuned RM3"}, "p", "pval")
    def bt(d, m, comp, col, f, role="runner-up (default settings)"):
        return N(BT, {"dataset": d, "metric": m, "compared": comp, "role": role}, col, f)

    lines = [
        [("Bold", {"weight": 700}), (" best in each column; ", {}), (DAGGER, {}),
         (f" differs from BM25 (Holm p < {S('.05', 'significance level')}, either direction). All rows rank turns; the "
          "mixed index is judged by its answers.", {})],
        [("LoCoMo: default hybrid vs tuned RM3, R@10 ", {}), (f"{bm} (p = {bp})", {"weight": 600}),
         (", NDCG@10 ", {}), (f"{nm} (p = {npv})", {"weight": 600}), (": a tie. Tuned hybrid vs tuned RM3: ", {}),
         (f"{tn} NDCG@10 (p {tp if tp.startswith('<') else '= ' + tp})", {"weight": 600}), (".", {})],
        [("Per user, the hybrid beats BM25 for ", {}),
         (bt("LoCoMo users", "R@10", "BM25", "users_improved", "int", "user level"), {"weight": 600}),
         (f" of {S('10', 'LoCoMo conversations (users)')} users on R@10 (p = ", {}),
         (bt("LoCoMo users", "R@10", "BM25", "p", "pval", "user level"), {"weight": 600}),
         (", sign flips over users).", {})],
        [("LongMemEval: ties TF-IDF (p = ", {}), (bt("LongMemEval", "R@10", "TF-IDF", "p", "p2"), {"weight": 600}),
         (" and ", {}), (bt("LongMemEval", "NDCG@10", "TF-IDF", "p", "p2"), {"weight": 600}),
         ("). PerLTQA: below BM25 on R@10 by ", {}), (bt("PerLTQA", "R@10", "BM25", "diff", "d3"), {"weight": 600}),
         (" (p = ", {}), (bt("PerLTQA", "R@10", "BM25", "p", "p2"), {"weight": 600}), (").", {})],
    ]
    for ln in lines:
        c.rich(0, y, ln, size=FS_S, color=MUTED)
        y += 19
    c.h = y
    return c


def fig_tab_retrieval_main():
    """Slide table: the six default rankers only, bold = best of these rows."""
    at("fig:tab_retrieval_main")
    c = Canvas(880, 300)
    t = _retrieval_table(c, 0, 4, SHORT, tuned=False)
    y = t.cy + 20
    mark_note(c, 0, y, f"{DAGGER}: differs from BM25, Holm p < {S('.05', 'significance level')}.",
              best="best in each column")
    c.h = y + 6
    return c


def fig_tab_retrieval_full():
    at("fig:tab_retrieval_full")
    c = Canvas(880, 520)
    t = _retrieval_table(c, 0, 4, FULL, tuned=False, size=FS_S, rowh=22)
    y = t.cy + 20
    c.rich(0, y, [("Bold", {"weight": 700}), (" best per column; ", {}), (DAGGER, {}),
                  (f" differs from BM25, Holm p < {S('.05', 'significance level')}.", {})], size=FS_S, color=MUTED)
    c.text(0, y + 18, "LoCoMo turns with image captions; LongMemEval turns; PerLTQA memory items.", size=FS_S,
           color=MUTED)
    c.h = y + 26
    return c


RK = [("Hybrid linear a=0.5 (BM25 + minilm)", "Hybrid", OURS, SW_EMPH, "o"),
      ("BM25 + RM3", "BM25 + RM3", INK, SW_LINE, "s"),
      ("BM25", "BM25", MUTED, SW_LINE, "d"),
      ("QL Dirichlet", "Query likelihood", MUTED, SW_LINE, "t"),
      ("Hybrid RRF (BM25 + minilm)", "RRF BM25 + MiniLM", FAINT, SW_LINE, "w"),
      ("Dense (minilm)", "MiniLM", FAINT, SW_LINE, "o")]


def fig_recall_k():
    at("fig:recall_k")
    W, H = 880, 404
    c = Canvas(W, H)
    d = pd.read_csv(RES / "recall_at_k_curve.csv")
    ax = Axes(c, 60, 10, 600, 344, (0.5, 20.5), (0.14, 0.82))
    xt = [1, 5, 10, 15, 20]
    yt = [0.2, 0.4, 0.6, 0.8]
    ax.frame(xt, yt, xfmt=lambda v: tick(v), yfmt=lambda v: tick(v, lambda q: nums.fmt(q, "p1")),
             xlabel="k (memories returned)", ylabel="Recall@k (LoCoMo)", ylabel_dx=40)
    # reader budget
    x5 = ax.X(5)
    c.line(x5, ax.y, x5, ax.y + ax.h, stroke=FAINT, sw=SW_HAIR, dash="4 3", cap="butt")
    c.text(x5 + 6, ax.y + ax.h - 10, "the reader sees the top 5", size=FS_S, color=MUTED)
    ends = []
    for key, lab, col, sw, shape in reversed(RK):
        s_ = d[d.method == key].sort_values("k")
        r = 3.4 if lab == "Hybrid" else 2.8
        ax.line(s_.k.tolist(), s_.recall.tolist(), col, sw=sw, r=r, shape=shape)
        ends.append((ax.Y(float(s_.recall.iloc[-1])), lab, col, r, shape))
    # direct labels at the line ends (k = 20); BM25 and query likelihood overlap, so they share one label
    ends = ends[::-1]
    pair = [e for e in ends if e[1] in ("BM25", "Query likelihood")]
    ends = [e for e in ends if e[1] not in ("BM25", "Query likelihood")]
    ends.insert(2, (sum(e[0] for e in pair) / 2, "BM25 / query likelihood", MUTED, 0, ""))
    ys = spread_labels([e[0] for e in ends], 17)
    xe = ax.X(20)
    for (y0, lab, col, r, shape), yl in zip(ends, ys):
        lx = ax.x + ax.w + 22
        c.line(xe + 6, y0, lx - 4, yl, stroke=FAINT, sw=SW_HAIR, cap="butt")
        c.text(lx, yl + 4.3, lab, size=FS_S, weight=700 if lab == "Hybrid" else 500,
               color=OURS if lab == "Hybrid" else (INK if col == INK else MUTED))
    # values at k = 10 for the hybrid and BM25, labelled at their points
    S("10", "k")
    hv = N("recall_at_k_curve.csv", {"method": RK[0][0], "k": 10}, "recall", "p3")
    bv = N("recall_at_k_curve.csv", {"method": "BM25", "k": 10}, "recall", "p3")
    x10 = ax.X(10)
    yh, yb = ax.Y(float(hv)), ax.Y(float(bv))
    c.line(x10, yh - 5, x10 - 18, yh - 30, stroke=OURS, sw=SW_HAIR)
    c.text(x10 - 20, yh - 34, f"hybrid {hv}", size=FS_S, weight=700, color=OURS, anchor="end")
    c.line(x10, yb + 5, x10 + 18, yb + 44, stroke=MUTED, sw=SW_HAIR)
    c.text(x10 + 20, yb + 56, f"BM25 {bv}", size=FS_S, weight=600, color=MUTED)
    c.text(x10 + 20, yb + 72, "at k = 10", size=FS_S, color=MUTED)
    return c


# ======================================================================= answers
CONDS = ["No memory", "BM25 turns", "Hybrid turns", "Mixed memory", "Gold evidence"]
COND_LAB = [["No", "memory"], ["BM25", "turns"], ["Hybrid", "turns"], ["MemRank", "(mixed)"], ["Gold", "evidence"]]
READERS = [("flan-t5-large", "Flan-T5-large"), ("Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct"),
           ("Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
           ("Meta-Llama-3-8B-Instruct", "Llama-3-8B-Instruct"), ("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct")]
N_CPU = 3   # the first three readers ran on the project's CPU, the last two on one A100 GPU in fp16


def judge_color(v):
    return ramp(SEQ, v / 0.65)


def fig_tab_readers():
    """Slide table: judge accuracy and token F1 for 5 readers x 5 conditions (paper style, no shading)."""
    at("fig:tab_readers")
    s = pd.read_csv(RES / READ, header=0)
    tests = pd.read_csv(RES / RT)
    W = 880
    c = Canvas(W, 360)
    lw, sw = 180, 70
    t = Table(c, 0, 4, [lw] + [sw] * 10, ["l"] + ["r"] * 10, size=FS_S + 1)
    t.toprule()
    names = ["No memory", "BM25 turns", "Hybrid turns", "MemRank", "Gold evidence"]
    t.span_header([(1 + 2 * j, 2 + 2 * j, n) for j, n in enumerate(names)], size=FS_S + 1)
    t.row([("reader", {"align": "l"})] + [(h, {"align": "r"}) for _ in names for h in ("judge", "F1")], size=FS_S)
    t.midrule()
    for i, (rid, rlab) in enumerate(READERS):
        if i == N_CPU:
            t.cy += 4
        js, fs, sups = [], [], []
        for cond in CONDS:
            key = {s.columns[0]: rid, s.columns[1]: cond}
            js.append(N(READ, key, "judge", "pct0"))
            fs.append(N(READ, key, "F1", "p2"))
            sup = None
            if cond == "Mixed memory":
                h = float(tests[(tests.reader == rid) & (tests.comparison == "Mixed memory vs Hybrid turns")
                                & (tests.score == "judge")].holm.iloc[0])
                sup = DAGGER if h < 0.05 else None
            sups.append(sup)
        jm = marks(js[:4]) + [{}]   # gold evidence is an upper bound, not ranked
        fm = marks(fs[:4]) + [{}]
        cells = [rlab]
        for j in range(5):
            st = dict(jm[j])
            if sups[j]:
                st["sup"] = sups[j]
            cells += [(js[j], st), (fs[j], fm[j])]
        t.row(cells)
    t.bottomrule()
    y = t.cy + 20
    mark_note(c, 0, y, "per reader and score, among the first four systems (gold evidence is an upper bound).",
              second="second")
    c.text(0, y + 18, f"{DAGGER} MemRank vs hybrid turns on judge, Holm p < {S('.05', 'significance level')} over "
           f"{K('readers_holm_family')} tests. Top three readers on a CPU, bottom two on one A100 GPU.",
           size=FS_S, family=SERIF, color=MUTED)
    c.h = y + 24
    return c



def fig_tab_more():
    """Slide table: Flan-T5 token F1 on LongMemEval and PerLTQA."""
    at("fig:tab_more")
    W = 470
    c = Canvas(W, 260)
    t = Table(c, 0, 4, [170, 150, 150], ["l", "r", "r"], size=FS_M)
    t.toprule()
    t.row(["", ("LongMemEval", {"align": "r"}), ("PerLTQA", {"align": "r"})], size=FS_S)
    t.midrule()
    src = "qa_more_summary_t5_flan-t5-large.md"
    conds = [("No memory", "No memory"), ("BM25", "BM25 turns"), ("Hybrid", "Hybrid turns"), ("Oracle", "Gold evidence")]
    la = [N(src, {"_section": "longmemeval", "condition": k}, "F1", "p3") for k, _ in conds]
    pe = [N(src, {"_section": "perltqa", "condition": k}, "F1", "p3") for k, _ in conds]
    lm, pm = marks(la[:3]) + [{}], marks(pe[:3]) + [{}]
    for i, (_, lab) in enumerate(conds):
        if i == 3:
            t.midrule()
        t.row([lab, (la[i], lm[i]), (pe[i], pm[i])])
    t.bottomrule()
    y = t.cy + 20
    mark_note(c, 0, y, "gold evidence is an upper bound.", second="second")
    c.text(0, y + 18, f"Flan-T5-large token F1, {S('250', 'word budget on LongMemEval and PerLTQA (run_qa_more.py)')}"
           "-word memory budget.", size=FS_S, family=SERIF, color=MUTED)
    c.h = y + 24
    return c



def fig_readers():
    at("fig:readers")
    W, H = 880, 422
    c = Canvas(W, H)
    s = pd.read_csv(RES / READ, header=0)
    tests = pd.read_csv(RES / RT)
    c.text(0, 16, f"LoCoMo, {K('readers_questions')} questions: LLM-judge accuracy (shade) and token F1",
           size=FS_M, weight=700)
    c.text(0, 34, "top three readers on a CPU, bottom two on one A100 GPU in fp16 (judge not audited for these two)",
           size=FS_S, color=MUTED)
    x0, y0, cw, ch, gap = 150, 84, 80, 44, 8
    for j, lab in enumerate(COND_LAB):
        for k, ln in enumerate(lab):
            c.text(x0 + j * cw + cw / 2, y0 - 26 + k * 15, ln, size=FS_S, weight=600, anchor="middle",
                   color=OURS if j == 3 else INK)
    for i, (rid, rlab) in enumerate(READERS):
        yy = y0 + i * ch + (gap if i >= N_CPU else 0)
        c.text(x0 - 10, yy + ch / 2 + 4.5, rlab, size=FS_S, weight=600, anchor="end")
        for j, cond in enumerate(CONDS):
            key = {s.columns[0]: rid, s.columns[1]: cond}
            jv = float(nums.value(READ, key, "judge"))
            js = N(READ, key, "judge", "pct0")
            fs = N(READ, key, "F1", "p2")
            fill = judge_color(jv)
            c.rect(x0 + j * cw + 1, yy + 1, cw - 2, ch - 2, rx=2, fill=fill)
            tc = WHITE if luminance(fill) < 0.5 else INK
            runs = [(js, {"weight": 700})]
            if cond == "Mixed memory":
                h = float(tests[(tests.reader == rid) & (tests.comparison == "Mixed memory vs Hybrid turns")
                                & (tests.score == "judge")].holm.iloc[0])
                if h < 0.05:
                    runs.append((DAGGER, {"sup": True, "weight": 700}))
            c.rich(x0 + j * cw + cw / 2, yy + 20, runs, size=FS_M, color=tc, anchor="middle")
            c.text(x0 + j * cw + cw / 2, yy + 35, f"F1 {fs}", size=FS_S, color=tc, anchor="middle")
    # outline the mixed column (MemRank's configuration)
    c.rect(x0 + 3 * cw, y0, cw, len(READERS) * ch + gap, rx=2, stroke=OURS, sw=SW_EMPH)
    # bracket hybrid vs BM25: n.s. for every reader on judge
    nr = K("readers_n")
    yb = y0 + len(READERS) * ch + gap + 12
    ns_all = all(float(tests[(tests.reader == r) & (tests.comparison == "Hybrid turns vs BM25 turns")
                             & (tests.score == "judge")].holm.iloc[0]) >= 0.05 for r, _ in READERS)
    xa, xb = x0 + 1 * cw + cw / 2, x0 + 2 * cw + cw / 2
    c.path(f"M{xa},{yb} L{xa},{yb + 6} L{xb},{yb + 6} L{xb},{yb}", stroke=MUTED, sw=SW_HAIR)
    assert ns_all
    c.text(xa - 30, yb + 22, f"hybrid vs BM25: n.s. after Holm for all {nr} readers; on all "
           f"{K('answerable_questions')} questions, Flan-T5 F1 {K('qa_f1_hybrid_minus_bm25', 'd3')}, "
           f"p {K('qa_f1_hybrid_vs_bm25_p', 'pceil')}", size=FS_S, color=MUTED)
    xc = x0 + 3 * cw + cw / 2
    c.path(f"M{xb},{yb + 30} L{xb},{yb + 36} L{xc},{yb + 36} L{xc},{yb + 30}", stroke=OURS, sw=SW_HAIR)
    c.text(xa - 30, yb + 52, f"{DAGGER} mixed vs hybrid turns on judge, Holm p < {S('.05', 'significance level')} over "
           f"{K('readers_holm_family')} tests: {K('readers_mixed_vs_hybrid_judge_sig')} of {nr} readers "
           f"(F1: {K('readers_mixed_vs_hybrid_F1_sig')} of {nr}, EM: {K('readers_mixed_vs_hybrid_EM_sig')})",
           size=FS_S, color=OURS)
    assert len(READERS) == int(float(nr))
    # colorbar
    ticks = [0.0, 0.2, 0.4, 0.6]
    colorbar(c, x0, yb + 66, 5 * cw, 9, judge_color, 0.0, 0.65, ticks,
             [tick(v, lambda q: nums.fmt(q, "pct0")) for v in ticks], label=None)
    c.text(x0 - 10, yb + 75, "judge accuracy", size=FS_S, color=MUTED, anchor="end")

    # right: the other two datasets
    rx = 590
    pidx = len(c.items)
    c.text(rx + 8, 26, "Two more datasets, Flan-T5", size=FS_M, weight=700)
    c.text(rx + 8, 44, "token F1, 250-word memory budget", size=FS_S, color=MUTED)
    S("250", "word budget on LongMemEval and PerLTQA (run_qa_more.py)")
    t = Table(c, rx + 8, 58, [110, 86, 76], ["l", "r", "r"], size=FS_M)
    t.toprule()
    t.row(["", ("LongMemEval", {"align": "r"}), ("PerLTQA", {"align": "r"})], size=FS_S)
    t.midrule()
    src = "qa_more_summary_t5_flan-t5-large.md"
    for cond, lab in [("No memory", "No memory"), ("BM25", "BM25 turns"), ("Hybrid", "Hybrid turns"), ("Oracle", "Gold evidence")]:
        ours = cond == "Hybrid"
        a = N(src, {"_section": "longmemeval", "condition": cond}, "F1", "p3")
        b = N(src, {"_section": "perltqa", "condition": cond}, "F1", "p3")
        t.row([(lab, {"bold": ours, "color": OURS if ours else INK}), (a, {"bold": ours}), b],
              bg=OURS_T if ours else None)
    t.bottomrule()
    y = t.cy + 22
    la = N(src, {"_section": "longmemeval", "comparison": "Hybrid vs. BM25"}, "mean F1 diff", "d3")
    lp = N(src, {"_section": "longmemeval", "comparison": "Hybrid vs. BM25"}, "p", "pval")
    pa = N(src, {"_section": "perltqa", "comparison": "Hybrid vs. BM25"}, "mean F1 diff", "d3")
    pp = N(src, {"_section": "perltqa", "comparison": "Hybrid vs. BM25"}, "p", "pval")
    c.text(rx + 8, y, "Hybrid turns minus BM25 turns:", size=FS_S, weight=600)
    c.text(rx + 8, y + 18, f"LongMemEval {la} (p = {lp}, uncorrected)", size=FS_S)
    c.text(rx + 8, y + 36, f"PerLTQA {pa} (p = {pp}, n.s.)", size=FS_S)
    c.h = H
    return c


def fig_tab_units():
    at("fig:tab_units")
    W = 880
    c = Canvas(W, 420)
    rows = [("Top-5 Hybrid linear a=0.5 (BM25 + minilm)", "Turns", "turn", TURN),
            ("Same budget: fact hybrid", "Facts", "fact", FACT),
            ("Same budget: summary hybrid", "Summaries", "summary", SUMM),
            ("Same budget: turn+fact hybrid", "Turns + facts", None, None),
            ("Same budget: mixed hybrid", "Mixed: turns + facts + summaries", None, None),
            ("Same budget: turn hybrid + profile (CV on 1-4)", "Turns + speaker signal", None, None)]
    t = Table(c, 0, 4, [262, 70, 140, 68], ["l", "r", "r", "r"], size=FS_M)
    t.toprule()
    t.row(["memory the reader sees", ("words", {"align": "r"}), ("evidence in context", {"align": "r"}),
           ("F1", {"align": "r"})], size=FS_S)
    t.midrule()
    f1s = {k: float(nums.value(QAM, k, "F1")) for k, *_ in rows}
    best = max(round(v, 3) for v in f1s.values())
    centers = []
    for key, lab, kind, col in rows:
        v = round(f1s[key], 3)
        st = {"bold": True} if v == best else {}
        cells = [(lab, {"color": col} if col else {}),
                 N(QAM, key, "words", "int"), N(QAM, key, "evidence_covered", "pct0"), (N(QAM, key, "F1", "p3"), st)]
        centers.append((t.cy + t.rowh / 2, f1s[key], col or (OURS if "mixed" in key else MUTED)))
        t.row(cells)
    t.midrule()
    refs = []
    for key, lab in [("Oracle evidence", "Gold evidence turns"), ("No memory", "No memory")]:
        refs.append((lab, float(nums.value(QAM, key, "F1"))))
        t.row([(lab, {"color": MUTED}), (N(QAM, key, "words", "int"), {"color": MUTED}),
               (N(QAM, key, "evidence_covered", "pct0"), {"color": MUTED}),
               (N(QAM, key, "F1", "p3"), {"color": MUTED})])
    t.bottomrule()
    # dot chart of the same F1 values, with gold and no memory as reference lines
    gx, gw = 596, W - 596 - 8
    y0, y1 = centers[0][0] - 16, centers[-1][0] + 16

    def X(v):
        return gx + v / 0.6 * gw

    for v in (0, 0.2, 0.4, 0.6):
        c.line(X(v), y0, X(v), y1, stroke=HAIR, sw=SW_HAIR)
        c.text(X(v), y1 + 16, tick(v, lambda q: nums.fmt(q, "p1")), size=FS_S, color=MUTED, anchor="middle")
    c.text(gx + gw / 2, y1 + 34, "answer F1", size=FS_S, color=MUTED, anchor="middle")
    for lab, v in refs:
        c.line(X(v), y0 - 6, X(v), y1, stroke=MUTED, sw=SW_LINE, dash="4 3")
        c.text(X(v), y0 - 12, "gold" if lab.startswith("Gold") else "none", size=FS_S, color=MUTED, anchor="middle")
    for cy, v, col in centers:
        c.circle(X(v), cy, 5, fill=col, stroke=WHITE, sw=SW_HAIR)
    y = t.cy + 22
    d = N(ABL, {"ablation": "Summaries removed from the mixed index"}, "change", "d3")
    p = N(ABL, {"ablation": "Summaries removed from the mixed index"}, "p", "pval")
    lines = [
        [("Summaries add nothing: ", {"weight": 700}), ("turns + facts vs mixed ", {}),
         (f"{d}, p = {p}", {"weight": 600}), (", a tie.", {})],
        [("Summaries alone do best on the ", {}), (K("units_temporal_n"), {}), (" temporal questions (", {}),
         (K("units_temporal_f1_summary", "p3"), {"weight": 600}), (" vs ", {}),
         (K("units_temporal_f1_turnfact", "p3"), {"weight": 600}), (" for turns + facts), but mixing them in does "
                                                                    "not keep that (mixed ", {}),
         (K("units_temporal_f1_mixed", "p3"), {"weight": 600}), (").", {})],
        [("The mixed setting was fixed before these results and is reported as it was fixed.", {})],
    ]
    for ln in lines:
        c.rich(0, y, ln, size=FS_S, color=INK)
        y += 19
    c.para(0, y + 2, f"Flan-T5-large, {K('answerable_questions')} LoCoMo questions (adversarial excluded), the same word "
           "budget for every row. Facts and summaries are LoCoMo's own LLM-written annotations; a fact or summary is "
           "relevant when it was built from an evidence turn. Evidence in context: a summary counts every turn of its "
           "session, and a unit cut at the budget still counts, so the column is an upper bound, loosest for the "
           "summary and mixed rows.", W,
           size=FS_S, color=MUTED, lh=1.35)
    c.h = y + 60
    return c


# ================================================================ speaker signal
LAMS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]


def delta_color(v):
    if v >= 0:
        return ramp(DIV_POS, v / 0.03)
    return ramp(DIV_NEG, -v / 0.08)


def fig_lambda_beta():
    at("fig:lambda_beta")
    W, H = 880, 392
    c = Canvas(W, H)
    src = "tables/lambda_beta_turn_answerable.csv"
    g = pd.read_csv(RES / src)
    c.text(0, 16, "Change in NDCG@10 over the hybrid", size=FS_M, weight=700)
    c.text(0, 34, "LoCoMo turns, adversarial questions excluded", size=FS_S, color=MUTED)
    x0, y0, cw, ch = 66, 74, 48, 30
    c.rich(x0 + 3 * cw, y0 - 22, [("speaker weight ", {}), M("β")], size=FS_S, anchor="middle", color=MUTED)
    for j, b in enumerate(LAMS):
        c.text(x0 + j * cw + cw / 2, y0 - 6, tick(b), size=FS_S, color=MUTED, anchor="middle")
    for i, lam in enumerate(LAMS):
        yy = y0 + i * ch
        c.text(x0 - 8, yy + ch / 2 + 4.3, tick(lam), size=FS_S, color=MUTED, anchor="end")
        for j, b in enumerate(LAMS):
            v = float(nums.value(src, {"lam": lam, "beta": b}, "delta_ndcg10"))
            s = N(src, {"lam": lam, "beta": b}, "delta_ndcg10", "d3z")
            fill = delta_color(v)
            c.rect(x0 + j * cw + 1, yy + 1, cw - 2, ch - 2, rx=2, fill=fill)
            tc = WHITE if luminance(fill) < 0.5 else INK
            c.text(x0 + j * cw + cw / 2, yy + ch / 2 + 4.2, s, size=FS_S, color=tc, anchor="middle")
    cx = x0 - 46
    cy = y0 + 3 * ch
    c.begin(transform=f"rotate(-90 {cx} {cy})")
    c.rich(cx, cy, [("recency weight ", {}), M("λ")], size=FS_S, anchor="middle", color=MUTED)
    c.end()
    # CV pick: beta = 0.3, lambda = 0 in every held-out conversation
    pick_l = nums.value("memory_signal_cv_choices.csv", {"questions": "answerable", "granularity": "turn",
                                                          "variant": "+ recency + profile", "held_out": "conv-41"},
                        "lam")
    pick_b = nums.value("memory_signal_cv_choices.csv", {"questions": "answerable", "granularity": "turn",
                                                          "variant": "+ recency + profile", "held_out": "conv-41"},
                        "beta")
    pj, pi = LAMS.index(float(pick_b)), LAMS.index(float(pick_l))
    c.rect(x0 + pj * cw, y0 + pi * ch, cw, ch, rx=2, stroke=OURS, sw=SW_EMPH)
    c.text(x0 + 6 * cw + 8, y0 + pi * ch + 19, "picked by CV", size=FS_S, color=OURS, weight=600)
    ticks = [-0.08, -0.04, 0.0, 0.03]
    colorbar(c, x0, y0 + 6 * ch + 16, 6 * cw, 9, delta_color, -0.08, 0.03, ticks,
             [tick(v, lambda q: nums.fmt(q, "d2") if q else "0") for v in ticks])

    # right: dot plot of the signal tests, n.s. hollow, 95% bootstrap whiskers from results/signal_ci.csv
    rx = 476
    CI = "signal_ci.csv"
    ci = pd.read_csv(RES / CI) if (RES / CI).exists() else pd.DataFrame(columns=["dataset"])
    c.text(rx, 16, "What survives a significance test", size=FS_M, weight=700)
    c.text(rx, 34, f"NDCG@10 change; filled = p < {S('.05', 'significance level')}, hollow = not significant",
           size=FS_S, color=MUTED)
    c.text(rx, 50, f"lines: {S('95%', 'bootstrap interval level (scripts/signal_ci.py)')} interval (LoCoMo only); p uncorrected; types post hoc", size=FS_S, color=MUTED)
    LOC_ADV, LOC_ALL = "categories 1-4 (adversarial excluded)", "all questions"
    rows = [
        ("Speaker, LoCoMo", "turns, adversarial excluded", SIG,
         {"questions": LOC_ADV, "granularity": "turn", "variant": "+ profile"}, "mean diff", "p",
         {"dataset": "LoCoMo", "questions": LOC_ADV, "granularity": "turn", "variant": "+ profile"}),
        ("Speaker, LoCoMo", "turns, all questions", SIG,
         {"questions": LOC_ALL, "granularity": "turn", "variant": "+ profile"}, "mean diff", "p",
         {"dataset": "LoCoMo", "questions": LOC_ALL, "granularity": "turn", "variant": "+ profile"}),
        ("Speaker, LoCoMo", "mixed index, all questions", SIG,
         {"questions": LOC_ALL, "granularity": "mixed", "variant": "+ profile"}, "mean diff", "p",
         {"dataset": "LoCoMo", "questions": LOC_ALL, "granularity": "mixed", "variant": "+ profile"}),
        ("Recency, LoCoMo", "turns, adversarial excluded", SIG,
         {"questions": LOC_ADV, "granularity": "turn", "variant": "+ recency"}, "mean diff", "p",
         {"dataset": "LoCoMo", "questions": LOC_ADV, "granularity": "turn", "variant": "+ recency"}),
        ("Recency, LongMemEval", "turns, all questions", LMS,
         {"granularity": "turn", "metric": "NDCG@10", "signal": "recency"}, "diff", "p",
         {"dataset": "LongMemEval", "granularity": "turn", "subset": "all"}),
        ("Recency, LongMemEval", "sessions, all questions", LMS,
         {"granularity": "session", "metric": "NDCG@10", "signal": "recency"}, "diff", "p",
         {"dataset": "LongMemEval", "granularity": "session", "subset": "all"}),
        ("", "temporal-reasoning only", LMS,
         {"granularity": "session", "metric": "NDCG@10 [temporal-reasoning, n=127]"}, "diff", "p",
         {"dataset": "LongMemEval", "granularity": "session", "subset": "temporal-reasoning"}),
        ("", "knowledge-update only", LMS,
         {"granularity": "session", "metric": "NDCG@10 [knowledge-update, n=72]"}, "diff", "p",
         {"dataset": "LongMemEval", "granularity": "session", "subset": "knowledge-update"}),
    ]

    def ci_of(key):
        if not len(ci):
            return None
        m = pd.Series(True, index=ci.index)
        for k, v in key.items():
            m &= ci[k].astype(str) == str(v)
        if m.sum() != 1:
            return None
        return (float(nums.value(CI, key, "ci_low")), float(nums.value(CI, key, "ci_high")))

    cis = [ci_of(r[6]) for r in rows]
    lo = min([-0.01] + [q[0] for q in cis if q])
    hi = max([0.035] + [q[1] for q in cis if q])
    lo, hi = math.floor(lo * 100) / 100, math.ceil(hi * 100 - 1e-9) / 100
    rh = 38
    ax = Axes(c, 712, 64, 150, len(rows) * rh, (lo, hi), (0, len(rows)))
    step_ = 0.01 if hi - lo <= 0.06 else 0.02
    v = lo
    while v <= hi + 1e-9:
        vv = round(v, 2)
        c.line(ax.X(vv), ax.y - 4, ax.X(vv), ax.y + ax.h, stroke=AX if vv == 0 else GRID, sw=SW_HAIR, cap="butt")
        if round(vv * 100) % 2 == 0:   # every other tick labelled, so the labels do not touch
            c.text(ax.X(vv), ax.y + ax.h + 16, tick(vv, lambda q: nums.fmt(q, "d2") if q else "0"), size=FS_S,
                   color=MUTED, anchor="middle")
        v += step_
    for i, (a, b, src, key, dcol, pcol, _k) in enumerate(rows):
        yy = ax.y + i * rh + rh / 2
        if a:
            c.text(rx, yy - 3, a, size=FS_S, weight=600)
            c.text(rx, yy + 13, b, size=FS_S, color=MUTED)
        else:
            c.text(rx + 12, yy - 3, b, size=FS_S, color=MUTED)
        dv = float(nums.value(src, key, dcol))
        pv = float(nums.value(src, key, pcol))
        ds = N(src, key, dcol, "d3" if abs(dv) >= 0.001 else "d4")
        ps = N(src, key, pcol, "pval")
        filled = pv < 0.05
        col = INK if filled else MUTED
        if cis[i]:
            N(CI, _k, "ci_low", "d4")
            N(CI, _k, "ci_high", "d4")
            c.line(ax.X(cis[i][0]), yy, ax.X(cis[i][1]), yy, stroke=col, sw=SW_LINE, cap="butt")
        marker_at(c, ax.X(dv), yy, 4.2, col, "o" if filled else "w")
        c.text(698, yy - 3, ds, size=FS_S, color=col, anchor="end", weight=600)
        c.text(698, yy + 13, f"p {ps if ps.startswith('<') else '= ' + ps}", size=FS_S, color=col, anchor="end")
    if not all(cis):
        pass  # LongMemEval rows: no interval (stated in the subtitle)
    c.h = H
    return c


# ===================================================================== multi-hop
def fig_multihop():
    at("fig:multihop")
    W, H = 880, 358
    c = Canvas(W, H)
    d = pd.read_csv(RES / "multievidence_ranks_hybrid.csv")
    d = d[d.category == 1]
    n = K("mh_n")
    c.text(0, 16, f"Multi-hop questions with two or more evidence turns (n = {n})", size=FS_M, weight=700)
    c.text(0, 34, "share of questions whose evidence is inside the top k (hybrid ranking)", size=FS_S,
           color=MUTED)
    ax = Axes(c, 52, 54, 420, 190, (1, 700), (0, 1), xlog=True)
    xt = [1, 5, 10, 50, 100, 500]
    ax.frame(xt, [0, 0.25, 0.5, 0.75, 1.0], xfmt=lambda v: tick(v), yfmt=lambda v: tick(v, lambda q: nums.fmt(q, "pct0")),
             xlabel="k (log scale)", ylabel_dx=40)

    def ecdf(vals):
        v = sorted(vals)
        xs, ys = [1], [0]
        for i, a in enumerate(v):
            xs.append(a)
            ys.append((i + 1) / len(v))
        xs.append(700)
        ys.append(1)
        return xs, ys

    xs, ys = ecdf(d.best_rank.tolist())
    ax.step(xs, ys, MUTED, sw=SW_LINE)
    xs, ys = ecdf(d.worst_rank.tolist())
    ax.step(xs, ys, INK, sw=SW_EMPH)
    x5 = ax.X(5)
    c.line(x5, ax.y, x5, ax.y + ax.h, stroke=FAINT, sw=SW_HAIR, dash="3 3", cap="butt")
    b5 = float(nums.value("slide_numbers.csv", {"key": "mh_share_best_top5"}, "value"))
    w5 = float(nums.value("slide_numbers.csv", {"key": "mh_share_worst_top5"}, "value"))
    marker_at(c, x5, ax.Y(b5), 3.6, MUTED)
    marker_at(c, x5, ax.Y(w5), 3.6, INK)
    c.text(x5 - 8, ax.Y(b5) - 6, f"one found: {K('mh_share_best_top5', 'pct0')}", size=FS_S, color=MUTED,
           anchor="end", weight=600)
    c.text(x5 + 8, ax.Y(w5) + 16, f"all found: {K('mh_share_worst_top5', 'pct0')}", size=FS_S, color=INK,
           weight=600)
    c.text(ax.X(30), ax.Y(0.90), "first evidence turn", size=FS_S, color=MUTED, anchor="end", weight=600)
    c.text(ax.X(110), ax.Y(0.22), "every evidence turn", size=FS_S, color=INK, weight=600)
    # medians marked on the two curves at 50%
    y50 = ax.Y(0.5)
    for key, col, side in (("mh_median_best", MUTED, -1), ("mh_median_worst", INK, 1)):
        v = float(nums.value("slide_numbers.csv", {"key": key}, "value"))
        c.line(ax.X(v) - 6, y50, ax.X(v) + 6, y50, stroke=col, sw=SW_HAIR, cap="butt")
        c.line(ax.X(v), y50 - 6, ax.X(v), y50 + 6, stroke=col, sw=SW_HAIR, cap="butt")
        c.text(ax.X(v) + (9 if side > 0 else -20), y50 + 16, f"median {K(key)}", size=FS_S, color=col, weight=600,
               anchor="end" if side < 0 else "start")

    # right: what we tried at k = 10
    rx = 540
    src = "multihop_analysis.md"
    c.rect(rx, 0, W - rx, H - 10, rx=R_PANEL, fill=PANEL)
    c.text(rx + 16, 16, "Slate fixes we tried, k = 10", size=FS_M, weight=700)
    S("10", "k")
    c.text(rx + 16, 34, f"BM25 + RM3 ranking, {K('slate_n')} questions with 2+", size=FS_S, color=MUTED)
    c.text(rx + 16, 50, "evidence turns (all categories): share with all", size=FS_S, color=MUTED)
    c.text(rx + 16, 66, "evidence in the top 10", size=FS_S, color=MUTED)
    rows = [("top-k (BM25 + RM3)", "plain top 10"), ("MMR lambda=0.85", "MMR, μ = 0.85"),
            ("MMR lambda=0.7", "MMR, μ = 0.7"), ("Two-hop (seed = top-1 turn)", "two-hop from top 1"),
            ("Session cap 2", "at most 2 per session"), ("Session cap 1", "at most 1 per session"),
            ("Two-hop (seed = best gold turn, oracle)", "two-hop from a gold turn")]
    S("0.85", "MMR setting")
    S("0.7", "MMR setting")
    S("2", "session cap setting")
    S("1", "session cap setting")
    ax2 = Axes(c, rx + 176, 84, 112, 7 * 26, (0, 0.25), (0, 7))
    for v in (0, 0.1, 0.2):
        c.line(ax2.X(v), ax2.y - 2, ax2.X(v), ax2.y + ax2.h, stroke=GRID if v else AX, sw=SW_HAIR, cap="butt")
        c.text(ax2.X(v), ax2.y + ax2.h + 15, tick(v, lambda q: nums.fmt(q, "p1") if q else "0"), size=FS_S,
               color=MUTED, anchor="middle")
    base = float(nums.value(src, {"_section": "k = 10", "method": "top-k (BM25 + RM3)"}, "multi-evidence"))
    c.line(ax2.X(base), ax2.y - 2, ax2.X(base), ax2.y + ax2.h, stroke=FAINT, sw=SW_HAIR, dash="3 3", cap="butt")
    for i, (key, lab) in enumerate(rows):
        yy = ax2.y + i * 26 + 13
        v = float(nums.value(src, {"_section": "k = 10", "method": key}, "multi-evidence"))
        s = N(src, {"_section": "k = 10", "method": key}, "multi-evidence", "p3")
        oracle = "oracle" in key
        if "μ" in lab:
            c.rich(rx + 16, yy + 4.3, [("MMR, ", {}), M("μ"), (" = " + lab.split("= ")[1], {})], size=FS_S)
        else:
            c.text(rx + 16, yy + 4.3, lab, size=FS_S, color=MUTED if oracle else INK)
        marker_at(c, ax2.X(v), yy, 3.6, FAINT if oracle else INK, "d" if oracle else "o")
        c.text(W - 14, yy + 4.3, s, size=FS_S, color=MUTED if oracle else INK, anchor="end")
    po = N(src, {"_section": "k = 10", "method": "Two-hop (seed = best gold turn, oracle)"}, "p (multi vs top-k)",
           "pval")
    c.para(rx + 16, ax2.y + ax2.h + 34, f"None of the five fixes beats plain top 10. Grey diamond: an oracle "
           f"seeded with a gold turn, not better either (p = {po}).", W - rx - 30, size=FS_S, color=INK, lh=1.35)
    c.h = H
    return c


# ===================================================================== ablations
ABL_LAB = {
    1: "Drop the dense half (BM25 only)",
    2: "Drop the BM25 half (MiniLM only)",
    3: "Rank fusion (RRF) instead of linear",
    4: "Remove image captions from turns",
    14: "No memory at all",
    8: "Mixed index cut to turns only",
    9: "Mixed index cut to facts only",
    10: "Remove summaries from the mixed index",
    12: "Add the speaker signal (weight by CV)",
    6: "Add the recency signal (weight by CV)",
    13: "Add the speaker signal (weight by CV)",
}
# (panel title, [(group title, metric format, row ids)], axis limits): every row is a change from the
# reference named in its group title, read from results/ablation_ci.csv
PANELS = [("Removing a part of MemRank", [("Ranking, R@10 from the hybrid ({ref}), {n} questions", [1, 2, 3, 4]),
                                          ("Answers, Flan-T5 F1 from mixed memory ({ref}), {n} questions", [14, 8, 9, 10])],
           (-0.36, 0.02)),
          ("Adding an optional signal (not in the evaluated configuration)",
           [("Ranking, NDCG@10 from hybrid turns ({ref}), adversarial excluded", [12, 6]),
            ("Answers, Flan-T5 F1 from hybrid turns ({ref})", [13])],
           (-0.01, 0.035))]


def fig_ablations():
    at("fig:ablations")
    W = 880
    c = Canvas(W, 470)
    c.text(0, 14, "Change from the reference in each group, with 95% bootstrap intervals", size=FS_M, weight=700)
    S("95%", "interval level of ablation_ci.csv")
    leg = f"filled: p < {S('.05', 'significance level')} (paired permutation); hollow: n.s."
    c.text(W - 16 - text_width(leg, FS_S), 14, leg, size=FS_S, color=MUTED)
    y = 30
    lx, ax_x, ax_w, rh = 16, 316, 300, 21
    for ptitle, groups, lim in PANELS:
        top = y
        pidx = len(c.items)
        y += 24
        c.text(lx, y - 4, ptitle, size=FS_M, weight=700)
        lo, hi = lim
        step = 0.05 if hi - lo > 0.1 else 0.01
        tv = [round(k * step, 3) for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]
        segs = []
        for gtitle, ids in groups:
            ref = N(ACI, {"#": ids[0]}, "reference", "p3")
            n = N(ACI, {"#": ids[0]}, "questions", "int")
            c.text(lx, y + 16, gtitle.format(ref=ref, n=n), size=FS_S, weight=600, color=MUTED)
            y += 22
            segs.append((y, y + len(ids) * rh))
            for k, i in enumerate(ids):
                yy = y + k * rh + rh / 2
                key = {"#": i}
                v = float(nums.value(ACI, key, "change"))
                lo_ = float(nums.value(ACI, key, "ci_low"))
                hi_ = float(nums.value(ACI, key, "ci_high"))
                sig = float(nums.value(ACI, key, "p")) < 0.05
                col = INK if sig else MUTED
                c.text(lx, yy + 4.3, ABL_LAB[i], size=FS_S, color=INK)
                c.line(c_x(lo_, lim, ax_x, ax_w), yy, c_x(hi_, lim, ax_x, ax_w), yy, stroke=col, sw=SW_LINE, cap="butt")
                marker_at(c, c_x(v, lim, ax_x, ax_w), yy, 4, col, "o" if sig else "w")
                s_ = N(ACI, key, "change", "d3")
                a = N(ACI, key, "ci_low", "d3z")
                b = N(ACI, key, "ci_high", "d3z")
                pp = N(ACI, key, "p", "pval")
                c.text(W - 16, yy + 4.3, f"{s_}  [{a}, {b}]", size=FS_S, color=col, anchor="end")
                c.text(ax_x + ax_w + 18, yy + 4.3, f"p {pp if pp.startswith('<') else '= ' + pp}", size=FS_S,
                       color=col)
            y += len(ids) * rh
        for v in tv:
            for a_, b_ in segs:
                c.line(c_x(v, lim, ax_x, ax_w), a_, c_x(v, lim, ax_x, ax_w), b_ + (4 if b_ == y else 0),
                       stroke=AX if abs(v) < 1e-9 else GRID, sw=SW_HAIR, cap="butt")
            c.text(c_x(v, lim, ax_x, ax_w), y + 14, tick(v, lambda q: nums.fmt(q, "d2") if q else "0"), size=FS_S,
                   color=FAINT, anchor="middle")
        y += 24
        # the grid lines and tick labels were drawn last: move them under the rows
        n_new = (len(segs) + 1) * len(tv)
        grid = c.items[-n_new:]
        del c.items[-n_new:]
        c.items[pidx:pidx] = grid
        c.rect(SW_HAIR / 2, top, W - SW_HAIR, y - top, rx=R_PANEL, stroke=HAIR, sw=SW_HAIR)
        y += 10
    c.h = y - 10
    return c


def c_x(v, lim, x, w):
    lo, hi = lim
    return x + (max(lo, min(hi, v)) - lo) / (hi - lo) * w


# ======================================================================= appendix
def fig_tsne():
    at("fig:tsne")
    src = "tsne_conv41_minilm.csv"
    d = pd.read_csv(RES / src)
    W, H = 880, 420
    c = Canvas(W, H)
    x0, y0, w, h = 0, 0, 560, 420
    pad = 22
    xs, ys = d.x.values, d.y.values
    xlo, xhi, ylo, yhi = xs.min(), xs.max(), ys.min(), ys.max()
    s = min((w - 2 * pad) / (xhi - xlo), (h - 2 * pad) / (yhi - ylo))
    ox = x0 + (w - s * (xhi - xlo)) / 2
    oy = y0 + (h - s * (yhi - ylo)) / 2
    X = lambda v: ox + (v - xlo) * s  # noqa: E731
    Y = lambda v: oy + (yhi - v) * s  # noqa: E731
    c.rect(x0, y0, w, h, rx=R_PANEL, fill=PANEL)
    style = {"turn": (TURN, 2.4, 0.45), "fact": (FACT, 2.4, 0.6), "summary": (SUMM, 3.8, 0.9)}
    for kind in ("turn", "fact", "summary"):
        colr, r, op = style[kind]
        for _, p in d[d.kind == kind].iterrows():
            if kind == "summary":
                c.rect(X(p.x) - r, Y(p.y) - r, 2 * r, 2 * r, rx=1, fill=colr, opacity=op, stroke=WHITE, sw=SW_HAIR)
            else:
                c.circle(X(p.x), Y(p.y), r, fill=colr, opacity=op)
    q = d[d.kind == "question"].iloc[0]
    ev = d[d.evidence].set_index("uid")
    for uid, col in [("D8:4", GOOD), ("D22:7", BAD)]:
        p = ev.loc[uid]
        c.circle(X(p.x), Y(p.y), 7, stroke=col, sw=SW_EMPH)
    pts = []
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5
        rr = 9 if k % 2 == 0 else 3.9
        pts.append((X(q.x) + rr * math.cos(ang), Y(q.y) + rr * math.sin(ang)))
    c.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + " Z", fill=INK, stroke=WHITE, sw=SW_HAIR)
    # legend and reading
    lx = 590
    c.text(lx, 18, "One user's memory in MiniLM space", size=FS_M, weight=700)
    c.text(lx, 36, "conv-41, t-SNE to 2D", size=FS_S, color=MUTED)
    items = [(TURN, "o", f"turns ({K('conv41_turns')})"), (FACT, "o", f"facts ({K('conv41_facts')})"),
             (SUMM, "s", f"session summaries ({K('conv41_summaries')})")]
    yy = 64
    for col, shp, lab in items:
        marker_at(c, lx + 5, yy - 4, 4, col, shp)
        c.text(lx + 16, yy, lab, size=FS_S)
        yy += 20
    c.text(lx + 16, yy, "John's question", size=FS_S)
    c.path(f"M{lx + 5},{yy - 10} L{lx + 7},{yy - 6} L{lx + 11},{yy - 5} L{lx + 8},{yy - 2} L{lx + 9},{yy + 2} "
           f"L{lx + 5},{yy} L{lx + 1},{yy + 2} L{lx + 2},{yy - 2} L{lx - 1},{yy - 5} L{lx + 3},{yy - 6} Z",
           fill=INK, stroke="none")
    yy += 34
    for uid, col, txt, piece in [("D8:4", GOOD, "Kyle turn", "his name is Kyle"),
                                 ("D22:7", BAD, "Sara turn", "my daughter Sara")]:
        c.circle(lx + 5, yy - 4, 6, stroke=col, sw=SW_EMPH)
        c.text(lx + 16, yy, txt, size=FS_S, weight=600, color=col)
        cs = N(src, {"uid": uid}, "cos_to_question", "p2")
        rk = N(src, {"uid": uid}, "cos_rank_all_units", "int")
        n_units = S(f"{int((d.kind != 'question').sum()):,}", "points in the t-SNE map other than the question (results/tsne_minilm.csv)")
        c.text(lx + 16, yy + 17, f"cosine {cs}, cosine rank {rk} of {n_units}", size=FS_S, color=MUTED)
        yy += 44
    c.para(lx, yy + 6, "The Sara turn is about a birthday, not about children, so its cosine to the "
           "question is low. t-SNE keeps neighbors, not distances; the ranks above are from the cosine itself.",
           W - lx, size=FS_S, color=INK, lh=1.35)
    return c


def fig_tab_qa_rankers():
    at("fig:tab_qa_rankers")
    W = 700
    c = Canvas(W, 300)
    src = "qa_summary_t5_flan-t5-large.md"
    t = Table(c, 0, 4, [236, 84, 170, 96, 16, 98], ["l", "r", "r", "r", "l", "l"], size=FS_M)
    t.toprule()
    t.row([f"top {S('5', 'top-5 context')} from", ("F1", {"align": "r"}), ("evidence in context", {"align": "r"}),
           ("hybrid − row", {"align": "r"}), "", "paired p"], size=FS_S)
    t.midrule()
    rows = [("No memory", "No memory", None), ("Top-5 Dense (minilm)", "MiniLM", "minilm"),
            ("Top-5 BM25", "BM25", "bm25"), ("Top-5 BM25 + RM3", "BM25 + RM3", "rm3"),
            ("Top-5 Hybrid linear a=0.5 (BM25 + minilm)", "Hybrid", "self"),
            ("Oracle evidence", "Gold evidence", None)]
    for key, lab, tk in rows:
        ours = tk == "self"
        f1 = N(src, {"_section": "Answer F1", "condition": key}, "F1", "p3")
        ev = N(src, {"_section": "Answer F1", "condition": key}, "evidence_recall", "pct0")
        if tk in ("minilm", "bm25", "rm3"):
            dd = K(f"qa_f1_hybrid_minus_{tk}", "d3")
            if tk == "bm25":        # the two saved runs of this test give .0008 and .0016, so print a bound
                pp = K("qa_f1_hybrid_vs_bm25_p", "pceil")
            else:
                pp = K(f"qa_f1_hybrid_vs_{tk}_p", "pval")
            pcell = f"p {pp if pp[0] in '<≤' else '= ' + pp}"
        else:
            dd, pcell = "", ""
        t.row([(lab, {"bold": ours, "color": OURS if ours else INK}), (f1, {"bold": ours}), ev, dd, "", pcell],
              bg=OURS_T if ours else None)
    t.bottomrule()
    y = t.cy + 22
    c.para(0, y, f"Flan-T5-large on all {K('answerable_questions')} answerable LoCoMo questions. Over this larger "
           f"set the hybrid's gain over BM25 is significant; on the {K('readers_questions')}-question reader set "
           "it is not after the Holm correction (main results slide).", W, size=FS_S, color=MUTED, lh=1.35)
    c.h = y + 28
    return c


def fig_tab_judge():
    at("fig:tab_judge")
    W = 700
    c = Canvas(W, 300)
    src = "readers/judge_audit.md"
    t = Table(c, 0, 4, [200, 150, 110, 120, 120], ["l", "r", "r", "r", "r"], size=FS_M)
    t.toprule()
    t.row(["score", ("agrees with label", {"align": "r"}), ("accepts", {"align": "r"}),
           ("wrongly accepts", {"align": "r"}), ("wrongly rejects", {"align": "r"})], size=FS_S)
    t.midrule()
    for key, lab in [("LLM judge (v2)", "LLM judge"), ("Exact match", "Exact match"), ("F1 >= 0.5", "F1 ≥ 0.5")]:
        ks = {"_section": "Held-out", "score": key}
        if key == "F1 >= 0.5":
            S("0.5", "F1 threshold")
        t.row([(lab, {"bold": key.startswith("LLM")}), N(src, ks, "agrees with labels", "raw"),
               N(src, ks, "accepts", "int"), N(src, ks, "wrongly accepts", "int"), N(src, ks, "wrongly rejects", "int")])
    t.bottomrule()
    y = t.cy + 22
    c.para(0, y, f"{K('audit_n')} answers drawn after the judge prompt was frozen, labeled by one labeler with a "
           f"written rule, without seeing any score ({K('audit_correct')} correct). Judge precision "
           f"{K('audit_judge_precision', 'pct0')}, recall {K('audit_judge_recall', 'pct0')}. The judge is Llama-3.2-3B, "
           "which is also a reader: on the "
           f"{K('audit_self_n')} answers it wrote itself it agrees with the label {K('audit_self_agree')} times. "
           "The audit covers the three CPU readers only; the Llama-3-8B and Qwen2.5-7B answers were not audited.",
           W, size=FS_S, color=MUTED, lh=1.35)
    c.h = y + 70
    return c


def fig_tab_granularity():
    at("fig:tab_granularity")
    W = 700   # the narrow table width, shared with tab_qa_rankers and tab_judge
    c = Canvas(W, 400)
    src = "memory_granularity.md"
    t = Table(c, 0, 4, [196, 126, 126, 126, 126], ["l", "r", "r", "r", "r"], size=FS_M)
    t.toprule()
    t.row(["index", ("questions", {"align": "r"}), ("R@10 BM25", {"align": "r"}),
           ("R@10 MiniLM", {"align": "r"}), ("R@10 Hybrid", {"align": "r"})], size=FS_S)
    t.midrule()
    for g, lab, col in [("turn", "Turns", TURN), ("fact", "Facts", FACT), ("summary", "Summaries", SUMM),
                        ("turn+fact", "Turns + facts", INK), ("mixed", "All three", INK)]:
        k = lambda r: {"": f"('{g}', '{r}')"}  # noqa: E731
        t.row([(lab, {"color": col}), N(src, k("BM25"), "queries", "int"),
               N(src, k("BM25"), "R@10", "p3"), N(src, k("Dense (minilm)"), "R@10", "p3"),
               (N(src, k("Hybrid"), "R@10", "p3"), {"bold": True})])
    t.bottomrule()
    y = t.cy + 22
    c.para(0, y, "Recall is not comparable across rows: a summary covers a whole session, so a few dozen "
           "summaries per user are easy to hit and long to read. Answer quality at a fixed word budget "
           "(main results) is the fair comparison.", W, size=FS_S, color=MUTED, lh=1.35)
    c.h = y + 52
    return c


def fig_cost():
    at("fig:cost")
    W, H = 700, 330
    c = Canvas(W, H)
    src = "efficiency.csv"
    rankers = [("Dense (glove)", "GloVe average"), ("LSA", "LSA"), ("TF-IDF cosine", "TF-IDF"), ("BM25", "BM25"),
               ("QL Dirichlet", "Query likelihood"), ("BM25 + RM3", "BM25 + RM3"), ("Dense (minilm)", "MiniLM"),
               ("Hybrid RRF (BM25 + minilm)", "RRF BM25 + MiniLM"),
               ("Hybrid linear a=0.5 (BM25 + minilm)", "Hybrid")]
    ms = lambda key: float(nums.value(src, {"dataset": "LoCoMo (turns)", "method": key}, "ms / query"))  # noqa: E731
    rankers.sort(key=lambda r: ms(r[0]))
    reader = ("Reader: Flan-T5-large, top-5 hybrid turns", "Flan-T5 reader")
    n_q = N(src, {"dataset": "LoCoMo (turns)", "method": rankers[0][0]}, "queries", "int")
    n_r = N(src, {"dataset": "LoCoMo (turns)", "method": reader[0]}, "queries", "int")
    c.text(0, 14, "Milliseconds per query, LoCoMo, one CPU (log scale)", size=FS_M, weight=700)
    RH, GAPR = 24, 20
    nrow = len(rankers) + 1
    ax = Axes(c, 190, 34, 420, nrow * RH + GAPR, (0.03, 3000), (0, nrow), xlog=True)
    vx = ax.x + ax.w + 24
    for v in (0.1, 1, 10, 100, 1000):
        c.line(ax.X(v), ax.y - 2, ax.X(v), ax.y + ax.h, stroke=GRID, sw=SW_HAIR, cap="butt")
        c.text(ax.X(v), ax.y + ax.h + 16, tick(v, lambda q: f"{q:g}"), size=FS_S, color=MUTED, anchor="middle")
    for i, (key, lab) in enumerate(rankers + [reader]):
        is_reader = key == reader[0]
        yy = ax.y + i * RH + 12 + (GAPR if is_reader else 0)
        k = {"dataset": "LoCoMo (turns)", "method": key}
        v = ms(key)
        sv = N(src, k, "ms / query", "f2" if v < 100 else "int")
        ours = lab == "Hybrid"
        col = OURS if ours else (MUTED if is_reader else INK)
        c.text(0, yy + 4.3, f"{lab} ({n_r} queries)" if is_reader else lab, size=FS_S,
               weight=700 if ours else 400, color=col)
        marker_at(c, ax.X(v), yy, 4.5, col)
        c.text(vx, yy + 4.3, sv, size=FS_S, color=col, weight=700 if ours else 400)
    ysep = ax.y + len(rankers) * RH + GAPR / 2
    c.line(0, ysep, W - 4, ysep, stroke=HAIR, sw=SW_HAIR, cap="butt")
    c.text(vx, ax.y - 8, "ms", size=FS_S, color=MUTED)
    c.text(0, ax.y + ax.h + 40, f"Rankers: mean over {n_q} queries, sorted by time. The reader row is for reference.",
           size=FS_S, color=MUTED)
    c.h = ax.y + ax.h + 48
    return c


def fig_tab_more_cats():
    at("fig:tab_more_cats")
    W = 880
    c = Canvas(W, 300)
    src = "qa_more_summary_t5_flan-t5-large.md"
    cats = ["knowledge-update", "multi-session", "single-session-assistant", "single-session-preference",
            "single-session-user", "temporal-reasoning"]
    labs = [["knowledge", "update"], ["multi-", "session"], ["single,", "assistant"], ["single,", "preference"],
            ["single,", "user"], ["temporal", "reasoning"]]
    t = Table(c, 0, 4, [130] + [125] * 6, ["l"] + ["r"] * 6, size=15)
    t.toprule()
    for k in range(2):
        t.row([""] + [(l[k], {"align": "r"}) for l in labs], size=FS_M, h=19)
    t.midrule()
    for cond, lab in [("No memory", "No memory"), ("BM25", "BM25"), ("Hybrid", "Hybrid"), ("Oracle", "Gold")]:
        ours = cond == "Hybrid"
        cells = [N(src, {"_section": "longmemeval", "condition": cond}, cat, "p3") for cat in cats]
        t.row([(lab, {"bold": ours, "color": OURS if ours else INK})] + cells, bg=OURS_T if ours else None)
    t.bottomrule()
    y = t.cy + 22
    c.para(0, y, "LongMemEval, Flan-T5-large token F1 by question type, 250-word context. Multi-session and "
           "preference questions stay hard even with the gold turns.", W, size=FS_M, color=MUTED, lh=1.35)
    S("250", "word budget")
    c.h = y + 30
    return c


def fig_tab_ablation():
    """Ablations as a plain two-block table: ranking (R@10) and answers (Flan-T5 F1)."""
    at("fig:tab_ablation")
    W = 540
    c = Canvas(W, 360)
    t = Table(c, 0, 4, [430, 110], ["l", "r"], size=FS_M)
    t.toprule()
    t.row(["", ("score", {"align": "r"})], size=FS_S)
    t.midrule()
    t.group(f"Ranking: Recall@10, LoCoMo, {N(RET, {'dataset': 'LoCoMo', 'metric': 'R@10', 'ranker': 'BM25'}, 'queries', 'int')} questions")
    rk = lambda r: N(RET, {"dataset": "LoCoMo", "metric": "R@10", "ranker": r}, "mean", "p3")  # noqa: E731
    rows = [("Hybrid (BM25 + MiniLM)", rk("Linear (BM25, MiniLM)")),
            ("  without MiniLM (BM25 only)", rk("BM25")),
            ("  without BM25 (MiniLM only)", rk("MiniLM")),
            ("  rank fusion (RRF) instead of the score average", rk("RRF (BM25, MiniLM)"))]
    for (lab, v), st in zip(rows, marks([v for _, v in rows])):
        t.row([lab, (v, st)])
    t.midrule()
    t.group(f"Answers: token F1, Flan-T5-large, {K('answerable_questions')} LoCoMo questions")
    qa = lambda k: N(QAM, k, "F1", "p3")  # noqa: E731
    rows = [("MemRank (mixed: turns + facts + summaries)", qa("Same budget: mixed hybrid")),
            ("  turns only", qa("Top-5 Hybrid linear a=0.5 (BM25 + minilm)")),
            ("  facts only", qa("Same budget: fact hybrid")),
            ("  no memory", qa("No memory"))]
    for (lab, v), st in zip(rows, marks([v for _, v in rows])):
        t.row([lab, (v, st)])
    t.bottomrule()
    mark_note(c, 0, t.cy + 20, best="best in each block")
    c.h = t.cy + 26
    return c


def fig_tab_time():
    """Time per question: three rankers and the reader, LoCoMo turns, one CPU."""
    at("fig:tab_time")
    W = 480
    c = Canvas(W, 240)
    src = "efficiency.csv"
    t = Table(c, 0, 4, [330, 150], ["l", "r"], size=FS_M)
    t.toprule()
    t.row(["", ("ms per question", {"align": "r"})], size=FS_S)
    t.midrule()
    rows = [(lab, N(src, {"dataset": "LoCoMo (turns)", "method": key}, "ms / query", "f2"))
            for key, lab in [("BM25", "BM25"), ("Dense (minilm)", "MiniLM"),
                             ("Hybrid linear a=0.5 (BM25 + minilm)", "Hybrid (BM25 + MiniLM)")]]
    for (lab, v), st in zip(rows, marks([v for _, v in rows], higher=False)):
        t.row([lab, (v, st)])
    t.midrule()
    r = N(src, {"dataset": "LoCoMo (turns)", "method": "Reader: Flan-T5-large, top-5 hybrid turns"}, "ms / query", "int")
    t.row(["Reader: Flan-T5-large (one answer)", r])
    t.bottomrule()
    mark_note(c, 0, t.cy + 20, "rankers only.", best="fastest", second="second fastest")
    c.h = t.cy + 26
    return c



ALL = {
    "tab_ablation": fig_tab_ablation, "tab_time": fig_tab_time,
    "tab_setup": fig_tab_setup, "tab_retrieval_short": fig_tab_retrieval_short,
    "tab_retrieval_main": fig_tab_retrieval_main,
    "tab_datasets": fig_tab_datasets, "tab_readers": fig_tab_readers, "tab_more": fig_tab_more, "recall_k": fig_recall_k,
    "readers": fig_readers, "tab_units": fig_tab_units, "lambda_beta": fig_lambda_beta,
    "multihop": fig_multihop, "ablations": fig_ablations,
    # appendix
    "tab_retrieval_full": fig_tab_retrieval_full, "tsne": fig_tsne, "tab_qa_rankers": fig_tab_qa_rankers,
    "tab_judge": fig_tab_judge, "tab_granularity": fig_tab_granularity, "cost": fig_cost,
    "tab_more_cats": fig_tab_more_cats,
}


def build(out, names=None):
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names or ALL:
        start = len(nums.ROWS)
        c = ALL[name]()
        c.save(str(out / name))
        nums.save(out / f"{name}.numbers.csv", nums.ROWS[start:])
        print("wrote", name)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2:] or None)
