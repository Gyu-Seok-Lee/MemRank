"""Figures for the README and slides, from the CSVs written by run_retrieval.py."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
if not (RES / "retrieval_main.csv").exists():
    sys.exit("run scripts/run_retrieval.py first")

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# 1. Recall@k curves per method
main = pd.read_csv(RES / "retrieval_main.csv", index_col=0)
ks = [1, 5, 10, 20]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for m, r in main.iterrows():
    if m.startswith("Hybrid linear"):
        continue
    ax.plot(ks, [r[f"R@{k}"] for k in ks], marker="o", label=m)
ax.set_xticks(ks)
ax.set_xlabel("k (turns retrieved)")
ax.set_ylabel("Evidence recall@k")
ax.set_title("Evidence-turn retrieval on LoCoMo")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "recall_at_k.png", dpi=200)

# 2. Recall@10 by question category
cat = pd.read_csv(RES / "retrieval_by_category.csv", index_col=0)
keep = [m for m in cat.index if not m.startswith("Hybrid linear")]
ax = cat.loc[keep].T.plot.bar(figsize=(7.4, 4.8), width=0.8)
ax.set_ylabel("Recall@10")
ax.set_title("Recall@10 by question category")
ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
plt.xticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "recall10_by_category.png", dpi=200)

# 3. Linear fusion sweep
sw = pd.read_csv(RES / "retrieval_alpha_sweep.csv", index_col=0)
fig, ax = plt.subplots(figsize=(6.0, 3.8))
for met in ("R@10", "NDCG@10", "MRR"):
    ax.plot(sw.index, sw[met], marker="o", label=met)
ax.set_xlabel("alpha (0 = BM25 only, 1 = second ranker only)")
partner = (sw.index.name or "").split("(", 1)[-1].rstrip(")").replace("minilm", "MiniLM")
ax.set_title(f"Linear score fusion: {partner}" if "(" in (sw.index.name or "") else "Linear score fusion")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fusion_alpha_sweep.png", dpi=200)
print("wrote", sorted(p.name for p in FIG.glob("*.png")))

# 4. Recall@10 vs. all-evidence recall@10 by category (best lexical methods)
gap = pd.read_csv(RES / "retrieval_recall_gap_by_category.csv")
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
hyb = "Hybrid linear a=0.5 (BM25 + minilm)"
for ax, m in zip(axes, ["BM25 + RM3", hyb if hyb in set(gap.method) else "QL Dirichlet"]):
    g = gap[gap.method == m]
    x = range(len(g))
    ax.bar([i - 0.2 for i in x], g["R@10"], width=0.4, label="Recall@10")
    ax.bar([i + 0.2 for i in x], g["AllR@10"], width=0.4, label="All-evidence recall@10")
    ax.set_xticks(list(x))
    ax.set_xticklabels([c.split(" ", 1)[1] for c in g.category], fontsize=8)
    ax.set_title(m.replace("a=0.5", "\u03b1 = 0.5").replace("minilm", "MiniLM"))
axes[0].set_ylabel("Score")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=9, frameon=False, ncol=2, loc="lower center")
fig.suptitle("Multi-hop: one evidence turn is often found, all of them rarely")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / "all_evidence_gap.png", dpi=200)
print("wrote all_evidence_gap.png")

# 5. QA experiment: answer F1 per memory condition and by evidence coverage
qa_files = sorted(RES.glob("qa_per_question_*.csv"))
if qa_files:
    qa = pd.read_csv(qa_files[0])
    order = list(dict.fromkeys(qa.condition))
    f1 = qa.groupby("condition").F1.mean().reindex(order)
    multi = qa[(qa.n_evidence >= 2) & qa.condition.str.startswith("Top-")].copy()
    multi["coverage"] = pd.cut(multi.evidence_recall_in_context, [-0.01, 0.0, 0.999, 1.0],
                               labels=["none", "part", "all"])
    cov = multi.groupby("coverage", observed=False).F1.mean()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw={"width_ratios": [2.2, 1]})
    labels = [c.replace("Top-5 ", "").replace("Hybrid linear a=0.5 ", "Hybrid\n").replace("Oracle evidence", "Oracle")
              for c in f1.index]
    axes[0].bar(range(len(f1)), f1.values, color=["#999999"] + ["#4C72B0"] * (len(f1) - 2) + ["#55A868"])
    axes[0].set_xticks(range(len(f1)))
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Answer token F1")
    axes[0].set_title("Reader F1 with top-5 memory")
    axes[1].bar(cov.index.astype(str), cov.values, color="#C44E52")
    axes[1].set_title("Multi-evidence questions:\nF1 by evidence in top-5", fontsize=10)
    for ax in axes:
        for p_ in ax.patches:
            ax.annotate(f"{p_.get_height():.2f}", (p_.get_x() + p_.get_width() / 2, p_.get_height()),
                        ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "qa_f1.png", dpi=200)
    print("wrote qa_f1.png")

# 6. Memory granularity: ranking (experiment 3) and answer F1 at the same word budget (experiment 4)
if (RES / "memory_granularity.csv").exists():
    g = pd.read_csv(RES / "memory_granularity.csv", index_col=[0, 1])
    hyb = g.xs("Hybrid", level=1)
    qa_mem = sorted(RES.glob("qa_memory_summary_*.csv"))
    fig, axes = plt.subplots(1, 2 if qa_mem else 1, figsize=(10.0 if qa_mem else 5.2, 4.0), squeeze=False)
    ax = axes[0][0]
    ax.bar(hyb.index, hyb["NDCG@10"], color="#4C72B0")
    ax.set_ylabel("NDCG@10 (hybrid)")
    ax.set_title("Ranking each memory type\n(scores not comparable across types)", fontsize=10)
    if qa_mem:
        q = pd.read_csv(qa_mem[0], index_col=0)
        short = {"No memory": "none", "Oracle evidence": "oracle"}
        lab = [short.get(c, c.replace("Top-5 Hybrid linear a=0.5 (BM25 + minilm)", "turns")
                       .replace("Same budget: ", "").replace(" hybrid", "")
                       .replace(" + profile (CV on 1-4)", "\n+ profile")) for c in q.index]
        col = ["#999999"] + ["#4C72B0"] * (len(q) - 2) + ["#55A868"]
        axes[0][1].bar(range(len(q)), q["F1"], color=col)
        axes[0][1].set_xticks(range(len(q)))
        axes[0][1].set_xticklabels(lab, fontsize=8)
        axes[0][1].set_ylabel("Answer token F1")
        axes[0][1].set_title("Flan-T5 answer F1, same number of words", fontsize=10)
    for ax in axes[0]:
        for p_ in ax.patches:
            ax.annotate(f"{p_.get_height():.2f}", (p_.get_x() + p_.get_width() / 2, p_.get_height()),
                        ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "memory_granularity.png", dpi=200)
    print("wrote memory_granularity.png")
