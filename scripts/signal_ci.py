"""95% bootstrap intervals for the personal-signal tests in docs/results.md (paired change in NDCG@10 per question).

LoCoMo rows are rebuilt from results/memory_signal_sweep.csv with the weights that leave-one-conversation-out
CV picked (results/memory_signal_cv_choices.csv), exactly as run_memory.py does for memory_significance.md.
The adversarial-only row (descriptive, no test) applies the speaker weight picked without adversarial questions.
LongMemEval rows come from results/longmemeval_signal_per_query.csv (written by run_more_datasets.py).
Each interval is the 2.5th and 97.5th percentile of 10,000 resampled means over questions (seed 0).

Writes results/signal_ci.csv. Usage: python3 scripts/signal_ci.py   (reads results/ only, a few seconds)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
B, SEED = 10_000, 0
SCOPES = {"all questions": (1, 2, 3, 4, 5), "categories 1-4 (adversarial excluded)": (1, 2, 3, 4),
          "adversarial only": (5,)}
# CV picks used per scope; the adversarial-only row applies the weight picked without adversarial questions
SCOPE_KEY = {"all questions": "all", "categories 1-4 (adversarial excluded)": "answerable",
             "adversarial only": "answerable"}
# (dataset, questions, granularity, variant or signal, subset)
ROWS = [
    ("LoCoMo", "categories 1-4 (adversarial excluded)", "turn", "+ profile", ""),
    ("LoCoMo", "all questions", "turn", "+ profile", ""),
    ("LoCoMo", "all questions", "mixed", "+ profile", ""),
    ("LoCoMo", "categories 1-4 (adversarial excluded)", "turn", "+ recency", ""),
    ("LoCoMo", "adversarial only", "turn", "+ profile", ""),
    ("LongMemEval", "all questions", "turn", "recency", ""),
    ("LongMemEval", "all questions", "session", "recency", ""),
    ("LongMemEval", "all questions", "session", "recency", "temporal-reasoning"),
    ("LongMemEval", "all questions", "session", "recency", "knowledge-update"),
]


def boot(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def locomo_diffs(sw: pd.DataFrame, ch: pd.DataFrame, scope: str, g: str, v: str) -> np.ndarray:
    ss = sw[sw.category.isin(SCOPES[scope]) & (sw.granularity == g)]
    picks = ch[(ch.questions == SCOPE_KEY[scope]) & (ch.granularity == g) & (ch.variant == v)]
    base, sig = [], []
    for r in picks.itertuples():
        t = ss[ss.conv == r.held_out]
        base.append(t[(t.lam == 0) & (t.beta == 0)].set_index("qid")["NDCG@10"])
        sig.append(t[(t.lam == r.lam) & (t.beta == r.beta)].set_index("qid")["NDCG@10"])
    b, s = pd.concat(base), pd.concat(sig)
    return (s.loc[b.index] - b).to_numpy()


def main() -> None:
    sw = pd.read_csv(RES / "memory_signal_sweep.csv")
    ch = pd.read_csv(RES / "memory_signal_cv_choices.csv")
    lme_path = RES / "longmemeval_signal_per_query.csv"
    lme = pd.read_csv(lme_path) if lme_path.exists() else None
    rng = np.random.default_rng(SEED)
    out = []
    for ds, scope, g, v, sub in ROWS:
        if ds == "LoCoMo":
            d = locomo_diffs(sw, ch, scope, g, v)
        else:
            if lme is None:
                print(f"skip {ds} {g} {sub}: {lme_path.name} missing (run scripts/run_more_datasets.py)")
                continue
            t = lme[lme.granularity == g]
            if sub:
                t = t[t.category == sub]
            d = (t["NDCG@10 + signal (CV)"] - t["NDCG@10 hybrid"]).to_numpy()
        lo, hi = boot(d, rng)
        out.append({"dataset": ds, "questions": scope, "granularity": g, "variant": v, "subset": sub or "all",
                    "n": len(d), "mean diff": d.mean(), "ci_low": lo, "ci_high": hi})
    df = pd.DataFrame(out)
    df.to_csv(RES / "signal_ci.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
