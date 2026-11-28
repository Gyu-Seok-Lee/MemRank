"""How well do the answer scores of experiment 8 agree with a blind label check?

Two sets of 100 answers each, labeled correct (1) or wrong (0) from the question, the gold answer and the
prediction only, without seeing any score. Labeling rule: correct if it states the gold answer's facts
(paraphrase, word order and extra detail are fine); wrong if a fact is different or missing (a partial
list or a partial description is wrong), if it is about a different person, if a date is relative or off
("last Friday", 4 Nov for 5 Nov), or if it says the information is not known.

- results/readers/judge_audit.csv, the development set. These 100 answers were drawn by hand-run code that
  was not saved, so the draw cannot be repeated. The first judge (v1) was checked on them, and its errors led
  to the changes in judge v2 (see scripts/judge_answers.py), so judge v2's agreement on this set is optimistic.
  Two labels were corrected on a second pass because they broke the rule above ("Joyful." for "a sense of
  joy and freedom" is partial; conv-43-q135 names John for a question about Tim); both are now 0.
- results/readers/judge_audit_heldout.csv, the held-out set, drawn by `--draw` below (seed 1, uniform over all
  7,500 answers, excluding the development set) after judge v2 was frozen, and labeled before any of its
  scores were looked at. This is the set to quote.

Writes results/readers/judge_audit.md: for each set, how often the LLM judge (v2, and v1 on the development
set), exact match and F1 >= 0.5 agree with the labels, how many answers each accepts, and how many it wrongly
accepts or rejects; plus an exact McNemar test of the judge against EM and against F1 >= 0.5 on the paired
labels, and the judge's wrong accepts by reader.

  python scripts/audit_judge.py           # report
  python scripts/audit_judge.py --draw    # (already done) write the unlabeled held-out sample
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results" / "readers"
KEY = ["reader", "qid", "condition"]


def answers() -> pd.DataFrame:
    return pd.concat([pd.read_csv(f, keep_default_na=False) for f in sorted(RES.glob("answers_*.csv"))])


def draw(n: int = 100, seed: int = 1) -> None:
    """Write judge_audit_heldout.csv with an empty label column: question, gold and prediction only."""
    from memrank.data import load_locomo
    out = RES / "judge_audit_heldout.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; it is the labeled held-out set and is not redrawn")
    questions = {q.qid: q.question for c in load_locomo() for q in c.queries}
    dev = pd.read_csv(RES / "judge_audit.csv", keep_default_na=False)[KEY]
    a = answers().merge(dev, on=KEY, how="left", indicator=True)
    a = a[a._merge == "left_only"].sort_values(KEY).reset_index(drop=True)
    s = a.sample(n, random_state=seed)
    s["question"] = s.qid.map(questions)
    s["label"] = ""
    s[KEY + ["question", "gold", "pred", "label"]].to_csv(out, index=False)
    print(f"wrote {out} ({len(s)} answers, unlabeled)")


def mcnemar(a: pd.Series, b: pd.Series, truth: pd.Series) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on which of two scores agrees with the labels."""
    ra, rb = a == truth, b == truth
    x, y = int((ra & ~rb).sum()), int((~ra & rb).sum())
    k, n = min(x, y), x + y
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return x, y, p


def table(m: pd.DataFrame, scores: dict[str, pd.Series]) -> list[str]:
    ok = m.label == 1
    rows = [{"score": name, "agrees with labels": f"{int((acc == ok).sum())}/{len(m)}", "accepts": int(acc.sum()),
             "wrongly accepts": int((acc & ~ok).sum()), "wrongly rejects": int((~acc & ok).sum())}
            for name, acc in scores.items()]
    j = scores["LLM judge (v2)"]
    lines = [pd.DataFrame(rows).to_markdown(index=False), ""]
    for other in ("Exact match", "F1 >= 0.5"):
        x, y, p = mcnemar(j, scores[other], ok)
        lines.append(f"- Judge v2 vs {other}: the judge alone is right on {x}, {other} alone on {y} "
                     f"(exact McNemar p = {p:.2f}).")
    fa = (j & ~ok)
    lines.append("- Judge v2 wrong accepts by reader: " + ", ".join(
        f"{r} {int(fa[m.reader == r].sum())}/{int((m.reader == r).sum())}" for r in sorted(m.reader.unique())) + ".")
    return lines + [""]


def scores_for(m: pd.DataFrame) -> dict[str, pd.Series]:
    return {"LLM judge (v2)": m.judge.astype(float) == 1, "Exact match": m.EM.astype(float) == 1,
            "F1 >= 0.5": m.F1.astype(float) >= 0.5}


def main() -> None:
    ans = answers()
    md = ["# Blind check of the answer scores (experiment 8)\n",
          "Labeling rule and how each set was drawn: scripts/audit_judge.py. 100 answers give a rough estimate "
          "(about +-6 points at 95% for an agreement near 90%).\n"]
    held = RES / "judge_audit_heldout.csv"
    if held.exists():
        lab = pd.read_csv(held, keep_default_na=False)
        assert (lab.label.astype(str).isin(["0", "1"])).all(), "held-out set is not fully labeled"
        lab["label"] = lab.label.astype(int)
        m = lab.merge(ans[KEY + ["F1", "EM", "judge"]], on=KEY)
        assert len(m) == len(lab)
        md += [f"## Held-out set (quote this one)\n",
               f"{len(m)} answers drawn after judge v2 was frozen; {int(m.label.sum())} labeled correct.\n"]
        md += table(m, scores_for(m))
    lab = pd.read_csv(RES / "judge_audit.csv", keep_default_na=False)
    m = lab.merge(ans[KEY + ["F1", "EM", "judge"]], on=KEY)
    assert len(m) == len(lab), "some audited answers are missing from answers_*.csv"
    sc = scores_for(m)
    v1 = RES / "judge_cache_Llama-3.2-3B-Instruct_v1.jsonl"
    if v1.exists():
        c = {(r["qid"], r["gold"], r["pred"]): r["p_yes"] for r in map(json.loads, v1.open())}
        sc = {"LLM judge (v1)": pd.Series([c[(r.qid, r.gold, r.pred)] >= 0.5 for r in m.itertuples()],
                                          index=m.index), **sc}
    md += ["## Development set (used to fix the judge, so optimistic for v2)\n",
           f"{len(m)} answers; {int(m.label.sum())} labeled correct. v1 used P(Yes) >= 0.5 and the prompt "
           "without the abstention rule.\n"]
    md += table(m, sc)
    (RES / "judge_audit.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draw", action="store_true", help="write the unlabeled held-out sample")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    draw() if a.draw else main()
