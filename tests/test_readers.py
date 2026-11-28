"""Small pure functions behind experiment 8: answer normalization, the question sample, the test corrections."""
import sys
from collections import Counter, namedtuple
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from memrank.metrics import exact_match, token_f1  # noqa: E402
from audit_judge import mcnemar  # noqa: E402
from run_readers import sample_questions  # noqa: E402
from summarize_readers import holm_adjust  # noqa: E402


def test_exact_match_and_f1_normalization():
    assert exact_match("Kyle, and Sara.", "kyle sara") == 1.0      # case, punctuation, "and" removed
    assert exact_match("in May 2023", "May 2023") == 0.0
    assert abs(token_f1("in May 2023", "May 2023") - 0.8) < 1e-9


def test_sample_questions_is_stratified_and_fixed():
    Q = namedtuple("Q", "qid category")
    qs = [Q(f"q{i}", 1 + i % 4) for i in range(400)]
    a, b = sample_questions(qs, 100, 0), sample_questions(qs, 100, 0)
    assert [q.qid for q in a] == [q.qid for q in b]                # same seed, same sample
    assert Counter(q.category for q in a) == {1: 25, 2: 25, 3: 25, 4: 25}
    assert sample_questions(qs, 0, 0) == qs


def test_holm_and_mcnemar():
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]   # step-down, monotone
    truth = pd.Series([True] * 6 + [False] * 4)
    a = pd.Series([True] * 6 + [False] * 4)                       # always right
    b = pd.Series([False] * 3 + [True] * 3 + [False] * 4)         # wrong on the first three
    x, y, p = mcnemar(a, b, truth)
    assert (x, y) == (3, 0) and abs(p - 0.25) < 1e-9
