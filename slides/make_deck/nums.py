"""Every number the deck shows comes through this module.

    N(source, key, column, fmt)  reads one value from a file in results/, formats it and records
                                 where it is shown (slide, notes or figure) in a manifest.
    T(text, source, key)         records a quoted text from results/slide_examples.json (dates and
                                 numbers inside quotes are then traced to that file too).
    S(text, why)                 records a design constant that is not a result (k = 5, alpha = 0.5,
                                 the step numbers of the method); listed as such, not checked.

The manifest is written to slides/numbers.csv; scripts/check_numbers.py reads every source again,
re-formats the value and compares it with what the deck shows, then scans all slide text, notes and
figure text for numbers that are not in the manifest.
"""
from __future__ import annotations

import math

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
MINUS = "−"

# which script writes each results file (first matching rule wins)
PRODUCER = [
    (r"^slide_numbers\.csv$|^slide_examples\.json$|^ablation_ci\.csv$", "scripts/slide_numbers.py"),
    (r"^evidence_ranks_full|^speaker_signal_ranks|^multievidence_ranks_hybrid|^score_gap_hybrid", "scripts/full_rankings.py"),
    (r"^baseline_tests|^tables/baseline_tests|^tuned_baselines", "scripts/baseline_tests.py"),
    (r"^tsne_conv41_minilm", "scripts/tsne_minilm.py"),
    (r"^more_corpus_stats", "scripts/corpus_stats.py"),
    (r"^signal_ci", "scripts/signal_ci.py"),
    (r"^recall_at_k_curve|^tsne_conv41_tfidf|^multievidence_ranks\.csv", "scripts/slide_data.py"),
    (r"^(longmemeval|perltqa)_", "scripts/run_more_datasets.py"),
    (r"^qa_more_", "scripts/run_qa_more.py"),
    (r"^qa_memory_", "scripts/run_qa_memory.py"),
    (r"^qa_", "scripts/run_qa.py"),
    (r"^memory_", "scripts/run_memory.py"),
    (r"^retrieval_|^rankings_top20|^data_stats", "scripts/run_retrieval.py"),
    (r"^sweep_|^hyperparameter_sweeps", "scripts/run_sweeps.py"),
    (r"^ablations", "scripts/ablations.py"),
    (r"^efficiency", "scripts/run_efficiency.py"),
    (r"^multihop_", "scripts/analyze_multihop.py"),
    (r"^case_study", "scripts/case_study.py"),
    (r"^readers/judge_audit", "scripts/audit_judge.py"),
    (r"^readers/judge_checks", "scripts/judge_answers.py"),
    (r"^readers/answers_", "scripts/run_readers.py + scripts/judge_answers.py"),
    (r"^readers/(summary|tests)", "scripts/summarize_readers.py"),
]


def producer(src: str) -> str:
    for pat, s in PRODUCER:
        if re.search(pat, src):
            return s
    return "?"


# ----------------------------------------------------------------------------- reading
@lru_cache(maxsize=None)
def _table(src: str) -> pd.DataFrame:
    return pd.read_csv(RES / src, dtype=str, keep_default_na=False)


@lru_cache(maxsize=None)
def _md(src: str) -> list:
    """Pipe tables of a markdown file as [(heading, DataFrame of str)], in order."""
    out, head, rows = [], "", []

    def flush():
        if rows:
            out.append((head, pd.DataFrame(rows[1:], columns=rows[0])))
        rows.clear()

    for ln in (RES / src).read_text().splitlines():
        if ln.startswith("#"):
            flush()
            head = ln.lstrip("#").strip()
        elif ln.startswith("|"):
            cells = [x.strip() for x in ln.strip().strip("|").split("|")]
            if all(set(x) <= set(":- ") for x in cells):
                continue
            rows.append(cells)
        else:
            flush()
    flush()
    return out


@lru_cache(maxsize=None)
def _json(src: str):
    return json.loads((RES / src).read_text())


def value(src: str, key, col=None):
    """One value from results/src.
    csv: key is a dict {column: value} that must select exactly one row (or a string that is
    matched against the first column); col names the column. Numbers come back as float.
    json: key is a list path into the document; col is unused."""
    if src.endswith(".json"):
        v = _json(src)
        for k in key:
            v = v[k]
        return v
    if src.endswith(".md"):
        key = dict(key)
        sec = key.pop("_section", "")
        hits = []
        for head, t in _md(src):
            if sec not in head or col not in t.columns or not all(k in t.columns for k in key):
                continue
            m = pd.Series(True, index=t.index)
            for k, v in key.items():
                m &= t[k] == str(v)
            hits += [r[col] for _, r in t[m].iterrows()]
        if len(hits) != 1:
            raise KeyError(f"{src} {key} {sec!r}: {len(hits)} rows")
        try:
            return float(hits[0].lstrip("+"))
        except ValueError:
            return hits[0]
    t = _table(src)
    if isinstance(key, str):
        key = {t.columns[0]: key}
    m = pd.Series(True, index=t.index)
    for k, v in key.items():
        m &= t[k] == str(v)
    rows = t[m]
    if len(rows) != 1:
        raise KeyError(f"{src} {key}: {len(rows)} rows")
    s = rows.iloc[0][col]
    try:
        return float(s)
    except ValueError:
        return s


def check_text(text: str, path: list) -> bool:
    v = str(value("slide_examples.json", path))
    return all(p in v for p in (q.strip(" .,") for q in text.replace("[", "").replace("]", "").split("…")) if p)


def _num(src, key):
    """Shorthand for results/slide_numbers.csv."""
    return value("slide_numbers.csv", {"key": key}, "value")


# ---------------------------------------------------------------------------- formatting
def _p(s: str) -> str:
    """Drop the leading zero (.677) and use a real minus sign."""
    neg = s.startswith("-")
    s = s.lstrip("-")
    if s.startswith("0."):
        s = s[1:]
    return (MINUS if neg else "") + s


def fmt(v, f: str) -> str:
    if f == "raw":
        return str(v)
    v = float(v)
    if f in ("p1", "p2", "p3", "p4"):           # .7 / .68 / .677 / .6775
        return _p(f"{v:.{f[1]}f}")
    if f in ("d2z", "d3z"):                     # signed, but a value that rounds to zero is "0"
        s = fmt(v, f[:2])
        return "0" if float(s.replace(MINUS, "-").lstrip("+") or 0) == 0 else s
    if f in ("d1", "d2", "d3", "d4"):           # signed difference: +.050 / −.044
        s = _p(f"{v:.{f[1]}f}")
        return s if s.startswith(MINUS) else "+" + s
    if f in ("f0", "f1", "f2", "f3"):           # fixed with leading digit: 1.00, 14.8
        s = f"{v:,.{f[1]}f}"
        return s.replace("-", MINUS)
    if f == "int":                              # 1,982
        return f"{round(v):,}"
    if f in ("pct0", "pct1"):                   # 68% / 67.7%
        return f"{v * 100:.{f[3]}f}%"
    if f in ("pts0", "pts1"):                   # points: 8.4
        return f"{v * 100:.{f[3]}f}"
    if f in ("dpts0", "dpts1"):                 # signed points: +8.4
        s = f"{v * 100:.{f[4]}f}"
        return s.replace("-", MINUS) if v < 0 else "+" + s
    if f == "pceil":                            # ≤ .002: an upper bound rounded up, for a p that varies by seed
        return "≤ " + _p(f"{math.ceil(v * 1000) / 1000:.3f}")
    if f == "pval":                             # < .001 / .004 / .029 / .47
        if v < 0.001:
            return "< .001"
        if v >= 0.995:
            return "1"
        return _p(f"{v:.3f}") if v < 0.1 else _p(f"{v:.2f}")
    if f == "g":                                # 0.3 / 0.05 / 4
        return f"{v:g}"
    if f == "ms":                               # 2.40 -> 2.4
        return f"{v:.1f}"
    raise ValueError(f)


# ------------------------------------------------------------------------------ manifest
ROWS: list[dict] = []
_where = ["?"]


def at(loc: str) -> None:
    """Set where the next numbers are shown: 'slide 7', 'slide 7 notes' or 'fig:name'."""
    _where[0] = loc


def where() -> str:
    return _where[0]


def N(src: str, key, col=None, f: str = "p3", loc: str | None = None) -> str:
    s = fmt(value(src, key, col), f)
    ROWS.append({"location": loc or _where[0], "shown": s, "source": f"results/{src}",
                 "key": json.dumps(key, ensure_ascii=False), "column": col or "", "format": f,
                 "script": producer(src)})
    return s


def K(key: str, f: str = "int", loc: str | None = None) -> str:
    """A number from results/slide_numbers.csv."""
    return N("slide_numbers.csv", {"key": key}, "value", f, loc)


def T(text: str, path: list, loc: str | None = None) -> str:
    """A quoted text from results/slide_examples.json; numbers inside it are traced to that file."""
    v = str(value("slide_examples.json", path))
    for piece in (p.strip(" .,") for p in text.replace("[", "").replace("]", "").split("…")):
        if piece and piece not in v:
            raise ValueError(f"{piece!r} is not part of slide_examples.json {path}")
    for tok in tokens(text):
        ROWS.append({"location": loc or _where[0], "shown": tok, "source": "results/slide_examples.json",
                     "key": json.dumps(path, ensure_ascii=False), "column": "", "format": "text",
                     "script": producer("slide_examples.json")})
    return text


def S(text: str, why: str, loc: str | None = None) -> str:
    """A design constant or label (not a result): recorded, listed as 'design', not checked against a file."""
    for tok in tokens(text) or [text]:
        ROWS.append({"location": loc or _where[0], "shown": tok, "source": "design", "key": why,
                     "column": "", "format": "design", "script": ""})
    return text


COLS = ["location", "shown", "source", "key", "column", "format", "script"]


def load(path: Path) -> None:
    """Add the rows of a saved manifest (a figure's <name>.numbers.csv) to this one."""
    with open(path, newline="") as fh:
        ROWS.extend(csv.DictReader(fh))


def save(path: Path, rows: list | None = None) -> None:
    cols = COLS
    seen, out = set(), []
    for r in (ROWS if rows is None else rows):
        k = tuple(r[c] for c in cols)
        if k not in seen:
            seen.add(k)
            out.append(r)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)


# ------------------------------------------------------------------------- number tokens
# Text that contains digits but is a name, not a quantity: metric names (R@10, NDCG@10), model
# names, dataset ids (D8:4, F3:2, S8, conv-41, q40), course and figure labels.
IGNORE = [
    r"[A-Za-z]+@\d+", r"@k", r"Llama[- ]3\.2[- ][13]B(-Instruct)?", r"(Meta-)?Llama-3-8B(-Instruct)?", r"BM25", r"RM3", r"\bF1\b", r"\b2D\b", r"Llama 3 8B", r"Qwen 2\.5 7B", r"\b7-8B\b", r"Qwen2\.5-7B(-Instruct)?", r"\bA100\b", r"\bfp16\b", r"\bbf16\b", r"Flan-T5(-large)?", r"\bT5\b", r"Mem0",
    r"MiniLM(-L6(-v2)?)?", r"all-MiniLM-L6-v2", r"\bL6\b", r"\bD\d+:\d+\b", r"\bF\d+:\d+\b", r"\bS\d+\b",
    r"conv-\d+(-q\d+)?", r"\bq\d+\b", r"CS\s?410", r"\b[0-9a-f]{8}\b", r"gpt4_[0-9a-f]+", r"\bC[123]\b",
    r"\bH_u\b", r"\bM_u\b", r"\b[A-Z]?\d+[a-z]?\)", r"GPT-4o?", r"bge|e5", r"LoCoMo-?\d*", r"MSC",
    r"\bExp\. \d\b", r"\bv[12]\b", r"\b202\d\b", r"\bp95\b", r"\bk\s?=\s?1\.\.20\b",
]
_IGN = re.compile("|".join(f"(?:{p})" for p in IGNORE))
_NUM = re.compile(r"[+\-−]?(?:\d[\d,]*\.?\d*|\.\d+)%?")


def tokens(text: str) -> list[str]:
    t = _IGN.sub(" ", text)
    out = []
    for m in _NUM.finditer(t):
        s = m.group().rstrip(",.")
        if s in ("", "+", "-", MINUS):
            continue
        out.append(s)
    return out


def norm(tok: str) -> str:
    """Compare numbers by value and precision, ignoring sign style and thousands commas."""
    s = tok.replace(MINUS, "-").replace(",", "").lstrip("+")
    s = s.rstrip("%")
    if s.startswith("-."):
        s = "-0" + s[1:]
    elif s.startswith("."):
        s = "0" + s
    return s
