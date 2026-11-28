"""Shared helpers for the figure modules (figs_story.py, figs_results.py).

Every number drawn in a figure goes through nums.N / nums.K (a value read from results/),
nums.T (a quoted text from results/slide_examples.json) or nums.S (a design constant such as an
axis tick or the k of top-k), so that scripts/check_numbers.py can trace it.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from svgkit import *  # noqa: F401,F403,E402
from svgkit import rich_lines, rich_para, bubble, cylinder, text_width, wrap  # noqa: F401,E402
import nums  # noqa: E402
from nums import N, K, T, S, at, MINUS  # noqa: F401,E402

EX = "slide_examples.json"


def tick(v, f=None):
    """An axis tick or other design constant, recorded as such."""
    s = f(v) if f else (f"{v:g}" if not isinstance(v, str) else v)
    return S(s.replace("-", MINUS), "axis tick / design constant")


def M(t, **kw):
    """Math run (FreeSerif italic)."""
    d = {"family": SERIF, "italic": True}
    d.update(kw)
    return (t, d)


def R(t, **kw):
    """Upright math run (FreeSerif)."""
    d = {"family": SERIF}
    d.update(kw)
    return (t, d)


def sub(t, **kw):
    """Subscript in math, never below the smallest text size."""
    d = {"family": SERIF, "italic": True, "sub": True, "size": FS_S}
    d.update(kw)
    return (t, d)


def note(c, x, y, s, width=None, color=MUTED, size=FS_S, **kw):
    if width:
        return c.para(x, y, s, width, size=size, color=color, lh=1.35, **kw)
    c.text(x, y, s, size=size, color=color, **kw)
    return 1


def ex(*path):
    return nums.value(EX, list(path))


def quote(text, *path):
    """A verbatim quote (pieces joined by '…') of the example at path; checked and traced."""
    return T(text, list(path))


def unit_body(u):
    """Turn text without its 'Name: ' prefix."""
    t = u["text"]
    if u.get("kind") == "turn" and t.startswith(u["owner"] + ":"):
        t = t[len(u["owner"]) + 1:].strip()
    return t


def fit_words(c, text, width, size, weight=400, italic=False):
    """Cut text at a word boundary so it fits width, ending with an ellipsis."""
    if text_width(text, size, weight, italic) <= width:
        return text
    w = text.split()
    while w and text_width(" ".join(w) + " …", size, weight, italic) > width:
        w = w[:-1]
    return " ".join(w).rstrip(",.;:!?") + " …"


def initials(name, other):
    """Speaker badge label: one letter, two when both speakers share an initial (John / James)."""
    return name[:2] if other and other[0] == name[0] else name[0]
