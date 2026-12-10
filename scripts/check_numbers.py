"""Check that every number the presentation shows comes from a file in results/.

Two passes:

1. Sources. Every row of slides/numbers.csv names a results file, a row key, a column and a format.
   The value is read again from that file, formatted again and compared with what the deck shows.
   Quoted example texts (format "text") must still be part of results/slide_examples.json.
   Rows whose source is "design" are constants of the method or the layout (k = 5, alpha = 0.5, the
   step numbers, the permutation count); they are listed in the summary, not compared with a file.

2. Coverage. All text on the slides and in the speaker notes (slides/MemRank_slides.pptx), the speaker
   script (slides/speaker_script.md) and every figure (slides/figures/<name>.svg) is scanned for numbers.
   A number passes only if the manifest lists the same value for that place (slide N or its notes, or
   fig:<name>). Names that contain digits (R@10, Llama-3.2-1B, conv-41-q40, D8:4 ...) are skipped; the
   patterns are in slides/make_deck/nums.py. The outline (slides/outline.md) may only contain numbers
   that the manifest lists for the slide it describes.

The README and docs/ are checked more loosely (pass 3, --readme): each number in its prose and tables must occur in
some file under results/ (same value at the same precision, with or without the leading zero, as a share
or a percentage). That does not prove the README quotes the right row, only that it quotes a computed
value. Record counts of the results files are accepted as values, a few sums and differences of them are
computed again (_derived), two counts with no results file are listed as not checked (README_UNCHECKED),
and command lines, version numbers and sizes on disk are skipped (README_SKIP).

  python3 scripts/check_numbers.py            # passes 1 and 2; exit 1 on any mismatch
  python3 scripts/check_numbers.py --readme   # also pass 3
  python3 scripts/check_numbers.py -v         # list every problem, not just the first 20
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "slides" / "make_deck"))

try:
    import nums  # noqa: E402
except ModuleNotFoundError:
    sys.exit("check_numbers.py needs the slide sources in slides/make_deck/, which are not in this repository.")

SLIDES = ROOT / "slides"
MANIFEST = SLIDES / "numbers.csv"
DECK = SLIDES / "MemRank_slides.pptx"
FIGS = SLIDES / "figures"


def load_manifest() -> list[dict]:
    with open(MANIFEST, newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------------ pass 1
def check_sources(rows: list[dict]) -> tuple[list[str], dict]:
    bad, counts = [], defaultdict(int)
    for r in rows:
        src = r["source"]
        if src == "design":
            counts["design"] += 1
            continue
        if not src.startswith("results/"):
            bad.append(f"{r['location']}: '{r['shown']}' has no results file ({src})")
            continue
        rel = src[len("results/"):]
        if not (ROOT / src).exists():
            bad.append(f"{r['location']}: '{r['shown']}' source {src} is missing")
            continue
        try:
            key = json.loads(r["key"])
            if r["format"] == "text":
                v = str(nums.value(rel, key))
                ok = r["shown"] in v or nums.norm(r["shown"]) in {nums.norm(t) for t in nums.tokens(v)}
                counts["text"] += 1
            else:
                again = nums.fmt(nums.value(rel, key, r["column"] or None), r["format"])
                ok = again == r["shown"]
                counts["value"] += 1
        except Exception as e:  # noqa: BLE001
            bad.append(f"{r['location']}: '{r['shown']}' could not be read from {src} {r['key']}: {e}")
            continue
        if not ok:
            shown = again if r["format"] != "text" else "(not in the example text)"
            bad.append(f"{r['location']}: shows '{r['shown']}', {src} {r['key']} [{r['column']}] gives '{shown}'")
    return bad, counts


# ------------------------------------------------------------------------------------ pass 2
def allowed_by_place(rows: list[dict]) -> dict[str, set]:
    out = defaultdict(set)
    for r in rows:
        for tok in nums.tokens(r["shown"]) or [r["shown"]]:
            out[r["location"]].add(nums.norm(tok))
    return out


NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "rel": "http://schemas.openxmlformats.org/package/2006/relationships"}


def _shape_texts(xml: bytes, body_only: bool = False) -> list[str]:
    """Text of each shape (paragraphs joined by newlines), read straight from the slide XML."""
    import xml.etree.ElementTree as ET

    out = []
    for sp in ET.fromstring(xml).iter(f"{{{NS['p']}}}sp"):
        if body_only:
            ph = sp.find(".//p:nvPr/p:ph", NS)
            if ph is None or ph.get("type") != "body":
                continue
        paras = ["".join(t.text or "" for t in p.iter(f"{{{NS['a']}}}t")) for p in sp.iter(f"{{{NS['a']}}}p")]
        if any(paras):
            out.append("\n".join(paras))
    return out


def slide_texts(deck: Path = DECK) -> list[tuple[str, str]]:
    """Every text box and the speaker notes of every slide, in deck order (no python-pptx needed)."""
    import posixpath
    import xml.etree.ElementTree as ET
    import zipfile

    z = zipfile.ZipFile(deck)

    def rels(part):
        d, f = posixpath.split(part)
        r = ET.fromstring(z.read(f"{d}/_rels/{f}.rels"))
        return {e.get("Id"): (e.get("Type").rsplit("/", 1)[1], posixpath.normpath(posixpath.join(d, e.get("Target"))))
                for e in r.iter(f"{{{NS['rel']}}}Relationship")}

    pres = "ppt/presentation.xml"
    prel = rels(pres)
    ids = [e.get(f"{{{NS['r']}}}id") for e in ET.fromstring(z.read(pres)).iter(f"{{{NS['p']}}}sldId")]
    out = []
    for i, rid in enumerate(ids, 1):
        part = prel[rid][1]
        for t in _shape_texts(z.read(part)):
            if t.strip() == str(i):          # the page number
                continue
            out.append((f"slide {i}", t))
        for kind, target in rels(part).values():
            if kind == "notesSlide":
                out += [(f"slide {i} notes", t) for t in _shape_texts(z.read(target), body_only=True)]
    return out


def svg_texts() -> list[tuple[str, str]]:
    import xml.etree.ElementTree as ET

    out = []
    for f in sorted(FIGS.glob("*.svg")):
        name = f.stem
        if not (FIGS / f"{name}.numbers.csv").exists():
            continue                          # figures of the older decks (v1, v2) are not checked
        for el in ET.parse(f).getroot().iter():
            if el.tag.endswith("}text") or el.tag == "text":
                out.append((f"fig:{name}", "".join(el.itertext())))
    return out


def script_texts() -> list[tuple[str, str]]:
    out, cur = [], None
    for ln in (SLIDES / "speaker_script.md").read_text().splitlines():
        m = re.match(r"## Slide (\d+): (.*?)(?: \(about \d+ s\))?$", ln)
        if m:
            cur = f"slide {m.group(1)} notes"
            out.append((f"slide {m.group(1)}", m.group(2)))      # the heading repeats the slide title
            continue
        if cur and ln.strip():
            out.append((cur, ln))
    return out


def outline_texts() -> list[tuple[str, str]]:
    out = []
    for ln in (SLIDES / "outline.md").read_text().splitlines():
        m = re.match(r"(\d+)\. (.*)", ln)
        if m:
            out.append((f"slide {m.group(1)}", m.group(2)))
    return out


def check_coverage(rows: list[dict]) -> tuple[list[str], int]:
    allowed = allowed_by_place(rows)
    bad, n = [], 0
    texts = ([(p, t, "deck") for p, t in slide_texts()] + [(p, t, "figure") for p, t in svg_texts()]
             + [(p, t, "speaker_script.md") for p, t in script_texts()]
             + [(p, t, "outline.md") for p, t in outline_texts()])
    for place, text, where in texts:
        ok = set(allowed.get(place, ()))
        if place.startswith("slide "):                          # a slide and its notes are one place
            base = place.replace(" notes", "")
            ok |= allowed.get(base, set()) | allowed.get(base + " notes", set())
        for tok in nums.tokens(text):
            n += 1
            if nums.norm(tok) not in ok:
                bad.append(f"{place} ({where}): '{tok}' is not in slides/numbers.csv for this place: "
                           f"…{text.strip()[:90]}…")
    return bad, n


# ------------------------------------------------------------------------------------ pass 3
README_SKIP = [
    r"`[^`]*`", r"```.*?```", r"\]\([^)]*\)", r"https?://\S+", r"\bPython 3\.\d+\+?", r"\btorch \S+", r"\btransformers \S+",
    r"\d+(\.\d+)? ?(GB|GiB|MB|KB|GHz|M parameters|B parameters)\b", r"\b\d+(\.\d+)?\s?(ms|s|min|minutes|hours|h|seconds)\b",
    r"\b(19|20)\d\d\b", r"arXiv:\d+\.\d+", r"\b\d{4}\.\d{4,5}\b", r"\bsection \d+\b", r"\b[Ee]xperiments? \d( and \d)?\b",
    r"\b(Exp\.|step|Step|Table|Figure|Slide|slide|rows?|category|categories|seed|folds?) ?\d+(-\d+)?\b",
    r"\b\d+-core\b", r"\bk ?= ?\d+\b", r"\bα ?= ?0\.\d\b", r"\bβ ?= ?0\.\d\b", r"\bλ ?= ?0(\.\d)?\b",
]


def _rows(rel: str) -> int:
    return sum(1 for _ in open(ROOT / "results" / rel)) - (1 if rel.endswith(".csv") else 0)


def _derived() -> dict[str, tuple[str, int]]:
    """README counts that are sums or differences of results files, computed again here."""
    import pandas as pd

    qa = pd.read_csv(ROOT / "results/qa_per_question_t5_flan-t5-large.csv")
    mem = pd.read_csv(ROOT / "results/qa_memory_per_question_t5_flan-t5-large.csv")
    top5 = qa[qa.condition.str.startswith("Top-5")]
    return {
        "7680": ("experiment 4 answers whose condition is not in experiment 2",
                 int((~mem.condition.isin(set(qa.condition))).sum())),
        "1652": ("experiment 2 retrieved contexts of questions with two or more evidence turns",
                 int((top5.n_evidence >= 2).sum())),
        "2547": ("judge cache v2 minus v1 (judgments added for the GPU readers)",
                 _rows("readers/judge_cache_Llama-3.2-3B-Instruct_v2.jsonl")
                 - _rows("readers/judge_cache_Llama-3.2-3B-Instruct_v1.jsonl")),
    }


# README numbers that no results file holds, with where they come from (reported, not compared).
README_UNCHECKED = {
    "180653": "distinct LongMemEval turn texts; recount with memrank.corpora.load_longmemeval() (needs data/)",
    "1809": "answers generated in one timed Llama-3.2-1B session (run log, not saved in results/)",
}


def results_values() -> set[str]:
    vals, raw = set(), set()
    for f in (ROOT / "results").rglob("*"):
        if f.suffix in (".csv", ".jsonl"):                # record counts (answers, judgments, rows)
            n = _rows(str(f.relative_to(ROOT / "results")))
            vals |= {str(n), str(n + 1)}
        if f.suffix not in (".csv", ".md", ".json") or f.stat().st_size > 30_000_000:
            continue
        raw |= set(re.findall(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?", f.read_text(errors="ignore")))
    for tok in raw:
        tok = tok.replace(",", "").rstrip(".")
        try:
            v = float(tok)
        except ValueError:
            continue
        vals.add(nums.norm(tok))
        for d in range(0, 5):                           # every rounding a text could show
            vals.add(nums.norm(f"{v:.{d}f}"))
            vals.add(nums.norm(f"{v * 100:.{d}f}"))
            vals.add(nums.norm(f"{-v:.{d}f}"))
    return vals


def readme_texts() -> list[tuple[str, str]]:
    """README.md (without its reference list) and every page under docs/."""
    out = [("README", (ROOT / "README.md").read_text().split("\n## References", 1)[0])]
    out += [(f"docs/{p.name}", p.read_text()) for p in sorted((ROOT / "docs").glob("*.md"))]
    return out


def check_readme() -> tuple[list[str], int]:
    vals = results_values()
    derived = _derived()
    bad, n = [], 0
    unchecked = set()
    for name, text in readme_texts():
        for pat in README_SKIP:
            text = re.sub(pat, " ", text, flags=re.S)
        b, k = _check_text(name, text, vals, derived, unchecked)
        bad += b
        n += k
    global README_UNCHECKED_SEEN
    README_UNCHECKED_SEEN = sorted(unchecked)
    return bad, n


def _check_text(name, text, vals, derived, unchecked):
    bad, n = [], 0
    for ln in text.splitlines():
        for tok in nums.tokens(ln):
            n += 1
            v = nums.norm(tok)
            if v in vals or v.lstrip("-") in vals or (v.isdigit() and int(v) <= 20):  # small counts read as words
                continue
            if v in derived:
                what, again = derived[v]
                if str(again) == v:
                    continue
                bad.append(f"{name}: '{tok}' ({what}) is now {again}")
                continue
            if v in README_UNCHECKED:
                unchecked.add(f"{tok}: {README_UNCHECKED[v]}")
                continue
            bad.append(f"{name}: '{tok}' is not in any results file: …{ln.strip()[:100]}…")
    return bad, n


README_UNCHECKED_SEEN: list[str] = []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--readme", action="store_true", help="also check the README and docs/ (pass 3)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    rows = load_manifest()
    bad1, counts = check_sources(rows)
    bad2, ntok = check_coverage(rows)
    bad = bad1 + bad2
    print(f"slides/numbers.csv: {len(rows)} rows; {counts['value']} values and {counts['text']} quoted texts "
          f"re-read from results/, {counts['design']} design constants")
    print(f"pass 1 (values match their source): {len(bad1)} problems")
    print(f"pass 2 (every number shown is in the manifest): {ntok} numbers scanned, {len(bad2)} problems")
    if a.readme:
        bad3, n3 = check_readme()
        print(f"pass 3 (README and docs/ numbers occur in results/): {n3} numbers scanned, {len(bad3)} problems")
        for u in README_UNCHECKED_SEEN:
            print(f"  not checked: {u}")
        bad += bad3
    for b in bad if a.verbose else bad[:20]:
        print("  " + b)
    if len(bad) > 20 and not a.verbose:
        print(f"  ... {len(bad) - 20} more (use -v)")
    print("OK" if not bad else "FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
