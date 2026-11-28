"""Build the MemRank deck (python-pptx) in the SPRINT talk layout: white slides, a bold title over a thin
navy rule, bullet text with red / blue / underlined key phrases, figures under the bullets, and a navy
footer bar with the page number. 20 main slides (title and closing slide included) and an appendix.

    python3 build_sprint.py OUT.pptx FIG_DIR

Every figure is a 300 dpi PNG from figs_story.py / figs_results.py, placed at 1 figure unit = 1 pt.
Every number in slide text and speaker notes is read from results/ through nums.N / nums.K
(or recorded with nums.T / nums.S), and the manifest of all numbers, including the figures'
own <name>.numbers.csv, is written to slides/numbers.csv. The deck's titles, sections and notes
are also written to OUT.pptx.json for gen_docs.py.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nums  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from memrank.metrics import token_f1  # noqa: E402
from nums import K, N, S, T, at  # noqa: E402
from figcommon import ex, quote  # noqa: E402
from svgkit import FAINT, INK, MUTED, OURS  # noqa: E402

OUT = Path(sys.argv[1])
FIG = Path(sys.argv[2])
REPO = HERE.parents[1]

FONT = "Inter"
W, H = 960, 540            # slide size in pt (13.333 x 7.5 in)
LEFT, TOP = 40, 92         # body area starts here
MARGIN = LEFT              # left edge of the title and closing slides (same as content slides)
BODY_W, BODY_B = 880, 506  # body width and bottom edge

prs = Presentation()
prs.slide_width, prs.slide_height = Pt(W), Pt(H)
BLANK = prs.slide_layouts[6]
SLIDES = []                # (title, section, notes)
FIGS_USED = []

Q40, Q49, Q47, Q30 = "conv-41-q40", "conv-49-q0", "conv-47-q127", "conv-30-q91"
RET = "tables/retrieval_main_sig.csv"
BT = "tables/baseline_tests.csv"
READ = "readers/summary.csv"
QAM = "qa_memory_summary_t5_flan-t5-large.csv"
ABL = "ablations.csv"
SIG = "memory_significance.md"
LMS = "longmemeval_signals.csv"
HYB = "Hybrid linear a=0.5 (BM25 + minilm)"
EX = "slide_examples.json"


def rgb(h):
    return RGBColor.from_string(h.lstrip("#"))


# ----------------------------------------------------------------------------- drawing
FONT = "Calibri"           # the SPRINT template's font (LibreOffice renders it with the metric-equal Carlito)
NAVY = "#13294B"           # Illinois blue: title rule and footer bar
RED, BLUE = "#E00000", "#1F3FD6"
TITLE_Y, RULE_Y, BODY_Y = 18, 58, 70
FOOT = 14                  # footer bar height
BODY_B = H - FOOT - 8      # figures end here
MARK = re.compile(r"(\*\*|\[\[|\]\]|\{\{|\}\}|__)")


def runs_of(s_):
    """Split '**bold** [[red]] {{blue}} __underline__' into (text, style) runs."""
    st = {"b": False, "r": False, "bl": False, "u": False}
    out = []
    for part in MARK.split(s_):
        if part == "**":
            st["b"] = not st["b"]
        elif part in ("[[", "]]"):
            st["r"] = part == "[["
        elif part in ("{{", "}}"):
            st["bl"] = part == "{{"
        elif part == "__":
            st["u"] = not st["u"]
        elif part:
            out.append((part, dict(st)))
    return out


def add_runs(p, s_, size, color=INK, bold=False, italic=False):
    for part, st in runs_of(s_):
        r = p.add_run()
        r.text = part
        f = r.font
        f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold or st["b"], italic
        f.underline = st["u"]
        f.color.rgb = rgb(RED if st["r"] else BLUE if st["bl"] else color)


def text(s, x, y, w, h, paras, size=17, color=INK, bold=False, align="l", anchor="t", space=6, lh=None, italic=False):
    """A text box; paras is a string or a list of strings with the markup of runs_of."""
    tb = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str):
        paras = [paras]
    for i, ptxt in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.space_after = Pt(space)
        if lh:
            p.line_spacing = lh
        add_runs(p, ptxt, size, color, bold, italic)
    return tb


def bullets(s, items, y=BODY_Y, x=LEFT, w=BODY_W, size=17):
    """SPRINT-style bullets. items: (level, mark, text); mark is '•', '✓' or '1.' etc.
    Returns the y just below the text (one line per item is assumed unless an item is long)."""
    tb = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(200))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    yy = y
    for i, (lvl, mark, s_) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        fs = size if lvl == 0 else size - 2
        ind = 16 + 22 * lvl
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Pt(ind)))
        pPr.set("indent", str(-Pt(15)))
        tabs = pPr.makeelement(qn("a:tabLst"), {})
        tabs.append(tabs.makeelement(qn("a:tab"), {"pos": str(Pt(ind)), "algn": "l"}))
        pPr.insert(0, tabs)
        p.space_after = Pt(3)
        p.space_before = Pt(6 if (lvl == 0 and i) else 0)
        r = p.add_run()
        r.text = mark + "\t"
        r.font.name, r.font.size = FONT, Pt({"•": fs - 1, "✓": fs - 5}.get(mark, fs))
        r.font.bold = False
        r.font.color.rgb = rgb(INK)
        add_runs(p, s_, fs, bold=(mark == "✓" and lvl == 0) and False)
        chars = len(re.sub(r"\*\*|\[\[|\]\]|\{\{|\}\}|__", "", s_))
        lines = 1 + int(chars * fs * 0.47 / (w - ind))
        yy += lines * fs * 1.2 + 3 + (6 if (lvl == 0 and i) else 0)
    return yy


def credit(s, x, y, w, s_):
    """Small italic credit line, right-aligned, as under SPRINT's borrowed figures."""
    y = min(y, H - FOOT - 15)
    text(s, x, y, w, 14, s_, size=10, color="#6B7280", align="r", italic=True)


def logo(s):
    """The Illinois block I, from Gyuseok's SPRINT talk, at the same place and size as there."""
    s.shapes.add_picture(str(HERE / "illinois_block_i.png"), Pt(856), Pt(22), Pt(54.4), Pt(79.7))


def new_slide(title, section, notes):
    s = prs.slides.add_slide(BLANK)
    n = len(prs.slides)
    if title:
        text(s, LEFT - 8, TITLE_Y, BODY_W + 16, 36, title, size=27, bold=True, color="#000000", anchor="b")
        rl = s.shapes.add_shape(1, Pt(LEFT - 12), Pt(RULE_Y), Pt(BODY_W + 24), Pt(1.5))
        rl.fill.solid()
        rl.fill.fore_color.rgb = rgb(NAVY)
        rl.line.fill.background()
        plain(rl)
    bar = s.shapes.add_shape(1, 0, Pt(H - FOOT), Pt(W), Pt(FOOT))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(NAVY)
    bar.line.fill.background()
    plain(bar)
    text(s, W - 80, H - FOOT + 1.5, 64, 11, str(n), size=8, color="#FFFFFF", bold=True, align="r")
    s.notes_slide.notes_text_frame.text = notes
    SLIDES.append({"n": n, "title": title or "Title", "section": section or "Title", "notes": notes})
    return s


def fig(s, name, x=None, y=TOP, maxw=BODY_W, maxh=None, scale=1.0, crop=None):
    """Place FIG/name.png at `scale` units per pt (scaled down to fit), centred unless x is given.
    crop = (x0, y0, x1, y1) in figure units shows one panel of a figure."""
    png = FIG / f"{name}.png"
    svg = (FIG / f"{name}.svg").read_text()
    m = re.search(r'width="([\d.]+)" height="([\d.]+)"', svg)
    fw, fh = float(m.group(1)), float(m.group(2))
    if crop:
        im = Image.open(png)
        k = im.size[0] / fw
        x0, y0, x1, y1 = crop
        (FIG.parent / "crops").mkdir(exist_ok=True)
        png = FIG.parent / "crops" / f"{name}_{x0}_{y0}_{x1}_{y1}.png"
        im.crop((round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k))).save(png)
        fw, fh = x1 - x0, y1 - y0
    maxh = maxh or (BODY_B - y)
    k = min(scale, maxw / fw, maxh / fh)
    w, h = fw * k, fh * k
    if x is None:
        x = (W - w) / 2
    s.shapes.add_picture(str(png), Pt(x), Pt(y), Pt(w), Pt(h))
    FIGS_USED.append(name)
    return x, y, w, h


def plain(shp):
    """Drop the theme style python-pptx gives autoshapes; LibreOffice draws its drop shadow otherwise."""
    st = shp._element.find(qn("p:style"))
    if st is not None:
        shp._element.remove(st)
    return shp


def card(s, x, y, w, h, head, body, edge="#CDD2D9", size=15):
    """A white card with a coloured outline, a bold head line and body paragraphs."""
    shp = s.shapes.add_shape(5, Pt(x), Pt(y), Pt(w), Pt(h))
    shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb("#FFFFFF")
    shp.line.color.rgb = rgb(edge)
    shp.line.width = Pt(1.5)
    plain(shp)
    text(s, x + 14, y + 12, w - 28, 22, head, size=size + 1, bold=True)
    text(s, x + 14, y + 42, w - 28, h - 52, body, size=size, space=4)


EXAMPLES = json.loads((REPO / "results" / "slide_examples.json").read_text())


def step(n):
    return S(str(n), "method stage number")


def rnum(n):
    return S(str(n), "result number (slide title)")


def ER(qid, method, uid):
    return N("evidence_ranks_full.csv", {"qid": qid, "method": method, "uid": uid}, "rank", "int")


def SR(qid, beta, uid):
    return N("speaker_signal_ranks.csv", {"qid": qid, "beta": beta, "uid": uid}, "rank", "int")


def budget(qid):
    return T(str(nums.value(EX, [qid, "budget"])), [qid, "budget"])


def ret(d, m, r, col="mean", f="p3"):
    return N(RET, {"dataset": d, "metric": m, "ranker": r}, col, f)


def rd(reader, cond, col="judge", f="pct0"):
    t = nums._table(READ)
    return N(READ, {t.columns[0]: reader, t.columns[1]: cond}, col, f)


def sig(qs, variant, col="mean diff", f="d3"):
    return N(SIG, {"questions": qs, "granularity": "turn", "variant": variant}, col, f)


ADV_OUT = "categories 1-4 (adversarial excluded)"


# ============================================================================== 1 title
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide(None, None,
    "Hi, I'm Gyuseok Lee, and this is my CS 410 project, MemRank: personalized memory retrieval for "
    "conversational assistants. The question is simple. When an assistant looks back over months of chats with "
    "one person, does it find the right memories for a new question?")
text(s, 34, 22, 300, 20, "CS 410 Text Information Systems", size=16, bold=True, color=NAVY)
text(s, 34, 42, 300, 16, S("Fall 2026 · Final project", "course term"), size=13, color=NAVY)
logo(s)
text(s, 40, 178, W - 80, 100, ["MemRank: Personalized Memory Retrieval", "for Conversational Assistants"],
     size=36, bold=True, align="c", space=0)
text(s, 40, 300, W - 80, 24, "Gyuseok Lee", size=20, align="c")

# ============================================================================== 2 background
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide("Background: Long-term memory of each user", "Motivation",
    "People now talk to the same assistant for months, and mention plans, family and preferences along the way. "
    "So assistants keep a long-term memory of each user and pull the right pieces back for each new question. "
    "In this project I look at that retrieval step on its own, on datasets where we know which messages hold "
    "the answer.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "•", "Users talk to one assistant for **months**: plans, family and preferences come up along the way"),
    (1, "•", "For each new question, the assistant has to {{pull back the right pieces}} of that history"),
    (0, "✓", "This project: check the retrieved memories against [[labeled evidence]]"),
])
x, y, w, h = fig(s, "bg_memory", y=yb + 6, maxw=500)
credit(s, LEFT, y + h + 2, BODY_W, S('(Example) LoCoMo, Maharana et al., ACL 2024', 'dataset citation'))

# ============================================================================== 3 motivation: example
at(f"slide {len(prs.slides) + 1} notes")
r_kyle = ER(Q40, "Hybrid", "D8:4")
r_sara = ER(Q40, "Hybrid", "D22:7")
s = new_slide("Motivation: An example", "Motivation",
    f"Here's an example from LoCoMo. John and Maria have talked over {K('conv41_sessions')} sessions. The "
    f"question is: what are the names of John's children? The answer is in two of John's turns, months apart. "
    f"A strong ranker puts the Kyle turn at rank {r_kyle}. The Sara turn says 'daughter', not 'children', and "
    f"lands at rank {r_sara}. The reader only sees the top five, so it answers 'Kyle.' and misses Sara.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "•", "“What are the names of John's children?” The answer is in **two turns, months apart**"),
    (0, "✓", f"Kyle's turn is ranked #{r_kyle}, Sara's [[#{r_sara}]], so the reader [[misses Sara]]"),
])
x, y, w, h = fig(s, "intro", y=yb + 10, crop=(428, 30, 880, 322), maxh=BODY_B - yb - 28)
credit(s, LEFT, y + h + 2, BODY_W, S('(Example) LoCoMo, Maharana et al., ACL 2024', 'dataset citation'))

# ============================================================================== 4 motivation: why hard
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide("Motivation: Why it is hard", "Motivation",
    "This one example shows three problems. First, scattered evidence. The answer is split across two turns, "
    "months apart, and each turn holds only part of it. Second, different words. Sara's turn says daughter, not children, "
    "so it shares almost no words with the question. Third, limited context. A small reader only takes a short "
    "context, so anything ranked lower is simply gone. The ranking decides what the reader can know.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [(0, "•", "The same example shows three problems")])
cw, ch, cy = (BODY_W - 2 * 20) / 3, 140, yb + 30
for i, (head, body) in enumerate([
    ("Scattered evidence", ["The answer is split across turns, months apart."]),
    ("Different words", ["The question says “children”, the evidence says “daughter”."]),
    ("Limited context", ["A small reader sees only a few memories, so the ranking decides what it knows."]),
]):
    card(s, LEFT + i * (cw + 20), cy, cw, ch, f"[[{head}]]", body, size=18)

# ============================================================================== 5 problem setup
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide("Problem setup: Memory recall as ranking", "Problem setup",
    f"So here is the problem. The input is one user's long chat history and a new question. The goal is to rank "
    f"that user's memories so that the evidence lands in the few memories the reader actually sees, up to a word "
    f"budget B, and the reader answers correctly. The reader is frozen. I only change what goes into the memory "
    f"and how it is ranked. On LoCoMo, B is the length of the top five hybrid turns, "
    f"{N(QAM, 'Top-5 ' + HYB, 'words', 'f0')} words on average; on the other two datasets it is "
    f"{S('250', 'word budget, LongMemEval and PerLTQA')}.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "•", "**Input**: one user's long chat history and a new question"),
    (0, "•", "**Goal**: rank the memories so the {{evidence is in the few the reader sees}} (up to **B words**)"),
    (1, "•", "so that the reader answers correctly"),
    (0, "✓", "The reader is fixed; we only change [[what goes into memory]] and [[how it is ranked]]"),
])
fig(s, "bg_ranking", y=yb + 30)

# ============================================================================== 6 MemRank overview
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide("Method: MemRank", "Method",
    f"We build MemRank, a three-stage memory retrieval pipeline, and evaluate it on three datasets with five "
    f"readers. None of the parts is new on its own; the question is how far they get together under one word "
    f"budget. Stage one builds a mixed memory: besides the raw turns, each "
    f"user's index holds short facts and session summaries. Stage two ranks that memory with a hybrid of BM25 and "
    f"MiniLM, averaged with alpha {S('0.5', 'alpha, fixed, not tuned')}. Stage three packs the top memories into "
    f"a fixed word budget and hands them to a frozen reader.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "•", f"We build **MemRank**, a three-stage memory retrieval pipeline, and evaluate it on "
             f"{S('3', 'datasets')} datasets with {K('readers_n')} readers"),
    (1, "•", "Stages: {{mixed memory}} → {{hybrid ranking}} → {{budget packing}} for a frozen reader"),
])
fig(s, "overview", y=yb + 6)

# ============================================================================== 7 stage 1
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide(f"MemRank Stage {step(1)}: Mixed memory", "Method",
    f"Stage one is the mixed memory. One index per user holds three kinds of units: the raw turns, short facts, "
    f"and one summary per session. The facts and summaries come with LoCoMo. Here is why it helps. Take the "
    f"question 'What kind of car does Evan drive?' With turns only, {K('q0_49_turn_units')} turns fill the "
    f"{budget(Q49)}-word budget. The Prius turn comes last, and a turn above it mentions a truck, so the reader "
    f"says 'A truck.' With mixed memory, the same {budget(Q49)} words hold {K('q0_49_mixed_units')} units, and "
    f"the fact about Evan's Prius is at the top. Now the answer is 'A Prius.'")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "•", "**Mixed memory** = one index per user with three kinds of units"),
])
UNITS = [
    ("Turn: what was said", "#3F6FB0",
     "Evan: “… We took the Prius for a long drive to the mountains last weekend. …”"),
    ("Fact: one stated fact", "#16807C",
     "“Evan recently went for a long drive to the mountains with friends in a Prius.”"),
    ("Summary: one per session", "#7A6A58",
     "“Evan mentioned his recent trip to the Rockies in his new Prius …”"),
]
uw, uh, uy = (BODY_W - 2 * 14) / 3, 66, yb + 4
for i, (head, col, body) in enumerate(UNITS):
    ux = LEFT + i * (uw + 14)
    shp = s.shapes.add_shape(5, Pt(ux), Pt(uy), Pt(uw), Pt(uh))
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb("#FFFFFF")
    shp.line.color.rgb = rgb(col)
    shp.line.width = Pt(1.5)
    plain(shp)
    text(s, ux + 10, uy + 6, uw - 20, 18, head, size=14, bold=True, color=col)
    text(s, ux + 10, uy + 26, uw - 20, uh - 30, body, size=12)
x, y, w, h = fig(s, "step1", y=uy + uh + 10, maxh=BODY_B - uy - uh - 30)
_b49 = quote(str(ex("conv-49-q0")["budget"]), "conv-49-q0", "budget")
text(s, LEFT, y + h + 2, BODY_W / 2, 14,
     f"B is set per question: {_b49} words here (LoCoMo mean {N(QAM, 'Top-5 ' + HYB, 'words', 'f0')})",
     size=10, color="#6B7280", italic=True)
credit(s, LEFT, y + h + 2, BODY_W, S('(Example) LoCoMo, Maharana et al., ACL 2024', 'dataset citation'))

# ============================================================================== 8 stage 2
at(f"slide {len(prs.slides) + 1} notes")
PLC = "perltqa-case"
pl_b, pl_h = K('pl_case_rank_bm25', 'int'), K('pl_case_rank_hybrid', 'int')
s = new_slide(f"MemRank Stage {step(2)}: Hybrid ranking", "Method",
    f"Stage two combines two rankers. BM25 is the classic word-matching ranker. MiniLM is a small "
    f"sentence-embedding model, so it matches meaning. Here's an example from PerLTQA: what role does Wang Yu "
    f"play in Xia Tong's life? BM25's top pick is about Xia Tong's supervisor, Wang Min. It shares the names and "
    f"the words 'role' and 'play', but it's the wrong person, and the real evidence is at rank {pl_b}. MiniLM sees "
    f"that 'romantic partner' answers 'what role', and the hybrid puts the evidence first.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "•", "**BM25** (classic word-match ranker) scores **shared words**"),
    (0, "•", "**MiniLM** (a small sentence-embedding model) scores **similar meaning**"),
    (0, "✓", f"**Hybrid**: average of the two min-max scaled scores, α = {S('0.5', 'alpha, fixed, not tuned')}"),
], size=16)
qy = yb + 8
text(s, LEFT, qy, BODY_W, 22,
     f"**Q:** “{T(EXAMPLES[PLC]['question'], [PLC, 'question'])}”    gold: {{{{{T(EXAMPLES[PLC]['gold'], [PLC, 'gold'])}}}}}",
     size=17)
cy, cw, ch = qy + 36, (BODY_W - 24) / 2, 160
card(s, LEFT, cy, cw, ch, f"BM25: evidence at [[#{pl_b}]]",
     ["Its top pick, about a different Wang:",
      "“" + T("In 2010, Xia Tong made important breakthroughs … her doctoral supervisor Wang Min played a key role "
              "in guiding and helping …", [PLC, 'bm25_first', 'text']) + "”"],
     edge="#C23B32", size=16)
card(s, LEFT + cw + 24, cy, cw, ch, f"Hybrid: evidence at {{{{#{pl_h}}}}}",
     ["The evidence item:",
      "“" + T("Wang Yu (romantic partner of Xia Tong): Xia Tong's boyfriend. …", [PLC, 'evidence', 'text']) + "”"],
     edge="#2E8540", size=16)
credit(s, LEFT, cy + ch + 6, BODY_W,
       S('BM25: Robertson and Zaragoza, 2009. MiniLM: Wang et al., NeurIPS 2020; Reimers and Gurevych, EMNLP 2019. '
         '(Example) PerLTQA, Du et al., SIGHAN 2024', 'citations (README references)'))

# ============================================================================== 9 stage 3
at(f"slide {len(prs.slides) + 1} notes")
B_LOCO = N(QAM, 'Top-5 ' + HYB, 'words', 'f0')
s = new_slide(f"MemRank Stage {step(3)}: Budget packing", "Method",
    f"Stage three decides what the reader actually sees. We take memories in rank order until the word budget B is "
    f"used, and cut the last one to fit. B is the same for every system we compare: on LoCoMo it is the length of "
    f"the top five hybrid turns, {B_LOCO} words on average, and {S('250', 'word budget, LongMemEval and PerLTQA')} "
    f"words on the other two datasets. The reader is frozen, with no training, so any gain comes from the memory "
    f"and the ranking, not from the reader.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "•", "Take memories **in rank order** until the word budget **B** is used; the last one is cut to fit"),
    (0, "•", f"**B** is the same for every system: LoCoMo, length of the top five hybrid turns "
             f"(mean {N(QAM, 'Top-5 ' + HYB, 'words', 'f0')} words); LongMemEval and PerLTQA, "
             f"{S('250', 'word budget, LongMemEval and PerLTQA')} words"),
    (0, "✓", "The reader is {{frozen}} (no training), so gains come from the memory and the ranking"),
])
fig(s, "overview", y=yb + 14, crop=(612, 40, 880, 356), scale=1.1)

# ============================================================================== 10 setup: data and metrics
at(f"slide {len(prs.slides) + 1} notes")
F1EX = S(f"{token_f1('Kyle.', 'Kyle, Sara'):.2f}".lstrip("0"), "token_f1('Kyle.', 'Kyle, Sara'), memrank/metrics.py")
s = new_slide("Experiments: Datasets and metrics", "Experiments",
    f"Three datasets. LoCoMo has {K('locomo_users')} long two-person conversations and "
    f"{ret('LoCoMo', 'R@10', 'BM25', 'queries', 'int')} questions with labeled evidence turns. LongMemEval adds "
    f"{ret('LongMemEval', 'R@10', 'BM25', 'queries', 'int')} questions over user-assistant chats, and PerLTQA "
    f"{ret('PerLTQA', 'R@10', 'BM25', 'queries', 'int')} questions over one person's profile, relationships and "
    f"events. Because the evidence is labeled, I score both halves. For the ranker, recall at k is the share of "
    f"the evidence in the top k, and NDCG at ten also rewards putting it near the top. For the reader, token F1 "
    f"is word overlap with the gold answer: for John's children, the gold is 'Kyle, Sara' and the answer 'Kyle' "
    f"gets {F1EX}. The LLM judge, Llama 3.2 3B, says correct or not, and I checked it against {K('audit_n')} "
    f"answers I labeled by hand.")
at(f"slide {len(prs.slides)}")
x, y, w, h = fig(s, "tab_datasets", y=BODY_Y + 8)
cw, ch, cy = (BODY_W - 24) / 2, 150, y + h + 18
card(s, LEFT, cy, cw, ch, "[[Ranker: did it find the evidence?]]",
     ["**Recall@k**: share of the evidence in the top k",
      "**NDCG@10**: also rewards evidence near the top"], size=15)
card(s, LEFT + cw + 24, cy, cw, ch, "[[Reader: did it answer correctly?]]",
     [f"**Token F1**: word overlap with the gold answer (gold “Kyle, Sara”, answer “Kyle.” → F1 {F1EX})",
      f"**LLM judge** ({S('Llama-3.2-3B-Instruct', 'judge model (results/readers/judge_cache_*)')}): correct or "
      f"not; checked on {K('audit_n')} hand-labeled answers"], size=15)

# ============================================================================== 11 setup: systems, readers, details
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide("Experiments: Baselines, readers and implementation", "Experiments",
    f"The baselines are standard rankers over the same memory: BM25, BM25 with RM3 query expansion, query "
    f"likelihood, TF-IDF, MiniLM alone, and rank fusion of BM25 and MiniLM. For answers I compare five systems: no "
    f"memory, BM25 over turns, the hybrid over turns, which is MemRank without stage one, full MemRank, and the "
    f"gold evidence as an upper bound. {K('readers_n')} frozen reader models answer from the same contexts. The "
    f"small ones ran on a CPU, the two larger ones on one GPU.")
at(f"slide {len(prs.slides)}")
RD = "reader model name (results/readers/)"
bullets(s, [
    (0, "•", "**Baseline rankers** (same memory, same budget)"),
    (1, "•", "BM25; BM25 + RM3 (query expansion); query likelihood (Dirichlet); TF-IDF; "
             f"MiniLM ({S('all-MiniLM-L6-v2', 'dense model name')}); RRF (rank fusion of BM25 and MiniLM)"),
    (0, "•", "**Systems compared on answers**"),
    (1, "•", "No memory · BM25 turns · Hybrid turns (MemRank without stage one) · **MemRank** · "
             "Gold evidence (the labeled evidence turns, upper bound)"),
    (0, "•", f"**{K('readers_n')} reader LLMs**, frozen, greedy decoding"),
    (1, "•", f"{S('Flan-T5-large', RD)}, {S('Llama-3.2-1B-Instruct', RD)}, {S('Llama-3.2-3B-Instruct', RD)}, "
             f"{S('Meta-Llama-3-8B-Instruct', RD)}, {S('Qwen2.5-7B-Instruct', RD)}"),
    (0, "•", "**Implementation**"),
    (1, "•", f"α = {S('0.5', 'alpha, fixed, not tuned')}, not tuned; budget B as in stage three; at most "
             f"{S('32', 'max_new_tokens (memrank/llm.py)')} new tokens per answer"),
    (1, "•", f"One {S('4', 'CPU cores, efficiency.md header')}-core Xeon CPU; the "
             f"{S('8B and 7B', 'reader model sizes (names)')} readers on one A100 GPU; paired permutation tests "
             f"with Holm correction"),
], size=16)

# ============================================================================== 12 result 1: retrieval
at(f"slide {len(prs.slides) + 1} notes")
BTK = {"dataset": "LoCoMo", "metric": "R@10", "compared": "BM25 + RM3, CV-tuned", "role": "tuned"}
s = new_slide(f"Result {rnum(1)}: Retrieval performance comparison", "Experiments",
    f"First, retrieval. On LoCoMo the hybrid lifts recall at ten from {ret('LoCoMo', 'R@10', 'BM25')} to "
    f"{ret('LoCoMo', 'R@10', 'Linear (BM25, MiniLM)')}, and it also ties BM25 with RM3 tuned by "
    f"cross-validation, {N(BT, BTK, 'value', 'p3')}. On LongMemEval the hybrid is best, and on PerLTQA it is "
    f"about the same as BM25. MiniLM alone is below BM25 on all three datasets, so classic IR still matters.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "✓", "The hybrid is {{best on LoCoMo and LongMemEval}} and close to BM25 on PerLTQA"),
    (0, "•", "MiniLM alone is [[below BM25]] on all three datasets"),
    (1, "•", "† = significantly different from BM25"),
])
fig(s, "tab_retrieval_main", y=yb + 8)

# ============================================================================== 13 result 2: recall@k
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide(f"Result {rnum(2)}: Recall at different cutoffs", "Experiments",
    "This plot shows how much of the evidence each ranker finds as it returns more memories. The x axis is k, "
    "the number of memories returned; the y axis is the share of the evidence in those k. The hybrid is on top "
    "from k equals two onward, and the dashed line is k equals five, about what the reader sees. BM25 with RM3 "
    "stays close the whole way, while MiniLM alone stays lowest. So the gain holds at every list length, not only "
    "at ten.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "✓", f"From k = {S('2', 'recall_k: first k where the hybrid is highest')} on, the hybrid "
             "{{finds the most evidence}}; MiniLM alone finds the least"),
    (1, "•", "x: number of memories returned (k); y: share of the evidence in those k (Recall@k, LoCoMo)"),
])
fig(s, "recall_k", y=yb + 4)

# ============================================================================== 14 result 3: answers, LoCoMo
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide(f"Result {rnum(3)}: Answer quality across readers", "Experiments",
    f"Does better retrieval mean better answers? Here are {K('readers_n')} readers on {K('readers_questions')} "
    f"LoCoMo questions. The percent is the share of answers the LLM judge marks correct. With no memory they get "
    f"{K('readers_judge_none_min', 'pct0')} to {K('readers_judge_none_max', 'pct0')} right. Swapping BM25 turns for "
    f"hybrid turns changes little. Full MemRank, the MemRank column, is the clear step up, and its gain over "
    f"hybrid turns is significant for all {K('readers_mixed_vs_hybrid_judge_sig')} readers. What the reader sees "
    f"matters more than which ranker fills it.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "✓", f"{{{{MemRank}}}} gives the best answers for all {K('readers_mixed_vs_hybrid_judge_sig')} readers "
             "(† = significantly better than hybrid turns)"),
    (1, "•", "judge: share of answers the LLM judge marks correct; F1: word overlap with the gold answer"),
])
x, y, w, h = fig(s, "tab_readers", y=yb + 6, maxh=BODY_B - yb - 40)
text(s, LEFT, y + h + 4, BODY_W, 18,
     "Hybrid turns = MemRank without stage one; gold evidence = the labeled evidence turns. Same budget B for every column.",
     size=13, color=MUTED, align="c")

# ============================================================================== 15 result 4: other datasets
at(f"slide {len(prs.slides) + 1} notes")
QMO = "qa_more_summary_t5_flan-t5-large.md"
pl_p = N(QMO, {"_section": "perltqa", "comparison": "Hybrid vs. BM25"}, "p", "p3")
s = new_slide(f"Result {rnum(4)}: Does memory help on other datasets?", "Experiments",
    f"Does memory help beyond LoCoMo? Here Flan-T5-large reads at most "
    f"{S('250', 'word budget, LongMemEval and PerLTQA')} words of retrieved memory, and the score is token F1. These "
    f"datasets come without facts or summaries, so the memory is turns on LongMemEval and memory items on PerLTQA. "
    f"Retrieved memory roughly doubles to triples F1 on both. The hybrid is a bit above BM25 on LongMemEval; on "
    f"PerLTQA the difference is not significant, p equals {pl_p}.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "✓", "Retrieved memory {{roughly doubles to triples F1}} on both datasets"),
    (1, "•", f"Flan-T5-large reads at most {S('250', 'word budget, LongMemEval and PerLTQA')} words; score: token F1"),
    (1, "•", "No facts or summaries come with these datasets: units are turns (LongMemEval) and memory items (PerLTQA)"),
    (1, "•", f"Hybrid turns vs BM25 turns on PerLTQA is not significant (p = {pl_p})"),
], size=16)
fig(s, "tab_more", y=yb + 14, scale=1.3)

# ============================================================================== 16 result 5: ablations
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide(f"Result {rnum(5)}: Ablation study", "Experiments",
    f"Ablations remove one part at a time. For ranking, the hybrid's recall at ten is "
    f"{ret('LoCoMo', 'R@10', 'Linear (BM25, MiniLM)')}. Without MiniLM, that is BM25 alone, it drops to "
    f"{ret('LoCoMo', 'R@10', 'BM25')}; without BM25 it drops much further, to {ret('LoCoMo', 'R@10', 'MiniLM')}; "
    f"and rank fusion instead of the score average also loses. For answers, full MemRank gets F1 "
    f"{N(QAM, 'Same budget: mixed hybrid', 'F1', 'p3')}. Turns only gives "
    f"{N(QAM, 'Top-5 ' + HYB, 'F1', 'p3')}, facts only {N(QAM, 'Same budget: fact hybrid', 'F1', 'p3')}, and no "
    f"memory {N(QAM, 'No memory', 'F1', 'p3')}. So both halves of the hybrid matter, and the facts are what make "
    f"the mixed memory work.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "✓", "{{Both halves of the hybrid matter}}, and the {{facts}} are what make the mixed memory work"),
])
fig(s, "tab_ablation", y=yb + 16, scale=1.2)

# ============================================================================== 17 result 6: time
at(f"slide {len(prs.slides) + 1} notes")
EFF = "efficiency.csv"
s = new_slide(f"Result {rnum(6)}: Efficiency", "Experiments",
    f"Finally, cost, on one CPU. BM25 takes "
    f"{N(EFF, {'dataset': 'LoCoMo (turns)', 'method': 'BM25'}, 'ms / query', 'f2')} milliseconds per question and "
    f"the hybrid {N(EFF, {'dataset': 'LoCoMo (turns)', 'method': HYB}, 'ms / query', 'f2')}. The reader takes about "
    f"a second for one answer, so the retrieval cost is negligible next to the reader.")
at(f"slide {len(prs.slides)}")
yb = bullets(s, [
    (0, "✓", "Retrieval takes {{a few milliseconds}}; the reader takes about a second, so retrieval cost is negligible"),
    (1, "•", "LoCoMo, one CPU, mean time per question"),
])
fig(s, "tab_time", y=yb + 20, scale=1.3)

# ============================================================================== 19 conclusion
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide("Conclusion", "Conclusion",
    f"To wrap up. The problem: an assistant has a long history with each user and must put the right memories "
    f"into a small reader context. MemRank does this in three stages: a mixed memory of turns, facts and "
    f"summaries; a hybrid of BM25 and MiniLM to rank it; and budget packing for a frozen reader. The mixed memory "
    f"gives the best answers for all {K('readers_mixed_vs_hybrid_judge_sig')} readers. The hybrid lifts LoCoMo "
    f"recall at ten from {ret('LoCoMo', 'R@10', 'BM25')} to {ret('LoCoMo', 'R@10', 'Linear (BM25, MiniLM)')}, and "
    f"retrieval takes milliseconds. The main limit is multi-hop questions, where all of the evidence is rarely "
    f"found, so that is the next step. Thanks for listening.")
at(f"slide {len(prs.slides)}")
bullets(s, [
    (0, "•", "**Problem**: put the right memories from a long user history into a small reader context"),
    (0, "•", "**MemRank**: mixed memory → hybrid ranking → budget packing for a frozen reader"),
    (0, "✓", f"Mixed memory gives {{{{the best answers for all {K('readers_mixed_vs_hybrid_judge_sig')} readers}}}}"),
    (0, "✓", f"Hybrid ranking lifts LoCoMo Recall@10 from {ret('LoCoMo', 'R@10', 'BM25')} (BM25) to "
             f"{{{{{ret('LoCoMo', 'R@10', 'Linear (BM25, MiniLM)')}}}}}"),
    (0, "✓", f"Retrieval takes {N(EFF, {'dataset': 'LoCoMo (turns)', 'method': HYB}, 'ms / query', 'f2')} ms per "
             "question, negligible next to the reader"),
    (0, "•", "**Limitation and next step**: multi-hop questions, where [[all of the evidence is rarely found]]"),
], y=BODY_Y + 14, size=20)

# ============================================================================== 20 thank you
at(f"slide {len(prs.slides) + 1} notes")
s = new_slide(None, None, "Thank you. I'm happy to take questions.")
SLIDES[-1].update(title="Thank you", section="Thank you")
text(s, 34, 22, 300, 20, "CS 410 Text Information Systems", size=16, bold=True, color=NAVY)
logo(s)
text(s, 40, 230, W - 80, 60, "Thank you! Questions?", size=40, bold=True, align="c")

# ============================================================================== save
prs.save(OUT)
json.dump(SLIDES, open(str(OUT) + ".json", "w"), indent=1, ensure_ascii=False)
for name in dict.fromkeys(FIGS_USED + sorted(p.name.split(".")[0] for p in FIG.glob("*.numbers.csv"))):
    nums.load(FIG / f"{name}.numbers.csv")  # every figure in slides/figures, used in the deck or only in docs/
nums.save(REPO / "slides" / "numbers.csv")
print(f"{len(prs.slides)} slides, {len(nums.ROWS)} number rows -> slides/numbers.csv")
