"""Concept and example figures of the MemRank talk: background, running example, challenges,
problem setup, method overview, the three method steps and the two case studies.

Run:  python3 figs_story.py OUTDIR [names...]
Every quoted text, date, rank, count and reader answer comes from results/ through nums.py
(quotes are checked piece by piece against results/slide_examples.json).
Text is drawn 1 px = 1 pt at the size it is shown on the slide: 12, 14 or 17 pt.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from figcommon import *  # noqa: F401,F403
from figcommon import M, R, sub, tick, note, ex, quote, unit_body, fit_words, initials

Q40 = "conv-41-q40"
Q49 = "conv-49-q0"
Q47 = "conv-47-q127"
Q30 = "conv-30-q91"
LME = "lme-8e91e7d9"
GAP = 16                      # gap between panels


def badge(c, cx, cy, n, color, dashed=False):
    """Step number in a circle (the numbers are labels of the method's steps)."""
    S(str(n), "method stage number")
    if dashed:
        c.circle(cx, cy, 11, fill=WHITE, stroke=color, sw=SW_LINE)
        c.text(cx, cy + 4.6, str(n), size=FS_M, weight=700, color=color, anchor="middle")
    else:
        c.circle(cx, cy, 11, fill=color)
        c.text(cx, cy + 4.6, str(n), size=FS_M, weight=700, color=WHITE, anchor="middle")


def person(c, x, y, name, qid, size=24):
    a, b = ex(qid, "speakers")
    other = b if name == a else a
    speaker(c, x, y, name, size, label=initials(name, other), second=(name != a))


def short_date(d):
    """'6:03 pm on 6 March, 2023' -> '6 March, 2023' (a verbatim piece of the date string)."""
    return d.split(" on ", 1)[1]


def date_of(qid_path, txt=None):
    """Return the day part of a unit's date and register it."""
    d = ex(*qid_path)
    s = short_date(d)
    T(s, list(qid_path))
    return s


def stripe(c, x, y, h, col, r=R_CARD):
    """Left accent stripe that follows the rounded corners of a card at (x, y) of height h."""
    c.path(f"M {x + r:.2f},{y:.2f} A {r},{r} 0 0 0 {x:.2f},{y + r:.2f} L {x:.2f},{y + h - r:.2f} "
           f"A {r},{r} 0 0 0 {x + r:.2f},{y + h:.2f} Z", stroke="none", sw=0, fill=col)


def card(c, x, y, w, kind, lines_runs, head=None, state=None, size=FS_S, lh=1.38, pad=10, accent=True):
    """A memory card: left accent bar in the unit's colour, optional head line, wrapped text."""
    col = {"turn": TURN, "fact": FACT, "summary": SUMM}[kind]
    n = len(lines_runs)
    hh = pad * 2 + n * size * lh - (size * (lh - 1)) + (size * lh if head else 0)
    stroke, fill, sw = HAIR, WHITE, SW_HAIR
    if state == "good":
        stroke, fill, sw = GOOD, GOOD_T, SW_LINE
    elif state == "bad":
        stroke, fill, sw = BAD, BAD_T, SW_LINE
    c.rect(x, y, w, hh, rx=R_CARD, fill=fill, stroke=stroke, sw=sw)
    if accent:
        stripe(c, x, y, hh, col)
    yy = y + pad + size * 0.86
    if head:
        c.rich(x + 14, yy, head, size=size)
        yy += size * lh
    for runs in lines_runs:
        c.rich(x + 14, yy, runs, size=size)
        yy += size * lh
    return hh


# =========================================================================== 2 background: memory
def fig_bg_memory():
    at("fig:bg_memory")
    W, H = 500, 392
    c = Canvas(W, H)
    rows = [("D1:6", 0, "I'm really hoping to get into local politics"),
            ("D8:4", 1, "Our one-year-old is so cute, his name is Kyle!"),
            ("D15:9", 2, "making sure veterans are supported"),
            ("D17:11", 3, "We're considering adopting a rescue dog")]
    c.text(0, 16, "John's side of months of chats with Maria", size=FS_M, weight=700)
    tx = 14
    y = 34
    ends = []
    i_line = len(c.items)
    for uid, i, piece in rows:
        u = ex("background", i)
        c.circle(tx, y + 18, 4.5, fill=TURN, stroke=WHITE, sw=SW_LINE)
        sess = str(u["session"])
        T(sess, ["background", i, "session"])
        d = date_of(("background", i, "date"))
        head = [("Session " + sess, {"weight": 600, "color": TURN}), ("   " + d, {"color": MUTED})]
        q = quote(("… " if not unit_body(u).startswith(piece) else "") + piece
                  + (" …" if not unit_body(u).rstrip(".!").endswith(piece.rstrip(".!")) else ""), "background", i, "text")
        x0 = tx + 16
        lines = rich_lines(q, W - x0 - 60 - 28, FS_S, {"Kyle": {"weight": 700}})
        hh = card(c, x0, y, W - x0 - 60, "turn", lines, head=head)
        person(c, x0 + W - x0 - 60 + 10, y + hh / 2 - 12, "John", Q40)
        ends.append(y + hh)
        y += hh + 10
    c.line(tx, 40, tx, y - 10, stroke=HAIR, sw=SW_LINE)
    c.items.insert(i_line, c.items.pop())  # timeline under the dots
    # into the memory
    my = y + 6
    c.arrow([(W / 2 - 30, my - 4), (W / 2 - 30, my + 18)], color=INK)
    cylinder(c, W / 2 - 58, my + 22, 56, 54, fill=WHITE, stroke=INK, sw=SW_LINE, bands=[TURN_T, TURN_T, TURN_T])
    c.text(W / 2 + 12, my + 46, "Long-term memory of this user", size=FS_M, weight=600)
    c.rich(W / 2 + 12, my + 66, [(K("conv41_sessions"), {}), (" sessions, ", {}), (K("conv41_turns"), {}),
                                 (" turns so far", {})], size=FS_S, color=MUTED)
    c.h = my + 82
    return c


# =========================================================================== 3 background: ranking
def fig_bg_ranking():
    at("fig:bg_ranking")
    W, H = 880, 236
    c = Canvas(W, H)
    mid = 64
    q = ex(Q40)
    # question
    c.icon("bust_in_silhouette", 0, mid - 14, 28)
    bubble(c, 36, mid - 22, 120, 44, r=8, tail="left", fill=WHITE, stroke=INK, sw=SW_LINE, tail_at=mid)
    c.text(50, mid - 2, "New question", size=FS_M, weight=700)
    c.rich(50, mid + 15, [M("q", size=FS_M)], size=FS_M)
    c.arrow([(160, mid), (186, mid)], color=INK)
    # ranker
    rx, rw = 190, 176
    c.rect(rx, mid - 46, rw, 92, rx=R_PANEL, fill=STD_T, stroke=HAIR, sw=SW_LINE)
    c.icon("magnifying_glass_tilted_left", rx + 12, mid - 36, 20)
    c.text(rx + 40, mid - 20, "Ranker", size=FS_M, weight=700)
    c.text(rx + 12, mid + 4, "BM25 · RM3 · TF-IDF · LSA", size=FS_S, color=MUTED)
    c.text(rx + 12, mid + 20, "query likelihood", size=FS_S, color=MUTED)
    c.text(rx + 12, mid + 36, "GloVe · MiniLM", size=FS_S, color=MUTED)
    # memory under the ranker
    cx_ = rx + rw / 2
    cylinder(c, cx_ - 30, mid + 76, 60, 44, fill=WHITE, stroke=INK, sw=SW_LINE, bands=[TURN_T, TURN_T, TURN_T])
    c.text(cx_, mid + 132, "the user's memory", size=FS_S, color=MUTED, anchor="middle")
    c.arrow([(cx_, mid + 80), (cx_, mid + 50)], color=INK)
    c.arrow([(rx + rw + 4, mid), (rx + rw + 30, mid)], color=INK)
    # ranked list: the top of a real ranking (LoCoMo conv-41, the question of the running example)
    lx, lw = rx + rw + 34, 236
    for i in range(4):
        u = q["hybrid_top5"][i]
        yy = mid - 46 + i * 25
        rk = str(u["rank"])
        T(rk, [Q40, "hybrid_top5", i, "rank"])
        c.rect(lx, yy, lw, 21, rx=R_CARD, fill=WHITE, stroke=HAIR, sw=SW_HAIR)
        stripe(c, lx, yy, 21, TURN)
        c.text(lx + 12, yy + 15, rk, size=FS_S, weight=700, color=TURN)
        shown = fit_words(c, u["text"], lw - 36, FS_S)
        quote(shown, Q40, "hybrid_top5", i, "text")
        c.rich(lx + 28, yy + 15, rich_lines(shown, 10_000, FS_S, {"Kyle": {"weight": 700}})[0], size=FS_S)
    c.text(lx, mid + 76, "ranked memories", size=FS_S, color=MUTED)
    c.text(lx, mid + 94, "scored with Recall@k, NDCG and MRR", size=FS_S, color=INK, weight=600)
    c.arrow([(lx + lw + 4, mid), (lx + lw + 30, mid)], color=INK)
    # reader
    rdx = lx + lw + 34
    c.icon("robot", rdx, mid - 14, 28)
    c.text(rdx + 14, mid + 34, "Reader LLM", size=FS_M, weight=700, anchor="middle")
    c.arrow([(rdx + 32, mid), (rdx + 56, mid)], color=INK)
    ax = rdx + 60
    bubble(c, ax, mid - 22, W - ax - 2, 44, r=8, tail="none", fill=WHITE, stroke=INK, sw=SW_LINE)
    c.rich(ax + 14, mid - 2, [("Answer ", {"weight": 700}), M("â", size=FS_M)], size=FS_M)
    pred = quote(q["pred_hybrid_turns"], Q40, "pred_hybrid_turns")
    c.rich(ax + 14, mid + 15, [("“", {}), (pred, {"weight": 700}), ("”", {})], size=FS_S)
    for i, ln in enumerate(("scored with token F1,", "exact match and", "an LLM judge")):
        c.text(ax, mid + 76 + 18 * i, ln, size=FS_S, color=INK, weight=600)
    c.h = mid + 138
    return c


# =========================================================================== 4 running example
def _rank_row(c, x, y, w, rank_s, u, qid, state=None, hl=None):
    h = 30
    fill, stroke, sw = WHITE, HAIR, SW_HAIR
    if state == "good":
        fill, stroke, sw = GOOD_T, GOOD, SW_LINE
    elif state == "bad":
        fill, stroke, sw = BAD_T, BAD, SW_LINE
    c.rect(x, y, w, h, rx=R_CARD, fill=fill, stroke=stroke, sw=sw)
    c.text(x + 10, y + 19.5, "#" + rank_s, size=FS_S, weight=700,
           color={"good": GOOD, "bad": BAD}.get(state, MUTED))
    person(c, x + 46, y + 5, u["owner"], qid, size=20)
    return h


def fig_intro():
    at("fig:intro")
    W, H = 880, 360
    c = Canvas(W, H)
    q = ex(Q40)
    ev = {e["uid"]: e for e in q["evidence"]}
    # ------------------------------------------------ (a) history
    px, pw = 0, 404
    c.rect(px, 0, pw, H, rx=R_PANEL, fill=PANEL)
    c.text(px + 16, 26, "(a) One user's history and a question about it", size=FS_M, weight=700)
    c.icon("bust_in_silhouette", px + 14, 44, 30)
    bubble(c, px + 56, 42, pw - 72, 34, r=8, tail="left", fill=WHITE, stroke=INK, sw=SW_LINE, tail_at=59)
    qt = quote(q["question"], Q40, "question")
    c.rich(px + 68, 64, rich_lines(qt, 400, FS_M, {"John": MATCH, "children": MATCH, "names": MATCH})[0], size=FS_M)
    c.rich(px + 56, 98, [("Gold answer:  ", {"color": MUTED}), ("Kyle", {"weight": 700, "color": GOOD}),
                         (", ", {}), ("Sara", {"weight": 700, "color": BAD})], size=FS_S)
    # timeline
    ty = 132
    x0, x1 = px + 22, px + pw - 22
    nsess = int(ex(Q40, "evidence", 1, "session"))
    total = int(nums.value("slide_numbers.csv", {"key": "conv41_sessions"}, "value"))
    c.line(x0, ty, x1, ty, stroke=FAINT, sw=SW_LINE)
    for i in range(total):
        c.circle(x0 + i * (x1 - x0) / (total - 1), ty, 1.8, fill=FAINT)
    for e, col in zip(q["evidence"], (GOOD, BAD)):
        xx = x0 + (e["session"] - 1) * (x1 - x0) / (total - 1)
        c.circle(xx, ty, 5, fill=col, stroke=WHITE, sw=SW_LINE)
    c.rich((x0 + x1) / 2, ty + 22, [(K("conv41_sessions"), {}), (" sessions, ", {}), (K("conv41_turns"), {}),
                                    (" turns", {})], size=FS_S, color=MUTED, anchor="middle")
    cards = [("D8:4", 0, "Our one-year-old is so cute, his name is Kyle!", {"Kyle": {"weight": 700, "color": GOOD},
                                                                             "name": MATCH}),
             ("D22:7", 1, "for my daughter Sara's birthday", {"Sara": {"weight": 700, "color": BAD}})]
    cy = 166
    anchors = []
    for uid, i, piece, hl in cards:
        u = q["evidence"][i]
        sess = str(u["session"])
        T(sess, [Q40, "evidence", i, "session"])
        d = date_of((Q40, "evidence", i, "date"))
        head = [("Session " + sess, {"weight": 600, "color": TURN}), ("   " + d, {"color": MUTED})]
        txt = quote(("… " if not unit_body(u).startswith(piece) else "") + piece + " …", Q40, "evidence", i, "text")
        lines = rich_lines(txt, pw - 32 - 60, FS_S, hl)
        hh = card(c, px + 16, cy, pw - 32 - 36, "turn", lines, head=head)
        person(c, px + pw - 16 - 28, cy + hh / 2 - 12, "John", Q40)
        anchors.append((px + pw - 16, cy + hh / 2))
        cy += hh + 26
    c.rich(px + 16, cy - 8, [("“daughter” is not “children”: ", {"weight": 600, "color": BAD}),
                             ("the turn shares only the", {"color": MUTED})], size=FS_S)
    c.rich(px + 16, cy + 10, [("speaker's name John with the question. The two turns are ", {"color": MUTED})],
           size=FS_S)
    c.rich(px + 16, cy + 28, [(K("q40_gap_months"), {"color": MUTED}), (" months apart.", {"color": MUTED})], size=FS_S)
    # ------------------------------------------------ (b) ranking
    qx = pw + GAP
    qw = W - qx
    c.rect(qx, 0, qw, H, rx=R_PANEL, fill=PANEL)
    c.text(qx + 16, 26, "(b) What the reader gets from a strong ranker", size=FS_M, weight=700)
    c.rich(qx + 16, 48, [("BM25 + MiniLM hybrid, all ", {"color": MUTED}), (K("conv41_turns"), {"color": MUTED}),
                         (" turns ranked", {"color": MUTED})], size=FS_S)
    rx, rw = qx + 16, 300
    ry = 62
    tops = q["hybrid_top5"]
    ys = []
    for i, u in enumerate(tops):
        rk = str(u["rank"])
        T(rk, [Q40, "hybrid_top5", i, "rank"])
        st = "good" if u["uid"] == "D8:4" else None
        _rank_row(c, rx, ry, rw, rk, u, Q40, state=st)
        body = unit_body(u)
        tw = rw - 82
        shown = "… his name is Kyle! …" if st else fit_words(c, body, tw, FS_S)
        quote(shown, Q40, "hybrid_top5", i, "text")
        c.rich(rx + 74, ry + 19.5, rich_lines(shown, 10_000, FS_S, {"Kyle": {"weight": 700, "color": GOOD},
                                                                    "name": MATCH, "John": MATCH,
                                                                    "children": MATCH})[0], size=FS_S)
        ys.append(ry + 15)
        ry += 36
    cut = ry + 2
    c.line(rx, cut, rx + rw, cut, stroke=INK, sw=SW_LINE, dash="5 3")
    c.rich(rx + rw, cut + 17, [("top ", {}), (tick(5), {}), (" go to the reader", {})], size=FS_S, color=MUTED,
           anchor="end")
    c.text(rx + 18, cut + 26, "⋮", size=FS_L, color=FAINT, anchor="middle")
    sy = cut + 38
    u = q["evidence"][1]
    r162 = N("evidence_ranks_full.csv", {"qid": Q40, "method": "Hybrid", "uid": "D22:7"}, "rank", "int")
    _rank_row(c, rx, sy, rw, r162, u, Q40, state="bad")
    shown = quote("… my daughter Sara's birthday …", Q40, "evidence", 1, "text")
    c.rich(rx + 74, sy + 19.5, rich_lines(shown, 10_000, FS_S, {"Sara": {"weight": 700, "color": BAD}})[0], size=FS_S)
    c.rich(rx, sy + 52, [(K("q40_rankers_sara_top20"), {"weight": 700, "color": BAD}), (" of ", {"color": BAD}),
                         (K("q40_rankers"), {"color": BAD}), (f" rankers we tested put it in their top {S('20', 'rank cutoff of the saved top-20 rankings')}.",
                                                               {"color": BAD})], size=FS_S)
    c.rich(rx, sy + 70, [("Bold gold", {"weight": 700, "color": MATCHC}), (": a word shared with the question",
                                                                             {"color": MUTED})], size=FS_S)
    # links from the evidence cards to their ranks
    c.curve(anchors[0], (anchors[0][0] + 10, anchors[0][1]), (rx - 12, ys[2]), (rx - 2, ys[2]), color=GOOD,
            sw=SW_LINE)
    c.curve(anchors[1], (anchors[1][0] + 10, anchors[1][1]), (rx - 12, sy + 15), (rx - 2, sy + 15), color=BAD,
            sw=SW_LINE, dash="5 3")
    # reader and answer
    top, bot = ys[0] - 15, ys[-1] + 15
    bx = rx + rw + 8
    c.path(f"M{bx} {top} h6 V{bot} h-6", stroke=MUTED, sw=SW_LINE)
    mid = (top + bot) / 2
    rcx = qx + qw - 66
    c.arrow([(bx + 6, mid), (rcx - 28, mid)], color=MUTED)
    c.icon("robot", rcx - 24, mid - 26, 48)
    c.text(rcx, mid + 38, "Reader", size=FS_M, weight=700, anchor="middle")
    c.text(rcx, mid + 56, "Flan-T5", size=FS_S, color=MUTED, anchor="middle")
    ay = mid + 72
    bubble(c, rcx - 46, ay, 92, 32, r=8, tail="none", fill=WHITE, stroke=INK, sw=SW_LINE)
    pred = quote(q["pred_hybrid_turns"], Q40, "pred_hybrid_turns")
    c.rich(rcx, ay + 21, [("“", {}), (pred.rstrip("."), {"weight": 700, "color": GOOD}), (".”", {})], size=FS_M,
           anchor="middle")
    c.text(rcx, ay + 52, "misses Sara", size=FS_S, weight=700, color=BAD, anchor="middle")
    c.rich(rcx, ay + 70, [("token F1 ", {"color": MUTED}), (K("q40_f1_hybrid_turns", "p2"), {"color": MUTED})],
           size=FS_S, anchor="middle")
    return c


# =========================================================================== 5 what makes it hard
def fig_challenges():
    at("fig:challenges")
    W, H = 880, 352
    c = Canvas(W, H)
    q = ex(Q40)
    # pipeline strip
    nodes = [("History", "every turn, every session"), ("Memory index", "one per user"), ("Ranker", "scores each unit"),
             ("Context", "what fits the budget"), ("Reader", "writes the answer")]
    nw, gap, y0 = 156, 25, 8
    xs = [i * (nw + gap) for i in range(len(nodes))]
    for (t, s_), x in zip(nodes, xs):
        c.rect(x, y0, nw, 50, rx=R_CARD, fill=WHITE, stroke=INK if t in ("History", "Ranker", "Context") else HAIR,
               sw=SW_LINE)
        c.text(x + nw / 2, y0 + 22, t, size=FS_M, weight=700, anchor="middle")
        c.text(x + nw / 2, y0 + 40, s_, size=FS_S, color=MUTED, anchor="middle")
    for x in xs[:-1]:
        c.arrow([(x + nw + 2, y0 + 25), (x + nw + gap - 2, y0 + 25)], color=INK)
    py = 96
    ph = H - py
    P = [(0, 280), (296, 290), (602, W - 602)]
    for k, (bx_, bw_) in enumerate(P):
        c.rect(bx_, py, bw_, ph, rx=R_PANEL, fill=PANEL)
    for k, node in enumerate((0, 2, 3)):
        cx_ = xs[node] + nw / 2
        cx_ = min(max(cx_, P[k][0] + 24), P[k][0] + P[k][1] - 24)
        c.line(cx_, y0 + 50, cx_, py, stroke=FAINT, sw=SW_HAIR, dash="2 3")
    # --- (i) who and when
    x, w = P[0]
    c.icon("speaking_head", x + 14, py + 10, 20)
    c.text(x + 42, py + 26, "Who said it, and when", size=FS_M, weight=700)
    n = c.para(x + 14, py + 48, "Both answers are in John's own turns, months apart. The question names John, "
               "so the speaker of a turn is a hint. Text rankers see the speaker's name as just one more word, "
               "with no special weight.", w - 28, size=FS_S, color=INK)
    tl_y = py + 48 + n * 16 + 46
    x0, x1 = x + 30, x + w - 30
    total = int(nums.value("slide_numbers.csv", {"key": "conv41_sessions"}, "value"))
    c.line(x0, tl_y, x1, tl_y, stroke=FAINT, sw=SW_LINE)
    for e_i, e in enumerate(q["evidence"]):
        xx = x0 + (e["session"] - 1) * (x1 - x0) / (total - 1)
        person(c, xx - 12, tl_y - 34, "John", Q40)
        c.line(xx, tl_y - 10, xx, tl_y, stroke=TURN, sw=SW_LINE)
        c.circle(xx, tl_y, 4.5, fill=TURN)
        sess = str(e["session"])
        T(sess, [Q40, "evidence", e_i, "session"])
        c.text(xx, tl_y + 22, "Session " + sess, size=FS_S, color=TURN, weight=600, anchor="middle")
    xa = x0 + (q["evidence"][0]["session"] - 1) * (x1 - x0) / (total - 1)
    xb = x0 + (q["evidence"][1]["session"] - 1) * (x1 - x0) / (total - 1)
    c.arrow([(xa + 8, tl_y + 42), (xb - 8, tl_y + 42)], color=MUTED, both=True, head=6)
    c.rich((xa + xb) / 2, tl_y + 62, [(K("q40_gap_days"), {}), (" days", {})], size=FS_S, color=MUTED,
           anchor="middle")
    # --- (ii) different words
    x, w = P[1]
    c.icon("magnifying_glass_tilted_left", x + 14, py + 10, 20)
    c.text(x + 42, py + 26, "Different words", size=FS_M, weight=700)
    n = c.para(x + 14, py + 48, "Sara's turn and the question share only the name John.", w - 28, size=FS_S)
    cy_ = py + 48 + n * 16 + 18

    def chips(y, words):
        xx = x + 14
        for wd in words:
            gold = wd.startswith("John")
            ww = text_width(wd, FS_S, 600) + 12
            if xx + ww > x + w - 14:
                xx, y = x + 14, y + 28
            c.tag(xx, y, wd, MATCHC if gold else HAIR, fill=WHITE, size=FS_S,
                  text_color=MATCHC if gold else INK, weight=600, pad=6, h=22)
            xx += ww + 6
        return y + 22

    c.text(x + 14, cy_, "question", size=FS_S, color=MUTED)
    yb = chips(cy_ + 8, ["names", "John's", "children"])
    c.text(x + 14, yb + 22, "Sara's turn", size=FS_S, color=MUTED)
    yb = chips(yb + 30, ["John", "daughter", "Sara's", "birthday"])
    c.rich(x + 14, yb + 32, [("Hybrid rank of this turn: ", {"color": MUTED}),
                             (N("evidence_ranks_full.csv", {"qid": Q40, "method": "Hybrid", "uid": "D22:7"},
                                "rank", "int"), {"weight": 700, "color": BAD})], size=FS_S)
    c.rich(x + 14, yb + 50, [("MiniLM alone: ", {"color": MUTED}),
                             (N("evidence_ranks_full.csv", {"qid": Q40, "method": "MiniLM", "uid": "D22:7"},
                                "rank", "int"), {"weight": 700, "color": BAD})], size=FS_S)
    # --- (iii) not everything fits
    x, w = P[2]
    c.icon("memo", x + 14, py + 10, 20)
    c.text(x + 42, py + 26, "Not everything fits", size=FS_M, weight=700)
    n = c.para(x + 14, py + 48, "Small readers take a short context, so only the first few units count.", w - 28,
               size=FS_S)
    bx, by, bw = x + 14, py + 48 + n * 16 + 40, w - 28
    c.rect(bx, by, bw, 18, rx=2, fill=TURN_T, stroke=TURN, sw=SW_HAIR)
    total_t = float(nums.value("slide_numbers.csv", {"key": "conv41_turns"}, "value"))
    c.rect(bx, by, 12, 18, fill=TURN)   # widened: at scale the 5 of all turns would be under 2 pt
    S("5", "top-5 context")
    c.line(bx + 6, by + 18, bx + 6, by + 26, stroke=TURN, sw=SW_LINE)
    c.rich(bx, by - 26, [("all ", {"color": MUTED}), (K("conv41_turns"), {"color": MUTED}),
                         (" turns of this user", {"color": MUTED})], size=FS_S)
    c.rich(bx, by + 38, [("the reader sees ", {}), (K("q40_mixed_units"), {"weight": 700}), (" units, ", {}),
                         (quote(str(q["budget"]), Q40, "budget"), {"weight": 700}), (" words", {})], size=FS_S)
    c.text(bx + bw, by - 8, "dark block not to scale", size=FS_S, color=MUTED, anchor="end")
    c.para(bx, by + 64, "A missed unit is gone. The ranking decides what the reader can know.", bw, size=FS_S,
           color=INK)
    return c


# =========================================================================== 6 problem setup: notation
def Wd(t, **kw):
    """A word inside a formula: set in the body font, upright."""
    d = {"family": SANS, "italic": False}
    d.update(kw)
    return (t, d)


def fig_setup_notation():
    at("fig:setup_notation")
    W, H = 880, 404
    c = Canvas(W, H)
    q = ex(Q40)
    cols = [0, 246, 600]
    MW, EW = cols[2] - cols[1] - 18, W - cols[2]
    c.text(cols[0], 16, "Symbol", size=FS_S, weight=700, color=MUTED)
    c.text(cols[1], 16, "Meaning", size=FS_S, weight=700, color=MUTED)
    c.text(cols[2], 16, "In the running example", size=FS_S, weight=700, color=MUTED)
    c.line(0, 26, W, 26, stroke=INK, sw=SW_LINE)
    s8 = T(str(ex(Q40, "evidence", 0, "session")), [Q40, "evidence", 0, "session"])
    s22 = T(str(ex(Q40, "evidence", 1, "session")), [Q40, "evidence", 1, "session"])
    n_s = K("conv41_sessions")
    a_ = S("0.5", "hybrid weight alpha")
    rows = [
        ([M("u")], "a user (one LoCoMo conversation)", [[("John and Maria, ", {}), ("conv-41", {"color": MUTED})]]),
        ([M("H"), sub("u"), R(" = ("), M("S"), sub("1", italic=False), R(", …, "), M("S"), sub("n"), R(")")],
         "the history: n sessions of dated turns",
         [[M("n"), R(" = "), (n_s, {}), (" sessions, ", {}), (K("conv41_turns"), {}), (" turns", {})]]),
        ([M("M"), sub("u"), R(" = {"), M("m"), R("}")], "memory units built from the history: turns, facts and "
         "session summaries",
         [[(K("conv41_turns"), {}), (" turns, ", {}), (K("conv41_facts"), {}), (" facts, ", {}),
           (K("conv41_summaries"), {}), (" summaries", {})]]),
        ([M("q"), R(",  "), M("E"), sub("q"), R(" ⊆ "), M("H"), sub("u")], "a question and its gold evidence turns",
         [[("“names of John's children”", {})], [M("E"), sub("q"), R(" = {"), ("D8:4, D22:7", {}), R("}")]]),
        ([M("s"), R(" = "), M("α"), M("ŝ"), sub("dense", family=SANS, italic=False), R(" + (" + S("1", "convex combination") + " − "), M("α"), R(") "), M("ŝ"),
          sub("BM25", family=SANS, italic=False)],
         f"base score; a hat means min-max scaled over the user's units for q; α = {a_}",
         [[("D8:4 ranked ", {}), (K("q40_mrr_denominator"), {"weight": 700, "color": GOOD}), (",  D22:7 ranked ", {}),
           (N("evidence_ranks_full.csv", {"qid": Q40, "method": "Hybrid", "uid": "D22:7"}, "rank", "int"),
            {"weight": 700, "color": BAD})]]),
        ([M("f"), R(" = "), M("ŝ"), R(" + "), M("λ"), M("r"), R("("), M("m"), R(") + "), M("β"), M("p"), R("("),
          M("m"), R(")")],
         f"final score, used for sorting; ŝ is s min-max scaled. The evaluated system has λ = β = "
         f"{S('0', 'evaluated signal weights')}",
         [[M("f"), R(" = "), M("ŝ"), (" (the ranks above)", {})]]),
        ([M("r"), R("("), M("m"), R(")")], "recency: session index / n; a fact or summary takes its session's value",
         [[M("r"), (" = ", {}), (s8, {}), (" / ", {}), (n_s, {}), (" and ", {}), (s22, {}), (" / ", {}),
           (n_s, {})]]),
        ([M("p"), R("("), M("m"), R(")")], f"speaker: {S('1', 'indicator value')} if q names m's speaker, else {S('0', 'indicator value')} (fact: of its source turn; "
         "summary: either)",
         [[("q names John, both turns are his: ", {}), M("p"), (" = " + S("1", "indicator value"), {})]]),
        ([M("C"), R(" ⊆ "), M("M"), sub("u"), R(",  "), Wd("words", size=FS_M + 1), R("("), M("C"), R(") ≤ "), M("B")],
         f"context: the top units in order, up to B words (a unit cut at B ends in “…”). LoCoMo: the words of the hybrid's top "
         f"{S('5', 'top-5 context')} turns (mean {N('qa_memory_summary_t5_flan-t5-large.csv', 'Top-5 Hybrid linear a=0.5 (BM25 + minilm)', 'words', 'f0')}); "
         f"{S('250', 'fixed word budget on LongMemEval and PerLTQA')} on LongMemEval and PerLTQA",
         [[M("B"), R(" = "), (quote(str(q["budget"]), Q40, "budget"), {}), (" words", {})]]),
        ([M("â"), R(" = "), M("R"), R("("), M("q"), R(", "), M("C"), R(")")], "the reader's answer, compared with gold",
         [[("“", {}), (quote(q["pred_hybrid_turns"], Q40, "pred_hybrid_turns"), {"weight": 700}),
           ("” vs gold “", {}), (quote(q["gold"], Q40, "gold"), {"weight": 700}), ("”", {})]]),
    ]
    y = 48
    LH = 18
    for k_, (sym, meaning, exr) in enumerate(rows):
        c.rich(cols[0], y, sym, size=FS_L, family=SERIF)
        ml = wrap(meaning, MW, FS_M)
        for i_, ln in enumerate(ml):
            c.text(cols[1], y + i_ * LH, ln, size=FS_M)
        for i_, ln in enumerate(exr):
            c.rich(cols[2], y + i_ * LH, ln, size=FS_M)
        y += (max(len(ml), len(exr)) - 1) * LH + 9
        if k_ < len(rows) - 1:
            c.line(0, y - 4, W, y - 4, stroke=HAIR, sw=SW_HAIR)
        y += 12   # keeps the table at most 414 pt tall, so it is placed at full width like the other wide tables
    c.line(0, y - 12, W, y - 12, stroke=INK, sw=SW_LINE)
    c.h = y - 10
    return c


# =========================================================================== 7 evaluation
def fig_setup_eval():
    at("fig:setup_eval")
    W, H = 880, 372
    c = Canvas(W, H)
    c.text(0, 16, "Did the ranker find the evidence?", size=FS_M, weight=700)
    c.text(472, 16, "Did the reader answer correctly?", size=FS_M, weight=700)
    c.line(0, 26, 440, 26, stroke=INK, sw=SW_LINE)
    c.line(472, 26, W, 26, stroke=INK, sw=SW_LINE)
    r_e = [M("r"), R("("), M("e"), R(")")]
    rows = [
        ("Recall@k", [R("|{"), M("e"), R(" ∈ "), M("E"), sub("q"), R(" : "), *r_e, R(" ≤ "), M("k"), R("}| / |"),
                      M("E"), sub("q"), R("|")], [M("k"), R(" = "), (tick(5), {"family": SERIF}), R(":  "),
                                                 (K("q40_r5", "p2"), {"weight": 700})]),
        ("All-evidence recall@k", [R("1["), Wd("every ", size=FS_L), M("e"), R(" ∈ "), M("E"), sub("q"), Wd(" has ", size=FS_L), *r_e,
                                   R(" ≤ "), M("k"), R("]")], [(K("q40_allr5", "int"), {"weight": 700})]),
        ("MRR", [R("1 / "), Wd("min", size=FS_L), sub("e", italic=True), R(" "), *r_e], [R("1 / "), (K("q40_mrr_denominator"),
                                                                                    {"family": SERIF}),
                                                                       R("  =  "), (K("q40_mrr", "p2"),
                                                                                    {"weight": 700})]),
        ("NDCG@10", [R("Σ"), sub(f"e : r(e) ≤ {S('10', 'NDCG cutoff')}", italic=True), R(" 1 / log"), sub("2", italic=False), R("(1 + "),
                     *r_e, R(")  /  "), Wd("IDCG", size=FS_L)], [(K("q40_ndcg10_from_ranks", "p2"), {"weight": 700})]),
    ]
    S("1", "formula constant")
    S("2", "formula constant")
    y = 58
    for name, formula, val in rows:
        c.text(0, y, name, size=FS_M, weight=600)
        c.rich(0, y + 24, formula, size=FS_L, family=SERIF)
        c.rich(440, y + 24, val, size=FS_L, anchor="end")
        y += 66
    mu, it = {"color": MUTED}, {"color": MUTED, "italic": True}   # one sans style for the whole footnote
    c.rich(0, y - 6, [("John's question: ", mu), ("r", it), ("(D8:4) = ", mu), (K("q40_mrr_denominator"), mu),
                      (",  ", mu), ("r", it), ("(D22:7) = ", mu),
                      (N("evidence_ranks_full.csv", {"qid": Q40, "method": "Hybrid", "uid": "D22:7"}, "rank", "int"),
                       mu)], size=FS_S)
    c.rich(0, y + 12, [("For facts or summaries, ", mu), ("r", it), ("(", mu), ("e", it), (")", mu),
                       (" is the rank of the first unit built from turn ", mu), ("e", it), (".", mu)], size=FS_S)
    # answers
    x = 472
    items = [
        ("Token F1", "word overlap of the answer and the gold answer (SQuAD normalization)",
         [("“Kyle.” vs “Kyle, Sara”:  ", {}), (K("q40_f1_hybrid_turns", "p2"), {"weight": 700})]),
        ("Exact match", "the normalized answer equals the gold answer",
         [("“Kyle.”:  ", {}), (K("q40_em_hybrid_turns", "int"), {"weight": 700})]),
        ("LLM-judge accuracy", "Llama-3.2-3B reads question, gold answer and answer, and says yes or no; "
                               "checked against 100 answers we labeled by hand (appendix)",
         [(f"not run (not one of the {K('readers_questions')} reader questions)", {"color": MUTED})]),
    ]
    y = 58
    for name, desc, val in items:
        c.text(x, y, name, size=FS_M, weight=600)
        n = c.para(x, y + 22, desc, W - x, size=FS_S, color=MUTED)
        if val:
            c.rich(x, y + 22 + n * 16.5 + 6, val, size=FS_M)
            y += 22
        y += 30 + n * 16.5 + 14
    S("100", "audit size, stated in the appendix judge table")
    c.h = 352
    return c


# =========================================================================== 8 method overview
def stage_label(c, x, top, n, color):
    """'Stage n' above a method panel."""
    c.text(x + 2, top - 8, f"Stage {S(str(n), 'method stage number')}", size=FS_S, weight=700, color=color)


def fig_overview():
    at("fig:overview")
    W, H = 880, 404
    c = Canvas(W, H)
    g = 44
    bw = (W - 2 * g) / 3
    xs = [0, bw + g, 2 * (bw + g)]
    top, bot = 60, 352
    # question enters step 2
    qx = xs[1] + bw / 2
    c.icon("bust_in_silhouette", xs[1] + 54, 2, 28)
    bubble(c, xs[1] + 90, 0, bw + 10, 32, r=8, tail="left", fill=WHITE, stroke=INK, sw=SW_LINE, tail_at=20)
    c.rich(xs[1] + 102, 21, [("question ", {"weight": 600}), M("q", size=FS_M)], size=FS_M)
    c.arrow([(qx + 40, 33), (qx + 40, top - 3)], color=INK)

    # ---- 1 memory units (new)
    x = xs[0]
    c.rect(x, top, bw, bot - top, rx=R_PANEL, fill=OURS_T, stroke=OURS, sw=SW_EMPH)
    badge(c, x + 22, top + 22, 1, OURS)
    c.text(x + 40, top + 27, "Mixed memory", size=FS_M, weight=700)
    stage_label(c, x, top, 1, OURS)
    kinds = [("Turn", TURN, TURN_T, "what was said", "unit_words_mean_turn"),
             ("Fact", FACT, FACT_T, "one stated fact", "unit_words_mean_fact"),
             ("Summary", SUMM, SUMM_T, "one per session", "unit_words_mean_summary")]
    yy = top + 46
    for name, col, tint, what, key in kinds:
        c.rect(x + 12, yy, bw - 24, 46, rx=R_CARD, fill=WHITE, stroke=col, sw=SW_LINE)
        stripe(c, x + 12, yy, 46, col)
        c.text(x + 24, yy + 19, name, size=FS_M, weight=700, color=col)
        c.text(x + 24, yy + 37, what, size=FS_S, color=MUTED)
        c.rich(x + bw - 20, yy + 19, [(K(key, "f0"), {}), (" words", {})], size=FS_S, color=MUTED, anchor="end")
        yy += 54
    cylinder(c, x + 14, yy + 4, 44, 50, fill=WHITE, stroke=INK, sw=SW_LINE, bands=[TURN_T, FACT_T, SUMM_T])
    c.rich(x + 68, yy + 26, [M("M", size=FS_M), sub("u"), (" one index", {"weight": 600})], size=FS_M)
    c.text(x + 68, yy + 44, "per user", size=FS_M, weight=600)
    c.text(x + 12, bot - 12, "facts and summaries: LoCoMo", size=FS_S, color=MUTED)

    # ---- 2 hybrid ranking (standard)
    x = xs[1]
    c.rect(x, top, bw, bot - top, rx=R_PANEL, fill=STD_T, stroke=HAIR, sw=SW_LINE)
    badge(c, x + 22, top + 22, 2, STD)
    c.text(x + 40, top + 27, "Hybrid ranking", size=FS_M, weight=700)
    stage_label(c, x, top, 2, INK)
    for i, (lab, ic) in enumerate((("BM25", "magnifying_glass_tilted_left"), ("MiniLM", "brain"))):
        yb = top + 50 + i * 40
        c.rect(x + 14, yb, 96, 30, rx=R_CARD, fill=WHITE, stroke=HAIR, sw=SW_HAIR)
        c.icon(ic, x + 20, yb + 6, 18)
        c.text(x + 44, yb + 20, lab, size=FS_S, weight=600)
    fx, fy = x + 150, top + 85
    for i in range(2):
        yb = top + 50 + i * 40 + 15
        c.arrow([(x + 110, yb), (x + 124, yb), (x + 124, fy), (fx - 15, fy)], color=INK, head=6, r=5)
    c.circle(fx, fy, 14, fill=WHITE, stroke=INK, sw=SW_LINE)
    c.text(fx, fy + 5.5, "α", size=FS_L, family=SERIF, italic=True, anchor="middle")
    c.arrow([(fx, fy + 15), (fx, top + 128)], color=INK, head=6)
    c.rich(fx, top + 146, [M("s", size=FS_M), R("("), M("q"), R(", "), M("m"), R(")")], size=FS_M, anchor="middle",
           family=SERIF)
    c.rich(x + 14, top + 186, [M("s"), R(" = "), M("α"), M("ŝ"), sub("dense", italic=False, family=SANS), R(" + (1 − "),
                               M("α"), R(") "), M("ŝ"), sub("BM25", italic=False, family=SANS)], size=FS_M, family=SERIF)
    S("1", "formula constant")
    c.text(x + 14, top + 210, "ŝ: min–max scaled per query", size=FS_S, color=MUTED)
    c.rich(x + 14, top + 228, [M("α", color=MUTED), (" = ", {"color": MUTED}), (tick("0.5"), {"color": MUTED}),
                               (", not tuned", {"color": MUTED})], size=FS_S)
    c.text(x + 14, bot - 12, "standard; reused as is", size=FS_S, color=MUTED)

    # ---- 3 budget + reader
    x = xs[2]
    c.rect(x, top, bw, bot - top, rx=R_PANEL, fill=STD_T, stroke=HAIR, sw=SW_LINE)
    badge(c, x + 22, top + 22, 3, STD)
    c.rich(x + 40, top + 27, [("Budget ", {"weight": 700}), M("B", weight=700), (" + reader", {"weight": 700})], size=FS_M)
    stage_label(c, x, top, 3, INK)
    chips = [("Fact", FACT, FACT_T, 0.62), ("Turn", TURN, TURN_T, 0.9), ("Fact", FACT, FACT_T, 0.5),
             ("Summary", SUMM, SUMM_T, 1.0)]
    cy = top + 44
    for lab, col, tint, fr in chips:
        c.rect(x + 14, cy, (bw - 28) * fr, 22, rx=R_CHIP, fill=tint, stroke=col, sw=SW_HAIR)
        c.text(x + 22, cy + 15.5, lab, size=FS_S, weight=600, color=col)
        cy += 27
    c.line(x + 14, cy + 1, x + bw - 14, cy + 1, stroke=INK, sw=SW_LINE, dash="5 3")
    c.rich(x + bw - 14, cy + 18, [("budget ", {"color": MUTED}), M("B", color=MUTED), (" words", {"color": MUTED})],
           size=FS_S, anchor="end")
    c.icon("robot", x + 14, cy + 34, 40)
    c.rich(x + 62, cy + 52, [("Reader ", {"weight": 700}), M("R", weight=700)], size=FS_M)
    c.rich(x + 62, cy + 72, [M("â"), R(" = "), M("R"), R("("), M("q"), R(", "), M("C"), R(")")], size=FS_M,
           family=SERIF)
    c.text(x + 14, bot - 12, "frozen reader, no training", size=FS_S, color=MUTED)

    # ---- arrows between the stages (straight, at one height)
    ay = top + 150
    c.arrow([(xs[0] + bw + 2, ay), (xs[1] - 3, ay)], color=INK)
    c.arrow([(xs[1] + bw + 2, ay), (xs[2] - 3, ay)], color=INK)
    c.h = bot + 4
    return c


# =========================================================================== 9 step 1: memory units
def _ctx_column(c, x, y, w, units, path, hl, title_runs, pred, ok, budget_words, pieces):
    c.rich(x, y, title_runs, size=FS_M)
    yy = y + 14
    for i, u in enumerate(units):
        kind = u["kind"]
        col = {"turn": TURN, "fact": FACT, "summary": SUMM}[kind]
        state = "good" if u.get("is_evidence") else None
        txt = pieces.get(i) or fit_words(c, unit_body(u), w - 46, FS_S)
        quote(txt, *path, i, "text")
        rk = str(u["rank"])
        T(rk, list(path) + [i, "rank"])
        lines = rich_lines(txt, w - 46, FS_S, hl)[:2]
        h = 26 + 16 * (len(lines) - 1)
        fill, stroke, sw = WHITE, HAIR, SW_HAIR
        if state:
            fill, stroke, sw = GOOD_T, GOOD, SW_LINE
        c.rect(x, yy, w, h, rx=R_CARD, fill=fill, stroke=stroke, sw=sw)
        ins = sw / 2 if state else 0          # keep the unit's colour inside a highlighted outline
        stripe(c, x + ins, yy + ins, h - 2 * ins, col)
        c.text(x + 12, yy + 17.5, rk, size=FS_S, weight=700, color=col)
        for k_, ln in enumerate(lines):
            c.rich(x + 34, yy + 17.5 + 16 * k_, ln, size=FS_S)
        yy += h + 4
    c.line(x, yy + 2, x + w, yy + 2, stroke=INK, sw=SW_LINE, dash="5 3")
    c.rich(x + w, yy + 20, [M("B", color=MUTED), R(" = ", color=MUTED), (budget_words, {"color": MUTED}),
                            (" words", {"color": MUTED})], size=FS_S, anchor="end")
    c.icon("robot", x, yy + 14, 30)
    c.rich(x + 38, yy + 34, [("“", {}), (pred, {"weight": 700, "color": GOOD if ok else BAD}), ("”", {})],
           size=FS_M)
    return yy + 52


def fig_step1():
    at("fig:step1")
    W = 880
    c = Canvas(W, 400)
    q = ex(Q49)
    qt = quote(q["question"], Q49, "question")
    c.icon("bust_in_silhouette", 0, 0, 26)
    c.rich(34, 19, [(qt, {"weight": 600}), ("    gold: ", {"color": MUTED}),
                    (quote(q["gold"], Q49, "gold"), {"weight": 700, "color": GOOD})], size=FS_M)
    hl = {"Prius": {"weight": 700, "color": GOOD}, "truck": {"weight": 700, "color": BAD}}
    b = quote(str(q["budget"]), Q49, "budget")
    w = (W - GAP) / 2
    pt = quote(q["pred_turns"], Q49, "pred_turns")
    pm = quote(q["pred_mixed"], Q49, "pred_mixed")
    truck = "… my trusty car. … a photography of a truck parked in the middle of a forest"
    idx = len(c.items)
    y1 = _ctx_column(c, 14, 62, w - 28, q["turns_context"], (Q49, "turns_context"), hl,
                     [("Turns only: ", {"weight": 700}), (K("q0_49_turn_units"), {"weight": 700}),
                      (" turns fit", {"weight": 700})], pt, False, b,
                     {1: truck, 4: "… We took the Prius for a long drive to the mountains last weekend …"})
    y2 = _ctx_column(c, w + GAP + 14, 62, w - 28, q["mixed_context"], (Q49, "mixed_context"), hl,
                     [("Mixed memory: ", {"weight": 700, "color": OURS}),
                      (K("q0_49_mixed_units"), {"weight": 700, "color": OURS}),
                      (" units fit", {"weight": 700, "color": OURS})], pm, True, b,
                     {0: q["mixed_context"][0]["text"], 5: truck})
    hh = max(y1, y2) - 34
    c2 = Canvas(1, 1)
    c2.rect(0, 34, w, hh, rx=R_PANEL, fill=PANEL)
    c2.rect(w + GAP, 34, w, hh, rx=R_PANEL, fill=OURS_T)
    c.items[idx:idx] = c2.items[:2]
    c.items.extend(c2.items[2:])
    c.h = max(y1, y2) + 2
    return c


# =========================================================================== 10 step 2: hybrid ranking
def fig_step2():
    at("fig:step2")
    W, H = 880, 404
    c = Canvas(W, H)
    q = ex(Q47)
    qt = quote(q["question"], Q47, "question")
    c.icon("bust_in_silhouette", 0, 0, 26)
    c.rich(34, 19, [(qt, {"weight": 600}), ("    gold: ", {"color": MUTED}),
                    (quote(q["gold"], Q47, "gold"), {"weight": 700, "color": GOOD})], size=FS_M)
    lw = 600
    cw = (lw - 2 * GAP) / 3
    ev_rows = {}
    meth = [("BM25", "BM25"), ("MiniLM", "MiniLM"), ("Hybrid", "Hybrid")]
    hl = {"ideas": MATCH, "idea": MATCH, "James": MATCH, "James:": MATCH, "get": MATCH}
    for j, (key, lab) in enumerate(meth):
        x = j * (cw + GAP)
        fill = OURS_T if key == "Hybrid" else PANEL
        c.rect(x, 34, cw, 340, rx=R_PANEL, fill=fill)
        c.text(x + 12, 58, lab, size=FS_M, weight=700, color=OURS if key == "Hybrid" else INK)
        yy = 70
        for i, u in enumerate(q["top6"][key]):
            ev = u["is_evidence"]
            body = unit_body(u)
            txt = fit_words(c, body, cw - 52, FS_S)
            quote(txt, Q47, "top6", key, i, "text")
            rk = str(u["rank"])
            T(rk, [Q47, "top6", key, i, "rank"])
            h = 34
            st_fill, st_stroke, sw = (GOOD_T, GOOD, SW_LINE) if ev else (WHITE, HAIR, SW_HAIR)
            c.rect(x + 8, yy, cw - 16, h, rx=R_CARD, fill=st_fill, stroke=st_stroke, sw=sw)
            if ev:
                ev_rows[key] = (x + 8, x + cw - 8, yy + h / 2)
            c.text(x + 16, yy + 21.5, rk, size=FS_S, weight=700, color=GOOD if ev else MUTED)
            c.rich(x + 34, yy + 21.5, rich_lines(txt, 10_000, FS_S, {})[0], size=FS_S)
            yy += h + 5
        r = N("evidence_ranks_full.csv", {"qid": Q47, "method": key, "uid": "D24:4"}, "rank", "int")
        c.rich(x + 12, yy + 16, [("evidence at rank ", {"color": MUTED}),
                                 (r, {"weight": 700, "color": GOOD if r in ("1", "2", "3", "4", "5") else BAD})],
               size=FS_S)
        pred = quote(q["pred"][key], Q47, "pred", key)
        ok = "books" in pred
        c.icon("robot", x + 10, yy + 26, 24)
        lines = rich_lines("“" + pred + "”", cw - 56, FS_S, base={"weight": 700, "color": GOOD if ok else BAD})
        for k_, ln in enumerate(lines):
            c.rich(x + 40, yy + 43 + 16 * k_, ln, size=FS_S)
    # the same evidence turn in neighbouring lists
    for a_, b_ in (("BM25", "MiniLM"), ("MiniLM", "Hybrid")):
        if a_ in ev_rows and b_ in ev_rows:
            (_, xa, ya), (xb, _, yb) = ev_rows[a_], ev_rows[b_]
            c.path(f"M{xa} {ya} C{xa + 10} {ya} {xb - 10} {yb} {xb} {yb}", stroke=GOOD, sw=SW_HAIR)
    # complementarity
    x = lw + GAP
    w = W - x
    c.rect(x, 34, w, 340, rx=R_PANEL, fill=PANEL)
    c.rich(x + 14, 58, [("All ", {"weight": 700}), (K("comp_questions"), {"weight": 700}),
                        (" questions", {"weight": 700})], size=FS_M)
    c.rich(x + 14, 78, [("evidence in the top 10 of …", {"color": MUTED})], size=FS_S)
    S("10", "top-10 cutoff of the complementarity count")
    rows = [("BM25 but not MiniLM", "comp_bm25_only", "comp_bm25_only_hybrid"),
            ("MiniLM but not BM25", "comp_minilm_only", "comp_minilm_only_hybrid"),
            ("neither of them", "comp_neither", "comp_neither_hybrid")]
    yy = 106
    vmax = float(nums.value("slide_numbers.csv", {"key": "comp_bm25_only"}, "value"))
    for lab, k_all, k_h in rows:
        n_all = float(nums.value("slide_numbers.csv", {"key": k_all}, "value"))
        n_h = float(nums.value("slide_numbers.csv", {"key": k_h}, "value"))
        c.text(x + 14, yy, lab, size=FS_S, weight=600)
        bwid = w - 28
        c.rect(x + 14, yy + 8, bwid * n_all / vmax, 16, rx=2, fill=WHITE, stroke=STD, sw=SW_HAIR)
        c.rect(x + 14, yy + 8, bwid * n_h / vmax, 16, rx=2, fill=OURS)
        c.rich(x + 14, yy + 42, [(K(k_h), {"weight": 700, "color": OURS}), (" of ", {"color": MUTED}),
                                 (K(k_all), {"color": MUTED}), (" kept by the hybrid", {"color": MUTED})], size=FS_S)
        yy += 74
    c.h = 380
    return c


# =========================================================================== 11 step 3: speaker signal
def fig_step3():
    at("fig:step3")
    W, H = 880, 372
    c = Canvas(W, H)
    sr_src = "speaker_signal_ranks.csv"
    cases = [(Q40, "D8:4", "Kyle (D8:4)", GOOD), (Q40, "D22:7", "Sara (D22:7)", GOOD), (Q30, "D4:2", "Gina's turn (D4:2)", BAD)]
    # slope chart: rank (log) at beta 0 and beta 0.3
    ax_x0, ax_x1 = 90, 330
    top, bot = 60, 330

    def Y(r):
        return top + (math.log10(r) / math.log10(200)) * (bot - top)

    c.text(0, 16, "Rank of the evidence turn as the speaker weight grows", size=FS_M, weight=700)
    for r in (1, 2, 5, 10, 20, 50, 100, 200):
        c.line(ax_x0, Y(r), ax_x1, Y(r), stroke=HAIR, sw=SW_HAIR)
        c.text(ax_x0 - 14, Y(r) + 4.3, tick(r), size=FS_S, color=MUTED, anchor="end")
    for xx, b in ((ax_x0, "0"), (ax_x1, "0.3")):
        c.line(xx, top - 6, xx, bot + 4, stroke=INK, sw=SW_HAIR)
        c.rich(xx, bot + 24, [M("β"), R(" = "), (tick(b), {})], size=FS_M, anchor="middle")
    c.text(ax_x0 - 52, top - 14, "rank", size=FS_S, color=MUTED)
    for qid, uid, lab, col in cases:
        r0 = N(sr_src, {"qid": qid, "beta": "0.0", "uid": uid}, "rank", "int")
        r1 = N(sr_src, {"qid": qid, "beta": "0.3", "uid": uid}, "rank", "int")
        y0, y1 = Y(int(r0)), Y(int(r1))
        c.line(ax_x0, y0, ax_x1, y1, stroke=col, sw=SW_EMPH)
        c.circle(ax_x0, y0, 4.5, fill=col)
        c.circle(ax_x1, y1, 4.5, fill=col)
        c.text(ax_x0 - 40, y0 + 4.3, r0, size=FS_S, weight=700, color=col, anchor="end") if False else None
        c.text(ax_x1 + 12, y1 + 4.5, f"{lab}: {r0} → {r1}", size=FS_S, weight=600, color=col)
    # two question cards and the average effect
    x = 540
    c.rect(x, 0, W - x, 80, rx=R_PANEL, fill=PANEL)
    c.text(x + 14, 24, "John's question", size=FS_M, weight=700, color=GOOD)
    c.para(x + 14, 46, "It names John, and both evidence turns are John's, so both move up.", W - x - 28, size=FS_S)
    q3 = ex(Q30)
    c.rect(x, 96, W - x, 120, rx=R_PANEL, fill=PANEL)
    c.text(x + 14, 124, "An adversarial question", size=FS_M, weight=700, color=BAD)
    qt = quote(q3["question"], Q30, "question")
    c.text(x + 14, 146, "“" + qt + "”", size=FS_S, weight=600)
    c.para(x + 14, 168, "LoCoMo asks these on purpose: the store is Gina's, but the question names Jon "
           "(another conversation, not John). "
           "The signal then pushes Gina's turn down.", W - x - 28, size=FS_S)
    T(str(q3["category"]), [Q30, "category"])
    c.rect(x, 228, W - x, 144, rx=R_PANEL, fill=PANEL)
    c.text(x + 14, 252, "Average change in NDCG@10 (turns)", size=FS_M, weight=700)
    sig = "memory_significance.md"
    betas = (S("β = 0.3, by CV (all 10 folds)", "CV choice, results/memory_signal_cv_choices.csv"),
             S("β = 0.05 to 0.1, by CV", "CV choices, results/memory_signal_cv_choices.csv"))
    for k_, (lab, qs) in enumerate((("without adversarial questions", "categories 1-4 (adversarial excluded)"),
                                    ("all questions", "all questions"))):
        key = {"questions": qs, "granularity": "turn", "variant": "+ profile"}
        yy = 280 + 40 * k_
        c.text(x + 14, yy, lab, size=FS_S, color=INK)
        c.text(x + 14, yy + 16, betas[k_], size=FS_S, color=MUTED)
        c.text(x + 250, yy, N(sig, key, "mean diff", "d4" if k_ else "d3"), size=FS_M, weight=700,
               color=INK, anchor="end")
        c.rich(W - 14, yy, [("p ", {"color": MUTED, "italic": True}), (("= " if k_ else ""), {"color": MUTED}),
                            (N(sig, key, "p", "pval"), {"color": MUTED})], size=FS_S, anchor="end")
    c.text(x + 14, 360, "paired permutation test over questions", size=FS_S, color=MUTED)
    c.h = 372
    return c


# =========================================================================== 19 case: gold evidence is not enough
def fig_case_gold():
    at("fig:case_gold")
    W, H = 880, 324
    c = Canvas(W, H)
    q = ex(Q40)
    lw = 470
    c.rect(0, 0, lw, H, rx=R_PANEL, fill=PANEL)
    c.text(14, 26, "Flan-T5 given John's two gold turns", size=FS_M, weight=700)
    y = 44
    for i, (piece, hl) in enumerate((("Our one-year-old is so cute, his name is Kyle!", {"Kyle": {"weight": 700,
                                                                                                     "color": GOOD}}),
                                     ("for my daughter Sara's birthday", {"Sara": {"weight": 700, "color": GOOD}}))):
        u = q["evidence"][i]
        txt = quote(("… " if not unit_body(u).startswith(piece) else "") + piece + (" …" if i else ""), Q40,
                    "evidence", i, "text")
        lines = rich_lines(txt, lw - 90, FS_S, hl)
        hh = card(c, 14, y, lw - 64, "turn", lines, state="good")
        person(c, lw - 42, y + hh / 2 - 12, "John", Q40)
        y += hh + 10
    c.icon("robot", 14, y + 6, 36)
    pred = quote(q["pred_gold"], Q40, "pred_gold")
    c.rich(60, y + 30, [("answers “", {}), (pred, {"weight": 700}), ("”, token F1 ", {}),
                        (K("q40_f1_gold", "p2"), {"weight": 700})], size=FS_M)
    c.para(14, y + 66, "Both names are in its context, and it still gives one. The mixed-memory context does not "
           "help here either: it holds no unit built from Sara's turn.", lw - 28, size=FS_S)
    # aggregate: multi-hop with gold evidence
    x = lw + GAP
    w = W - x
    c.text(x, 26, "All multi-hop questions, gold evidence given", size=FS_M, weight=700)
    c.rich(x, 46, [("LoCoMo reader set, ", {"color": MUTED}), (K("gold_multihop_n_flan-t5-large"), {"color": MUTED}),
                   (" questions", {"color": MUTED})], size=FS_S)
    readers = [("flan-t5-large", "Flan-T5-large"), ("Llama-3.2-1B-Instruct", "Llama-3.2-1B"),
               ("Llama-3.2-3B-Instruct", "Llama-3.2-3B"), ("Meta-Llama-3-8B-Instruct", "Llama-3-8B (GPU)"),
               ("Qwen2.5-7B-Instruct", "Qwen2.5-7B (GPU)")]
    c.text(x + 210, 80, "token F1", size=FS_S, color=MUTED, anchor="end")
    c.text(x + 300, 80, "judge", size=FS_S, color=MUTED, anchor="end")
    c.line(x, 88, x + w, 88, stroke=INK, sw=SW_HAIR)
    yy = 112
    for key, lab in readers:
        c.text(x, yy, lab, size=FS_M)
        c.text(x + 170 + 40, yy, K(f"gold_multihop_f1_{key}", "p2"), size=FS_M, anchor="end")
        c.text(x + 300, yy, K(f"gold_multihop_judge_{key}", "pct0"), size=FS_M, anchor="end")
        yy += 28
    c.line(x, yy - 18, x + w, yy - 18, stroke=INK, sw=SW_HAIR)
    c.para(x, yy + 8, "With the right turns in hand, the three larger readers get about half of these right and the "
           "two smallest a quarter to a third. Ranking is one failure; combining two facts is another. "
           "GPU-reader judge scores were not audited by hand.", w, size=FS_S)
    c.h = H
    return c


# =========================================================================== 20 case: LongMemEval, fusion hurts
def fig_case_lme():
    at("fig:case_lme")
    W, H = 880, 372
    c = Canvas(W, H)
    q = ex(LME)
    c.icon("bust_in_silhouette", 0, 0, 26)
    qt = quote(q["question"], LME, "question")
    c.rich(34, 19, [(qt, {"weight": 600}), ("    gold: ", {"color": MUTED}),
                    (quote(str(q["gold"]), LME, "gold"), {"weight": 700, "color": GOOD})], size=FS_M)
    # evidence snippet
    piece = "I come from a family with 3 sisters"
    txt = quote("… " + piece + " …", LME, "evidence", 0, "text")
    lines = rich_lines(txt, 380, FS_S, {"3": {"weight": 700, "color": GOOD}, "sisters,": {"weight": 700}})
    c.text(0, 56, "LongMemEval. Evidence (one of two user turns)", size=FS_S, weight=600, color=MUTED)
    card(c, 0, 64, 420, "turn", lines)
    # ranks dot chart on a log axis
    x0, x1, y = 8, 352, 170
    c.text(0, 150, "Rank of the first evidence turn (log scale)", size=FS_S, weight=600, color=MUTED)

    def X(r):
        return x0 + math.log10(r) / math.log10(300) * (x1 - x0)

    c.line(x0, y + 60, x1, y + 60, stroke="#3A414B", sw=SW_HAIR)
    for r in (1, 5, 10, 50, 100, 300):
        c.line(X(r), y + 60, X(r), y + 64, stroke="#3A414B", sw=SW_HAIR)
        c.text(X(r), y + 80, tick(r), size=FS_S, color=MUTED, anchor="middle")
    c.rect(X(1), y - 8, X(5) - X(1), 56, fill=PANEL, stroke=HAIR, sw=SW_HAIR)
    c.text(X(1) + 4, y + 4, "top 5", size=FS_S, color=MUTED, weight=600)
    for i, (key, lab, col, shape) in enumerate((("minilm", "MiniLM", "#7A828D", "o"), ("hybrid", "Hybrid", OURS, "o"),
                                                ("bm25", "BM25", "#3A414B", "o"))):
        r = K(f"lme_d_first_rank_{key}")
        yy = y + 8 + i * 17
        c.circle(X(int(r)), yy, 5, fill=col)
        c.text(X(int(r)) + 9, yy + 4.3, f"{lab} {r}", size=FS_S,
               weight=700 if key == "hybrid" else 600, color=col)
    # what the hybrid passes on
    x = 450
    c.rect(x, 40, W - x, 262, rx=R_PANEL, fill=PANEL)
    c.text(x + 14, 64, f"The hybrid's top 5 (the reader sees the first {S('250', 'word budget, LongMemEval and PerLTQA')} words)", size=FS_M, weight=700)
    yy = 78
    for i, u in enumerate(q["hybrid_top5"]):
        t = u["text"].rstrip(" .…")
        shown = fit_words(c, t, W - x - 58, FS_S)
        quote(shown, LME, "hybrid_top5", i, "text")
        c.rect(x + 10, yy, W - x - 20, 28, rx=R_CARD, fill=WHITE, stroke=HAIR, sw=SW_HAIR)
        c.text(x + 20, yy + 18.5, S(str(i + 1), "rank = position in the saved top-5 list"), size=FS_S, weight=700, color=MUTED)
        c.rich(x + 36, yy + 18.5, rich_lines(shown, 10_000, FS_S, {"total": MATCH, "number": MATCH})[0], size=FS_S)
        yy += 33
    pred = quote(q["pred"]["Hybrid"], LME, "pred", "Hybrid")
    c.icon("robot", x + 12, yy + 8, 28)
    c.rich(x + 48, yy + 28, [("“", {}), (pred, {"weight": 700, "color": BAD}), ("”  (BM25: the same answer)",
                                                                                 {"color": MUTED})], size=FS_S)
    quote(q["pred"]["BM25"], LME, "pred", "BM25")
    agg = (f"Not rare: on LoCoMo, of the {K('comp_minilm_only')} questions where only MiniLM has the evidence in "
           f"its top 10, the hybrid drops {K('comp_minilm_only_dropped')}.")
    for k_, ln in enumerate(rich_lines(agg, 420, FS_S, {K('comp_minilm_only_dropped') + ".": {"weight": 700, "color": BAD}},
                                       base={"color": MUTED})):
        c.rich(0, 282 + 17 * k_, ln, size=FS_S)
    c.h = 306
    return c


def fig_tryit():
    """The demo, as a viewer would type it: four commands and the ranked list it prints."""
    at("fig:tryit")
    W, H = 880, 330
    c = Canvas(W, H)
    q = ex(Q40)
    lw = 330
    steps = [("Install", ["pip install -r requirements.txt"]),
             (S("Get LoCoMo (2.8 MB)", "download size (scripts/download_data.sh)"), ["bash scripts/download_data.sh"]),
             ("Get MiniLM (optional)", ["bash scripts/download_models.sh"]),
             ("Search one user's memory", ["python3 scripts/demo.py \\", S("  --conv conv-41 --qid 40 \\", "demo command"),
                                           S("  --granularity turn --speaker 0.3", "demo command (CV speaker weight)")])]
    y = 0
    for i, (head, cmds) in enumerate(steps):
        c.circle(11, y + 11, 11, fill=INK)
        c.text(11, y + 15.6, S(str(i + 1), "command step number"), size=FS_M, weight=700, color=WHITE, anchor="middle")
        c.text(32, y + 16, head, size=FS_M, weight=700)
        bh = 14 + 18 * len(cmds)
        c.rect(32, y + 26, lw - 32, bh, rx=R_CARD, fill=PANEL)
        for j, cmd in enumerate(cmds):
            c.text(44, y + 44 + 18 * j, cmd, size=FS_S, family=MONO)
        y += 26 + bh + 16
    c.para(0, y + 4, "--web opens the same search in a browser; the Python API is MemorySearcher "
           "(docs/usage.md).", lw, size=FS_S, color=MUTED)
    # output
    ox, ow = lw + 30, W - lw - 30
    oh = 260   # 138 + 2 rows + the "…" line + rule + two lines of text + padding
    c.rect(ox, 0, ow, oh, rx=R_PANEL, fill=PANEL)
    c.text(ox + 14, 22, "Output (columns shortened)", size=FS_S, weight=700, color=MUTED)
    c.text(ox + 14, 46, "Q: " + quote(q["question"], Q40, "question"), size=FS_S, family=MONO)
    c.text(ox + 14, 66, "Gold answer: " + quote(q["gold"], Q40, "gold"), size=FS_S, family=MONO)
    c.text(ox + 14, 86, S("turn memory, hybrid, recency=0.0, speaker=0.3", "demo header"), size=FS_S, family=MONO, color=MUTED)
    c.text(ox + 14, 114, " #  session  memory", size=FS_S, family=MONO, weight=700)
    top = q["hybrid_top5"][0]
    kyle = q["evidence"][0]
    r_k0 = N("speaker_signal_ranks.csv", {"qid": Q40, "beta": "0.0", "uid": "D8:4"}, "rank", "int")
    r_k3 = N("speaker_signal_ranks.csv", {"qid": Q40, "beta": "0.3", "uid": "D8:4"}, "rank", "int")
    r_s3 = N("speaker_signal_ranks.csv", {"qid": Q40, "beta": "0.3", "uid": "D22:7"}, "rank", "int")
    rows = [(S("1", "rank of D31:3 at speaker 0.3 (scripts/demo.py output)"),
             quote("John: Wow, Maria, how cute! …", Q40, "hybrid_top5", 0, "text"), False),
            (r_k3, quote("John: Thanks, Maria! … his name is Kyle!", Q40, "evidence", 0, "text"), True)]
    yy = 138
    for rk, body, good in rows:
        if good:
            c.rect(ox + 8, yy - 15, ow - 16, 22, rx=R_CARD, fill=GOOD_T)
        sess = S(str(top["session"] if not good else kyle["session"]), "session number of the quoted turn (slide_examples.json)")
        c.text(ox + 14, yy, f"{rk:>2}  {str(sess):<7}  {body}" + (" *" if good else ""), size=FS_S,
               family=MONO, color=GOOD if good else INK, weight=700 if good else 400)
        yy += 24
    c.text(ox + 14, yy, " …", size=FS_S, family=MONO, color=MUTED)
    c.text(ox + ow - 14, yy, "* = evidence", size=FS_S, family=MONO, color=MUTED, anchor="end")
    c.line(ox + 14, yy + 16, ox + ow - 14, yy + 16, stroke=HAIR, sw=SW_HAIR)
    c.para(ox + 14, yy + 40, f"With --speaker {S('0', 'signal off')} the Kyle turn is #{r_k0}; the speaker bonus lifts it to "
           f"#{r_k3}. Sara's turn stays far down (#{r_s3}).", ow - 28, size=FS_S, color=INK)
    c.h = max(y + 30, oh)
    return c


def fig_overview_mini():
    """The three method stages and the add-on as four boxes, one per conclusion item on the last slide (box i sits next to item i)."""
    at("fig:overview_mini")
    W, bh, pitch = 260, 76, 102
    c = Canvas(W, 3 * pitch + bh)
    a_ = S("0.5", "hybrid weight alpha")
    steps = [("Mixed memory", "turns, facts and summaries", "card_file_box", OURS_T, OURS, SW_EMPH, None),
             ("Hybrid ranking", f"BM25 + MiniLM, α = {a_}", "magnifying_glass_tilted_left", STD_T, HAIR, SW_LINE, None),
             ("Budget and reader", "B words, frozen reader", "robot", STD_T, HAIR, SW_LINE, None),
             ("Add-on: personal signals", "speaker, recency; optional", "speaking_head", WHITE, OURS, SW_LINE, "6 4")]
    for i, (head, sub_, ic, fill, stroke, sw, dash) in enumerate(steps):
        y = i * pitch
        c.rect(0, y, W, bh, rx=R_PANEL, fill=fill, stroke=stroke, sw=sw, dash=dash)
        col = STD if fill == STD_T else OURS
        if dash:
            c.circle(24, y + 26, 11, fill=WHITE, stroke=col, sw=SW_LINE)
            c.text(24, y + 30.6, "+", size=FS_M, weight=700, color=col, anchor="middle")
        else:
            badge(c, 24, y + 26, i + 1, col)
        c.text(44, y + 31, head, size=FS_M, weight=700)
        if sub_.startswith("B words"):   # the budget symbol in italic serif, as on the other slides
            c.rich(44, y + 55, [("B", {"family": SERIF, "italic": True}), (sub_[1:], {})], size=FS_S, color=MUTED)
        else:
            c.text(44, y + 55, sub_, size=FS_S, color=OURS if dash else MUTED, weight=600 if dash else 400)
        c.icon(ic, W - 38, y + 14, 20)
        if i < 2:
            c.arrow([(W / 2, y + bh + 1), (W / 2, y + pitch - 2)], color=INK, head=5)
    return c


def fig_limits():
    """Six limitations as a 2 x 3 grid of short cards, one icon each."""
    at("fig:limits")
    W = 880
    cw = (W - 2 * GAP) / 3
    ch = 136
    c = Canvas(W, 2 * ch + GAP)
    bt = "tables/baseline_tests.csv"
    ukey = {"dataset": "LoCoMo users", "metric": "R@10", "compared": "BM25", "role": "user level"}
    items = [
        ("card_index_dividers", "No memory-system baselines",
         "Mem0 and SeCom were not run; only rankers were compared, under one word budget."),
        ("brain", "Small dense model",
         "MiniLM is a small encoder. A stronger one could change how dense and BM25 compare."),
        ("bust_in_silhouette", f"{K('locomo_users')} users",
         f"Retrieval holds per user (hybrid above BM25 for {N(bt, ukey, 'users_improved', 'int')} of "
         f"{K('locomo_users')}, p = {N(bt, ukey, 'p', 'p3')}), but the reader tests count questions, not users."),
        ("balance_scale", "The judge grades itself",
         f"Llama-3.2-3B is a reader and the judge; it agrees with the label on {K('audit_self_agree')} of its "
         f"own {K('audit_self_n')} audited answers. The GPU readers were not audited."),
        ("memo", "Facts are given, not built",
         "LoCoMo's facts and summaries were written by an LLM, not by MemRank."),
        ("page_facing_up", "Budget set by the hybrid",
         f"On LoCoMo the word budget is the length of the hybrid's top {S('5', 'top-5 context')} turns: the same for every row, but "
         "chosen from one ranker."),
    ]
    for i, (ic, head, body) in enumerate(items):
        x = (i % 3) * (cw + GAP)
        y = (i // 3) * (ch + GAP)
        c.rect(x, y, cw, ch, rx=R_CARD, fill=PANEL)
        c.icon(ic, x + 14, y + 12, 20, inline=True)
        c.text(x + 42, y + 28, head, size=FS_M, weight=700)
        c.para(x + 14, y + 54, body, cw - 28, size=FS_M, color=INK, lh=1.35)
    return c


ALL = {
    "bg_memory": fig_bg_memory, "bg_ranking": fig_bg_ranking, "intro": fig_intro, "challenges": fig_challenges,
    "setup_notation": fig_setup_notation, "setup_eval": fig_setup_eval, "overview": fig_overview,
    "step1": fig_step1, "step2": fig_step2, "step3": fig_step3, "case_gold": fig_case_gold, "case_lme": fig_case_lme,
    "tryit": fig_tryit, "limits": fig_limits, "overview_mini": fig_overview_mini,
}


def build(out, names=None):
    out = Path(out)
    for name in names or ALL:
        start = len(nums.ROWS)
        cv = ALL[name]()
        cv.save(out / name)
        nums.save(out / f"{name}.numbers.csv", nums.ROWS[start:])
        print("wrote", name)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "out/fig", sys.argv[2:] or None)
