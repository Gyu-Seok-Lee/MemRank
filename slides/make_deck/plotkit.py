"""Plot and table primitives in the same visual language as the figures (svgkit)."""
from __future__ import annotations

import math

from svgkit import *  # noqa: F401,F403
from svgkit import text_width

GRID = "#E7E9ED"
AX = "#3A414B"

# series styles for rankers: MemRank's ranker is the only coloured line; baselines are grays told
# apart by dash pattern (one meaning per colour, see svgkit).
C_OURS = OURS
SERIES_STYLE = {          # name -> (colour, stroke width, dash)
    "Hybrid": (OURS, SW_EMPH, None),
    "BM25 + RM3": ("#3A414B", SW_LINE, "6 3"),
    "BM25": ("#3A414B", SW_LINE, None),
    "QL": ("#7A828D", SW_LINE, "2 2.5"),
    "RRF": ("#7A828D", SW_LINE, "8 3 2 3"),
    "MiniLM": ("#9AA2AD", SW_LINE, None),
    "other": ("#D3D7DD", SW_HAIR, None),
}


def lerp(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


# sequential (more = darker) gray ramp, and a green-white-red diverging ramp for changes
SEQ = ["#F7F8F9", "#E4E7EB", "#C9CED5", "#A2A9B3", "#737C88", "#454D58"]
DIV_POS = ["#F7F8F9", "#DCEEDF", "#A9D3B0", "#6AAF77", "#2E8540"]
DIV_NEG = ["#F7F8F9", "#F8DEDB", "#ECAEA8", "#D9726A", "#C23B32"]


def ramp(stops, t):
    t = max(0.0, min(1.0, t))
    n = len(stops) - 1
    i = min(int(t * n), n - 1)
    return lerp(stops[i], stops[i + 1], t * n - i)


def luminance(hexc):
    r, g, b = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


class Axes:
    """Cartesian axes inside a Canvas, from (x, y) top-left with size (w, h)."""

    def __init__(self, c, x, y, w, h, xlim, ylim, xlog=False):
        self.c, self.x, self.y, self.w, self.h = c, x, y, w, h
        self.xlim, self.ylim, self.xlog = xlim, ylim, xlog

    def X(self, v):
        a, b = self.xlim
        if self.xlog:
            a, b, v = math.log10(a), math.log10(b), math.log10(v)
        return self.x + (v - a) / (b - a) * self.w

    def Y(self, v):
        a, b = self.ylim
        return self.y + self.h - (v - a) / (b - a) * self.h

    def frame(self, xticks, yticks, xfmt=str, yfmt=str, xlabel=None, ylabel=None, grid=True, size=FS_S,
              ylabel_dx=50):
        c = self.c
        if grid:
            for t in yticks:
                c.line(self.x, self.Y(t), self.x + self.w, self.Y(t), stroke=GRID, sw=SW_HAIR, cap="butt")
        c.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, stroke=AX, sw=SW_HAIR, cap="butt")
        c.line(self.x, self.y, self.x, self.y + self.h, stroke=AX, sw=SW_HAIR, cap="butt")
        for t in xticks:
            xx = self.X(t)
            c.line(xx, self.y + self.h, xx, self.y + self.h + 4, stroke=AX, sw=SW_HAIR, cap="butt")
            c.text(xx, self.y + self.h + 18, xfmt(t), size=size, color=MUTED, anchor="middle")
        for t in yticks:
            yy = self.Y(t)
            c.line(self.x - 4, yy, self.x, yy, stroke=AX, sw=SW_HAIR, cap="butt")
            c.text(self.x - 8, yy + size * 0.36, yfmt(t), size=size, color=MUTED, anchor="end")
        if xlabel:
            if isinstance(xlabel, list):
                c.rich(self.x + self.w / 2, self.y + self.h + 38, xlabel, size=size, anchor="middle")
            else:
                c.text(self.x + self.w / 2, self.y + self.h + 38, xlabel, size=size, anchor="middle")
        if ylabel:
            yl = ylabel if isinstance(ylabel, str) else "".join(t for t, _ in ylabel)
            cx, cy = self.x - ylabel_dx, self.y + self.h / 2
            c.begin(transform=f"rotate(-90 {cx:.1f} {cy:.1f})")
            if isinstance(ylabel, list):
                c.rich(cx, cy, ylabel, size=size, anchor="middle")
            else:
                c.text(cx, cy, yl, size=size, anchor="middle")
            c.end()

    def line(self, xs, ys, color, sw=SW_LINE, marker=True, r=2.6, dash=None, opacity=None, shape="o"):
        pts = [(self.X(a), self.Y(b)) for a, b in zip(xs, ys)]
        self.c.polyline(pts, stroke=color, sw=sw, dash=dash, opacity=opacity)
        if marker:
            for px, py in pts:
                marker_at(self.c, px, py, r, color, shape, opacity)
        return pts

    def step(self, xs, ys, color, sw=SW_EMPH, dash=None):
        pts = []
        for i, (a, b) in enumerate(zip(xs, ys)):
            if i:
                pts.append((self.X(a), self.Y(ys[i - 1])))
            pts.append((self.X(a), self.Y(b)))
        self.c.polyline(pts, stroke=color, sw=sw, dash=dash, join="miter", cap="butt")
        return pts


def marker_at(c, x, y, r, color, shape="o", opacity=None):
    """Point marker: o circle, s square, d diamond, t triangle, w open circle."""
    if shape == "s":
        c.rect(x - r, y - r, 2 * r, 2 * r, fill=color, stroke=WHITE, sw=SW_HAIR, opacity=opacity)
    elif shape == "d":
        c.path(f"M{x:.2f},{y - r * 1.3:.2f} L{x + r * 1.3:.2f},{y:.2f} L{x:.2f},{y + r * 1.3:.2f} "
               f"L{x - r * 1.3:.2f},{y:.2f} Z", fill=color, stroke=WHITE, sw=SW_HAIR, opacity=opacity)
    elif shape == "t":
        c.path(f"M{x:.2f},{y - r * 1.3:.2f} L{x + r * 1.2:.2f},{y + r * 0.9:.2f} L{x - r * 1.2:.2f},{y + r * 0.9:.2f} Z",
               fill=color, stroke=WHITE, sw=SW_HAIR, opacity=opacity)
    elif shape == "w":
        c.circle(x, y, r, fill=WHITE, stroke=color, sw=SW_LINE, opacity=opacity)
    else:
        c.circle(x, y, r, fill=color, stroke=WHITE, sw=SW_HAIR, opacity=opacity)


def label_right(c, x, y, s, color, size=FS_S, weight=600):
    c.text(x + 6, y + size * 0.36, s, size=size, color=color, weight=weight)


def spread_labels(ys, min_gap):
    """Nudge label y positions apart (keeps order)."""
    idx = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(idx)):
        a, b = idx[k - 1], idx[k]
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


# ------------------------------------------------------------------- heatmap
def heatmap(c, x, y, cw, ch, rows, cols, vals, color_fn, fmt="{:.3f}", size=11.5, row_size=11.5,
            col_size=11, marks=None, bold=None, row_w=None, col_wrap=None, gap=2):
    """vals[i][j]; color_fn(v) -> hex. marks[(i,j)] -> superscript text; bold -> set of cells."""
    marks = marks or {}
    bold = bold or set()
    row_w = row_w or max(text_width(r, row_size, 500) for r in rows) + 14
    x0 = x + row_w
    for j, col in enumerate(cols):
        lines = col if isinstance(col, (list, tuple)) else [col]
        for k, ln in enumerate(lines):
            c.text(x0 + j * cw + cw / 2, y - 8 - (len(lines) - 1 - k) * (col_size + 3), ln, size=col_size,
                   weight=600, color=INK, anchor="middle")
    for i, r in enumerate(rows):
        yy = y + i * ch
        c.text(x0 - 10, yy + ch / 2 + row_size * 0.36, r, size=row_size, weight=500, anchor="end")
        for j in range(len(cols)):
            v = vals[i][j]
            if v is None:
                continue
            fill = color_fn(v)
            c.rect(x0 + j * cw + gap / 2, yy + gap / 2, cw - gap, ch - gap, rx=2, fill=fill)
            tc = WHITE if luminance(fill) < 0.5 else INK
            s = fmt.format(v)
            w = 700 if (i, j) in bold else 400
            runs = [(s, {"weight": w})]
            if (i, j) in marks:
                runs.append((marks[(i, j)], {"sup": True, "weight": w}))
            c.rich(x0 + j * cw + cw / 2, yy + ch / 2 + size * 0.36, runs, size=size, color=tc, anchor="middle")
    return x0


def colorbar(c, x, y, w, h, color_fn, lo, hi, ticks, labels, label=None, size=FS_S, vertical=False):
    """ticks: values; labels: the strings shown for them (already registered by the caller)."""
    n = 60
    for k in range(n):
        v = lo + (hi - lo) * k / (n - 1)
        if vertical:
            c.rect(x, y + h - (k + 1) * h / n, w, h / n + 0.4, fill=color_fn(v))
        else:
            c.rect(x + k * w / n, y, w / n + 0.4, h, fill=color_fn(v))
    c.rect(x, y, w, h, stroke=HAIR, sw=SW_HAIR)
    for t, lab in zip(ticks, labels):
        if vertical:
            yy = y + h - (t - lo) / (hi - lo) * h
            c.line(x + w, yy, x + w + 4, yy, stroke=AX, sw=SW_HAIR, cap="butt")
            c.text(x + w + 8, yy + size * 0.36, lab, size=size, color=MUTED)
        else:
            xx = x + (t - lo) / (hi - lo) * w
            c.line(xx, y + h, xx, y + h + 4, stroke=AX, sw=SW_HAIR, cap="butt")
            c.text(xx, y + h + 17, lab, size=size, color=MUTED, anchor="middle")
    if label:
        c.text(x + w / 2, y - 6, label, size=size, color=MUTED, anchor="middle")


# ------------------------------------------------------------- booktabs table
class Table:
    """Booktabs-style table in paper style: serif text, top/mid/bottom rules only, no row fills.
    cells are strings or (string, style dict) with keys bold, underline, color, sup (superscript text), italic."""

    def __init__(self, c, x, y, colw, aligns, size=FS_M, rowh=None, family=SERIF):
        self.c, self.x, self.y = c, x, y
        self.colw, self.aligns, self.size = colw, aligns, size
        self.rowh = rowh or size * 1.75
        self.family = family
        self.cy = y
        self.width = sum(colw)

    def rule(self, heavy=False, x0=None, x1=None, gap=0):
        x0 = self.x if x0 is None else x0
        x1 = self.x + self.width if x1 is None else x1
        self.c.line(x0 + gap, self.cy, x1 - gap, self.cy, stroke=INK, sw=SW_LINE if heavy else SW_HAIR, cap="butt")

    def toprule(self):
        self.rule(True)
        self.cy += 3

    def midrule(self):
        self.cy += 3
        self.rule(False)
        self.cy += 3

    def bottomrule(self):
        self.cy += 3
        self.rule(True)

    def cmidrule(self, j0, j1):
        x0 = self.x + sum(self.colw[:j0])
        x1 = self.x + sum(self.colw[:j1 + 1])
        self.c.line(x0 + 6, self.cy + 2, x1 - 6, self.cy + 2, stroke=INK, sw=SW_HAIR, cap="butt")

    def span_header(self, spans, size=None):
        """spans: list of (j0, j1, text). Writes a row with centred spanning labels and cmidrules under them."""
        size = size or self.size
        yb = self.cy + self.rowh * 0.68
        for j0, j1, t in spans:
            x0 = self.x + sum(self.colw[:j0])
            x1 = self.x + sum(self.colw[:j1 + 1])
            self.c.text((x0 + x1) / 2, yb, t, size=size, family=self.family, anchor="middle")
        self.cy += self.rowh * 0.92
        for j0, j1, t in spans:
            if j1 > j0 or True:
                self.cmidrule(j0, j1)
        self.cy += 2

    def row(self, cells, bg=None, size=None, italic_row=False, h=None):
        size = size or self.size
        h = h or self.rowh
        # bg is accepted for old callers but ignored: paper tables have no shaded rows
        xx = self.x
        yb = self.cy + h / 2 + size * 0.34
        for j, cell in enumerate(cells):
            st = {}
            if isinstance(cell, tuple):
                cell, st = cell
            if cell is None or cell == "":
                xx += self.colw[j]
                continue
            runs = [(cell, {"weight": 700 if st.get("bold") else 400, "italic": st.get("italic", italic_row),
                            "color": st.get("color")})]
            runs[0] = (runs[0][0], {k: v for k, v in runs[0][1].items() if v is not None})
            if st.get("sup"):
                runs.append((st["sup"], {"sup": True, "size": FS_S}))
            w = self.c.rich_width(runs, size, self.family)
            al = st.get("align", self.aligns[j])
            if al == "l":
                tx = xx + 8
            elif al == "r":
                tx = xx + self.colw[j] - 8 - w
            else:
                tx = xx + self.colw[j] / 2 - w / 2
            self.c.rich(tx, yb, runs, size=size, family=self.family, color=st.get("color", INK))
            if st.get("underline"):
                w0 = self.c.rich_width(runs[:1], size, self.family)
                self.c.line(tx, yb + 2.6, tx + w0, yb + 2.6, stroke=st.get("color", INK), sw=SW_HAIR, cap="butt")
            xx += self.colw[j]
        self.cy += h

    def group(self, label, size=None):
        size = size or self.size
        self.c.text(self.x + 8, self.cy + self.rowh * 0.66, label, size=FS_S, italic=True,
                    family=self.family, color=MUTED)
        self.cy += self.rowh * 0.9
