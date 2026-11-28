"""Small SVG drawing kit for the MemRank figures and plots.

Everything is drawn as plain SVG (rect, path, text, nested icon paths), then
LibreOffice converts SVG -> PDF and pdftoppm turns the PDF into a 300 dpi PNG.
Text widths come from the real font files through Pillow, so layout code can
centre and wrap text exactly.
"""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import ImageFont

HERE = Path(__file__).resolve().parent
ICON_DIR = HERE / "icons"

# ----------------------------------------------------------------- design tokens
# One palette, each colour with one meaning across every figure, chart and table:
#   purple  OURS     MemRank only (its new parts in the method figure, its configuration in results)
#   blue    TURN     raw dialogue turns          (used for nothing else)
#   teal    FACT     extracted facts             (used for nothing else)
#   taupe   SUMM     session summaries           (used for nothing else)
#   green   GOOD     correct answer / evidence found
#   red     BAD      wrong answer / evidence missed; never a data series
#   grays   STD/G*   baselines and standard parts, told apart by dash pattern
#   gold    MATCHC   a word the question and a memory share
INK = "#1D232B"        # main text
MUTED = "#5E6773"      # secondary text
FAINT = "#9099A4"      # tertiary text, ticks
HAIR = "#CDD2D9"       # hairlines, outlines of neutral boxes
PANEL = "#F5F6F8"      # neutral panel fill
PANEL2 = "#EEF0F3"
WHITE = "#FFFFFF"

TURN, TURN_T = "#3F6FB0", "#E6EEF8"
FACT, FACT_T = "#16807C", "#DDF0EE"
SUMM, SUMM_T = "#7A6A58", "#EFEBE6"
OURS, OURS_T = "#6B4FA0", "#EEE9F6"
STD, STD_T = "#5E6773", "#F1F2F4"
GOOD, GOOD_T = "#2E8540", "#E4F2E6"
BAD, BAD_T = "#C23B32", "#FBE7E5"
GOLD = MATCHC = "#A86F00"
MATCH = {"weight": 700, "color": MATCHC}

# three stroke weights (pt at slide scale)
SW_HAIR = 0.75   # card outlines, grid lines, table rules
SW_LINE = 1.25   # panel borders, arrows, plot lines of baselines
SW_EMPH = 2.25   # emphasis: MemRank's line, highlighted boxes
SW_ARROW = SW_LINE

# one dash pattern for every annotation line (cut-offs, optional parts, reference lines)
DASH = "4 3"

# icon sizes: actors (person, reader, memory store) and inline label icons
ICON_ACTOR, ICON_INLINE = 28, 20
ACTOR_ICONS = {"bust_in_silhouette", "robot", "card_file_box", "man", "woman"}

# grays outside the token set are mapped onto it when a figure is written
GRAY_MAP = {"#3A414B": "#1D232B", "#7A828D": "#5E6773", "#9AA2AD": "#9099A4", "#E7E9ED": "#CDD2D9",
            "#F1F2F4": "#F5F6F8", "#EEF0F3": "#F5F6F8"}

# two corner radii (0 for data marks)
R_PANEL = 10
R_CARD = 4
R_CHIP = 4

# three text sizes (pt at slide scale; figures are drawn 1 px = 1 pt and placed at that size)
FS_S, FS_M, FS_L = 12, 14, 17

SANS = "Inter"
SERIF = "FreeSerif"   # math (Times-like, broad Unicode coverage)
MONO = "DejaVu Sans Mono"   # commands on the "Try it" slide

_FONT_FILES = {
    (SANS, 400, False): "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
    (SANS, 500, False): "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
    (SANS, 600, False): "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    (SANS, 700, False): "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    (SANS, 400, True): "/usr/share/fonts/opentype/inter/Inter-Italic.otf",
    (SANS, 500, True): "/usr/share/fonts/opentype/inter/Inter-MediumItalic.otf",
    (SANS, 600, True): "/usr/share/fonts/opentype/inter/Inter-SemiBoldItalic.otf",
    (SANS, 700, True): "/usr/share/fonts/opentype/inter/Inter-BoldItalic.otf",
    (MONO, 400, False): "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    (MONO, 700, False): "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
}
_cache: dict = {}


def _serif_file(weight, italic):
    import glob
    names = {(400, False): "FreeSerif.ttf", (400, True): "FreeSerifItalic.ttf",
             (700, False): "FreeSerifBold.ttf", (700, True): "FreeSerifBoldItalic.ttf"}
    w = 700 if weight >= 600 else 400
    hits = glob.glob(f"/usr/share/fonts/**/{names[(w, italic)]}", recursive=True)
    return hits[0]


def font(family=SANS, size=12, weight=400, italic=False):
    key = (family, size, weight, italic)
    if key not in _cache:
        if family == SERIF:
            path = _serif_file(weight, italic)
        else:
            w = min(_FONT_FILES, key=lambda k: (k[0] != family, k[2] != italic, abs(k[1] - weight)))
            path = _FONT_FILES[w]
        # Pillow measures in pixels at the given size; SVG user units = px.
        _cache[key] = ImageFont.truetype(path, size=max(1, round(size * 20)))
    return _cache[key]


def text_width(s, size=12, weight=400, italic=False, family=SANS):
    return font(family, size, weight, italic).getlength(s) / 20.0


def wrap(s, width, size=12, weight=400, italic=False, family=SANS):
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if text_width(trial, size, weight, italic, family) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _f(v):
    return f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


# ----------------------------------------------------------------------- icons
_icon_cache: dict = {}


def _icon_body(name):
    if name not in _icon_cache:
        src = (ICON_DIR / f"{name}.svg").read_text()
        vb = re.search(r'viewBox="([^"]+)"', src).group(1).split()
        body = re.sub(r"^.*?<svg[^>]*>", "", src, flags=re.S)
        body = re.sub(r"</svg>\s*$", "", body.strip())
        body = re.sub(r"<metadata>.*?</metadata>", "", body, flags=re.S)  # drop embedded file metadata
        _icon_cache[name] = (float(vb[2]), body)
    return _icon_cache[name]


NUMERIC = re.compile(r"^[-+\u2212\u2013\u2264<>=p ]*[\d.,]+%?[\u2020*]*$")   # ".41", "+.020", "p < .001", "56%"


class Canvas:
    def __init__(self, w, h, bg=WHITE):
        self.w, self.h = w, h
        self.items: list[str] = []
        self.bg = bg
        self._stack: list[int] = []

    # ------------------------------------------------------------- groups
    def begin(self, opacity=None, transform=None):
        attrs = ""
        if opacity is not None and opacity < 1:
            attrs += f' opacity="{_f(opacity)}"'
        if transform:
            attrs += f' transform="{transform}"'
        self.items.append(f"<g{attrs}>")

    def end(self):
        self.items.append("</g>")

    # ------------------------------------------------------------- shapes
    def rect(self, x, y, w, h, rx=0, fill="none", stroke="none", sw=SW_HAIR, dash=None, opacity=None):
        a = f'x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}"'
        if 0 < rx < R_CARD:   # only the two token radii; small rounded data marks become square
            rx = 0
        if rx:
            a += f' rx="{_f(rx)}" ry="{_f(rx)}"'
        a += f' fill="{fill}" stroke="{stroke}"'
        if stroke != "none":
            a += f' stroke-width="{_f(sw)}"'
        if dash:
            a += f' stroke-dasharray="{DASH}"'
        if opacity is not None:
            a += f' opacity="{_f(opacity)}"'
        self.items.append(f"<rect {a}/>")

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=SW_HAIR, opacity=None):
        a = f'cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r)}" fill="{fill}" stroke="{stroke}"'
        if stroke != "none":
            a += f' stroke-width="{_f(sw)}"'
        if opacity is not None:
            a += f' opacity="{_f(opacity)}"'
        self.items.append(f"<circle {a}/>")

    def path(self, d, stroke=INK, sw=SW_LINE, fill="none", dash=None, cap="round", join="round", opacity=None):
        a = f'd="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{_f(sw)}"'
        a += f' stroke-linecap="{cap}" stroke-linejoin="{join}"'
        if dash:
            a += f' stroke-dasharray="{DASH}"'
        if opacity is not None:
            a += f' opacity="{_f(opacity)}"'
        self.items.append(f"<path {a}/>")

    def line(self, x1, y1, x2, y2, **kw):
        self.path(f"M{_f(x1)} {_f(y1)} L{_f(x2)} {_f(y2)}", **kw)

    def polyline(self, pts, **kw):
        d = "M" + " L".join(f"{_f(x)} {_f(y)}" for x, y in pts)
        self.path(d, **kw)

    def head(self, x, y, angle, color=INK, size=7.0):
        """Filled arrowhead with its tip at (x, y), pointing along angle (rad)."""
        back = size
        half = size * 0.42
        bx, by = x - back * math.cos(angle), y - back * math.sin(angle)
        nx, ny = -math.sin(angle), math.cos(angle)
        p1 = (bx + half * nx, by + half * ny)
        p2 = (bx - half * nx, by - half * ny)
        notch = (x - back * 0.78 * math.cos(angle), y - back * 0.78 * math.sin(angle))
        d = (f"M{_f(x)} {_f(y)} L{_f(p1[0])} {_f(p1[1])} L{_f(notch[0])} {_f(notch[1])} "
             f"L{_f(p2[0])} {_f(p2[1])} Z")
        self.items.append(f'<path d="{d}" fill="{color}" stroke="none"/>')

    def arrow(self, pts, color=INK, sw=SW_ARROW, dash=None, head=7.0, r=8, both=False):
        """Orthogonal (or straight) arrow through pts with rounded corners."""
        pts = [(float(x), float(y)) for x, y in pts]
        # shorten the last segment so the line ends under the arrowhead
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        ang = math.atan2(yb - ya, xb - xa)
        end = (xb - head * 0.7 * math.cos(ang), yb - head * 0.7 * math.sin(ang))
        start = pts[0]
        if both:
            (xc, yc), (xd, yd) = pts[1], pts[0]
            ang0 = math.atan2(yd - yc, xd - xc)
            start = (xd - head * 0.7 * math.cos(ang0), yd - head * 0.7 * math.sin(ang0))
        body = [start] + pts[1:-1] + [end]
        d = f"M{_f(body[0][0])} {_f(body[0][1])}"
        for i in range(1, len(body) - 1):
            (x0, y0), (x1, y1), (x2, y2) = body[i - 1], body[i], body[i + 1]
            l1 = math.hypot(x1 - x0, y1 - y0)
            l2 = math.hypot(x2 - x1, y2 - y1)
            rr = min(r, l1 / 2, l2 / 2)
            ax, ay = x1 - rr * (x1 - x0) / l1, y1 - rr * (y1 - y0) / l1
            bx, by = x1 + rr * (x2 - x1) / l2, y1 + rr * (y2 - y1) / l2
            d += f" L{_f(ax)} {_f(ay)} Q{_f(x1)} {_f(y1)} {_f(bx)} {_f(by)}"
        d += f" L{_f(body[-1][0])} {_f(body[-1][1])}"
        self.path(d, stroke=color, sw=sw, dash=dash)
        self.head(xb, yb, ang, color, head)
        if both:
            self.head(pts[0][0], pts[0][1], ang0, color, head)

    def curve(self, p0, c1, c2, p1, color=INK, sw=SW_ARROW, dash=None, head=7.0, arrow=True):
        """Cubic Bezier connector, arrowhead at p1."""
        ang = math.atan2(p1[1] - c2[1], p1[0] - c2[0])
        endp = (p1[0] - head * 0.7 * math.cos(ang), p1[1] - head * 0.7 * math.sin(ang)) if arrow else p1
        d = (f"M{_f(p0[0])} {_f(p0[1])} C{_f(c1[0])} {_f(c1[1])} {_f(c2[0])} {_f(c2[1])} "
             f"{_f(endp[0])} {_f(endp[1])}")
        self.path(d, stroke=color, sw=sw, dash=dash)
        if arrow:
            self.head(p1[0], p1[1], ang, color, head)

    # --------------------------------------------------------------- text
    def text(self, x, y, s, size=12, weight=400, color=INK, anchor="start", italic=False,
             family=SANS, opacity=None, spacing=None):
        tab = family == SANS and NUMERIC.match(s or "")
        fam = f"{SANS}:tnum, {SANS}" if tab else family
        a = f'x="{_f(x)}" y="{_f(y)}" font-family="{fam}" font-size="{_f(size)}"'
        if tab:
            a += ' style="font-feature-settings:\'tnum\'"'   # tabular digits so number columns line up
        if weight != 400:
            a += f' font-weight="{weight}"'
        if italic:
            a += ' font-style="italic"'
        if anchor != "start":
            a += f' text-anchor="{anchor}"'
        if spacing:
            a += f' letter-spacing="{_f(spacing)}"'
        a += f' fill="{color}"'
        if opacity is not None:
            a += f' opacity="{_f(opacity)}"'
        self.items.append(f'<text xml:space="preserve" {a}>{escape(s)}</text>')

    def rich(self, x, y, runs, size=12, color=INK, anchor="start", family=SANS):
        """runs: list of (text, style dict). Style keys: weight, italic, color, family,
        sub, sup, size. Returns the total width. Anchor is resolved by measuring."""
        width = self.rich_width(runs, size, family)
        if anchor == "middle":
            x -= width / 2
        elif anchor == "end":
            x -= width
        out = [f'<text xml:space="preserve" x="{_f(x)}" y="{_f(y)}" font-family="{family}" font-size="{_f(size)}" fill="{color}">']
        shift = 0.0
        for s, st in runs:
            st = st or {}
            fs = st.get("size", size * (0.68 if (st.get("sub") or st.get("sup")) else 1.0))
            want = size * 0.28 if st.get("sub") else (-size * 0.36 if st.get("sup") else 0.0)
            dy = want - shift
            shift = want
            a = ""
            if st.get("family"):
                a += f' font-family="{st["family"]}"'
            if fs != size:
                a += f' font-size="{_f(fs)}"'
            if st.get("weight", 400) != 400:
                a += f' font-weight="{st["weight"]}"'
            if st.get("italic"):
                a += ' font-style="italic"'
            if st.get("color"):
                a += f' fill="{st["color"]}"'
            if abs(dy) > 1e-6:
                a += f' dy="{_f(dy)}"'
            out.append(f"<tspan{a}>{escape(s)}</tspan>")
        out.append("</text>")
        self.items.append("".join(out))
        return width

    def rich_width(self, runs, size=12, family=SANS):
        w = 0.0
        for s, st in runs:
            st = st or {}
            fs = st.get("size", size * (0.68 if (st.get("sub") or st.get("sup")) else 1.0))
            w += text_width(s, fs, st.get("weight", 400), st.get("italic", False), st.get("family", family))
        return w

    def para(self, x, y, s, width, size=12, lh=1.32, **kw):
        lines = wrap(s, width, size, kw.get("weight", 400), kw.get("italic", False), kw.get("family", SANS))
        for i, ln in enumerate(lines):
            self.text(x, y + i * size * lh, ln, size=size, **kw)
        return len(lines)

    # -------------------------------------------------------------- icons
    def icon(self, name, x, y, size, opacity=None, inline=False):
        """Place a Fluent Emoji (flat) icon with its top-left at (x, y). inline=True uses the inline size even for
        an actor icon (a person used as a symbol, not as a speaker)."""
        vb, body = _icon_body(name)
        want = ICON_ACTOR if name in ACTOR_ICONS and not inline else ICON_INLINE   # two sizes, centred on the box
        x, y, size = x + (size - want) / 2, y + (size - want) / 2, want
        s = size / vb
        op = f' opacity="{_f(opacity)}"' if opacity is not None else ""
        self.items.append(f'<g transform="translate({_f(x)} {_f(y)}) scale({s:.4f})"{op}>{body}</g>')

    # ----------------------------------------------------------- composites
    def tag(self, x, y, s, color, fill=None, size=9.5, weight=600, pad=5, h=None, anchor="start",
            text_color=None, stroke=True):
        """Small rounded label chip; (x, y) is the top-left (or top-centre)."""
        w = text_width(s, size, weight) + 2 * pad
        h = h or size + 7
        if anchor == "middle":
            x -= w / 2
        self.rect(x, y, w, h, rx=R_CHIP, fill=fill or color, stroke=color if stroke else "none", sw=SW_HAIR)
        self.text(x + w / 2, y + h / 2 + size * 0.36, s, size=size, weight=weight,
                  color=text_color or (WHITE if fill is None else color), anchor="middle")
        return w

    def step_badge(self, cx, cy, n, color, r=9, size=11):
        self.circle(cx, cy, r, fill=color)
        self.text(cx, cy + size * 0.36, str(n), size=size, weight=700, color=WHITE, anchor="middle")

    # ---------------------------------------------------------------- output
    def svg(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}">')
        bg = [f'<rect x="0" y="0" width="{self.w}" height="{self.h}" fill="{self.bg}"/>'] if self.bg else []
        out = head + "\n" + "\n".join(bg + self.items) + "\n</svg>\n"
        for a, b in GRAY_MAP.items():
            out = out.replace(a, b).replace(a.lower(), b)
        return out

    def save(self, stem, png_dpi=300, pdf=True, png=True):
        """Write stem.svg, stem.pdf (vector, via LibreOffice) and stem.png."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        svg_path = stem.with_suffix(".svg")
        svg_path.write_text(self.svg())
        if pdf or png:
            with tempfile.TemporaryDirectory() as td:
                subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", td, str(svg_path)],
                               check=True, capture_output=True)
                tmp_pdf = Path(td) / (svg_path.stem + ".pdf")
                pdf_path = stem.with_suffix(".pdf")
                pdf_path.write_bytes(tmp_pdf.read_bytes())
            if png:
                subprocess.run(["pdftoppm", "-r", str(png_dpi), "-png", "-singlefile", str(pdf_path),
                                str(stem)], check=True)
        return svg_path


# ------------------------------------------------------------------ extras
def rich_lines(text, width, size=12, highlights=None, base=None):
    """Greedy wrap where some words carry their own style (e.g. bold names).
    Leading/trailing punctuation of a styled word keeps the base style."""
    highlights = highlights or {}
    base = base or {}
    lines, cur, cur_w = [], [], 0.0
    space = text_width(" ", size)
    for w in text.split():
        m = re.match(r"^([^\w]*)(.*?)((?:'s)?[^\w]*)$", w)
        pre, core, post = m.group(1), m.group(2), m.group(3)
        hs = highlights.get(core)
        if hs:
            st = dict(base); st.update(hs)
            parts = [(pre, dict(base)), (core, st), (post, dict(base))]
        else:
            parts = [(w, dict(base))]
        parts = [(t, st) for t, st in parts if t]
        ww = sum(text_width(t, size, st.get("weight", 400), st.get("italic", False), st.get("family", SANS))
                 for t, st in parts)
        if cur and cur_w + space + ww > width:
            lines.append(cur)
            cur, cur_w = [], 0.0
        cur.append(parts)
        cur_w += (space if len(cur) > 1 else 0) + ww
    if cur:
        lines.append(cur)
    out = []
    for ln in lines:
        runs = []
        for i, parts in enumerate(ln):
            for j, (t, st) in enumerate(parts):
                last = (j == len(parts) - 1) and (i < len(ln) - 1)
                runs.append((t + (" " if last else ""), st))
        out.append(runs)
    return out


def rich_para(c, x, y, text, width, size=12, lh=1.34, highlights=None, color=INK, base=None):
    lines = rich_lines(text, width, size, highlights, base)
    for i, runs in enumerate(lines):
        c.rich(x, y + i * size * lh, runs, size=size, color=color)
    return len(lines)


def bubble(c, x, y, w, h, r=8, tail="left", fill=WHITE, stroke=HAIR, sw=SW_HAIR, tail_at=None, dash=None):
    """Speech bubble as one path. tail: 'left' (points left from the side) or 'bottom'."""
    t = 7
    if tail == "left":
        ty = tail_at if tail_at is not None else y + min(16, h / 2)
        d = (f"M{x+r} {y} H{x+w-r} Q{x+w} {y} {x+w} {y+r} V{y+h-r} Q{x+w} {y+h} {x+w-r} {y+h} "
             f"H{x+r} Q{x} {y+h} {x} {y+h-r} V{ty+t*0.6} L{x-t} {ty} L{x} {ty-t*0.6} V{y+r} Q{x} {y} {x+r} {y} Z")
    elif tail == "right":
        ty = tail_at if tail_at is not None else y + min(16, h / 2)
        d = (f"M{x+r} {y} H{x+w-r} Q{x+w} {y} {x+w} {y+r} V{ty-t*0.6} L{x+w+t} {ty} L{x+w} {ty+t*0.6} "
             f"V{y+h-r} Q{x+w} {y+h} {x+w-r} {y+h} H{x+r} Q{x} {y+h} {x} {y+h-r} V{y+r} Q{x} {y} {x+r} {y} Z")
    else:
        d = (f"M{x+r} {y} H{x+w-r} Q{x+w} {y} {x+w} {y+r} V{y+h-r} Q{x+w} {y+h} {x+w-r} {y+h} "
             f"H{x+r} Q{x} {y+h} {x} {y+h-r} V{y+r} Q{x} {y} {x+r} {y} Z")
    c.path(d, stroke=stroke, sw=sw, fill=fill, dash=dash)


def cylinder(c, x, y, w, h, fill=WHITE, stroke=INK, sw=SW_LINE, bands=None):
    """A user's memory store: the Fluent card-file-box icon, centred in the (x, y, w, h) box."""
    c.icon("card_file_box", x + w / 2 - ICON_ACTOR / 2, y + h / 2 - ICON_ACTOR / 2, ICON_ACTOR)


# speakers are drawn as neutral initials (no faces: the data do not tell us anyone's gender).
# Each person keeps one look everywhere: the first speaker of a conversation is a filled slate
# disc, the second an outlined one, with the same letter(s) in every figure.
SPK_A, SPK_A_T = "#3A414B", "#3A414B"
SPK_B, SPK_B_T = "#3A414B", "#FFFFFF"


def speaker(c, x, y, name, size=18, color=None, tint=None, label=None, second=False):
    """Round initial badge with its top-left at (x, y); second=True draws the outlined variant."""
    lab = label or name[0].upper()
    r = size / 2
    if second:
        c.circle(x + r, y + r, r - 0.6, fill=WHITE, stroke=SPK_A, sw=SW_LINE)
        col = SPK_A
    else:
        c.circle(x + r, y + r, r, fill=SPK_A)
        col = WHITE
    c.text(x + r, y + r + size * 0.19, lab, size=size * (0.52 if len(lab) == 1 else 0.42), weight=700,
           color=col, anchor="middle")
