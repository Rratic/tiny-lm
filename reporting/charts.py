"""Shared vector drawing helpers and the baseline charts."""

import itertools
import math
import os
from functools import cache
from io import BytesIO
from pathlib import Path

import fitz
import numpy as np
from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from src.metrics import moving_average

INK = "#152F46"
TEXT = "#203C50"
SOFT = "#546C7E"
LINE = "#D4E1E8"
TEAL = "#006E73"
ORANGE = "#C24A12"
RAW = "#BED8DE"
WHITE = "#FFFFFF"


@cache
def _register_fonts():
    """Use native Chinese weights when available, with an offline PyMuPDF fallback."""
    windows = os.environ.get("WINDIR")
    folder = Path(windows) / "Fonts" if windows else None
    if folder and (folder / "msyh.ttc").is_file() and (folder / "msyhbd.ttc").is_file():
        pdfmetrics.registerFont(TTFont("Regular", str(folder / "msyh.ttc")))
        pdfmetrics.registerFont(TTFont("Bold", str(folder / "msyhbd.ttc")))
    else:
        data = fitz.Font("china-s").buffer
        for name in ("Regular", "Bold"):
            font = TTFont(name, BytesIO(data))
            # Use the small minus glyph when the fallback font lacks U+2212.
            face = font.face
            face.charToGlyph.setdefault(ord("−"), face.charToGlyph[ord("﹣")])
            face.charWidths.setdefault(ord("−"), face.charWidths[ord("﹣")])
            pdfmetrics.registerFont(font)
    pdfmetrics.registerFontFamily(
        "Regular", normal="Regular", bold="Bold", italic="Regular", boldItalic="Bold"
    )


def new_canvas(size):
    _register_fonts()
    return Canvas(BytesIO(), pagesize=size, invariant=1, initialFontName="Regular")


def save_png(canvas, path, scale=4):
    """Rasterize the drawing in memory and write only the requested PNG."""
    canvas.showPage()
    with fitz.open(stream=canvas.getpdfdata(), filetype="pdf") as doc:
        doc[0].get_pixmap(matrix=fitz.Matrix(scale, scale)).save(path)


def label(c, x, y, text, size=9, color=TEXT, bold=False, align="left", angle=0):
    """Text position is the baseline. Coordinates use the PDF bottom-left origin."""
    c.saveState()
    c.translate(float(x), float(y))
    c.rotate(angle)
    c.setFont("Bold" if bold else "Regular", size)
    c.setFillColor(HexColor(color))
    draw = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}
    draw[align](0, 0, str(text))
    c.restoreState()


def line(c, x1, y1, x2, y2, color=LINE, width=0.55, dash=()):
    c.saveState()
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.setDash(dash)
    c.line(x1, y1, x2, y2)
    c.restoreState()


def trace(c, points, color, width, dash=()):
    c.saveState()
    c.setLineWidth(width)
    c.setLineCap(1)
    c.setLineJoin(1)
    c.setDash(dash)
    c.setStrokeColor(HexColor(color))
    p = c.beginPath()
    p.moveTo(*points[0])
    for xy in points[1:]:
        p.lineTo(*xy)
    c.drawPath(p, stroke=1, fill=0)
    c.restoreState()


def marker(c, x, y):
    c.setFillColor(HexColor(WHITE))
    c.setStrokeColor(HexColor(ORANGE))
    c.setLineWidth(1.3)
    c.circle(x, y, 2.15, stroke=1, fill=1)


def loss_chart(c, rows, stats):
    """Local drawing area 516 x 213 points."""
    counts = np.array([int(row["count"]) for row in rows])
    losses = np.array([float(row["train_ce"]) for row in rows])
    moving = moving_average(counts, losses, stats["window"])
    vals = stats["validation"]
    x0, x1, y0, y1 = 42, 508, 34, 185
    total = float(rows[-1]["tokens"])
    low = math.floor(min(float(r["train_ce"]) for r in rows) * 2 - 0.1) / 2
    high = math.ceil(max(float(r["train_ce"]) for r in rows) * 2 + 0.1) / 2

    def x(tokens):
        return x0 + (x1 - x0) * float(tokens) / total

    def y(value):
        return y0 + (y1 - y0) * (float(value) - low) / (high - low)

    for tick in range(math.ceil(low), math.floor(high) + 1):
        line(c, x0, y(tick), x1, y(tick))
        label(c, x0 - 7, y(tick) - 3, tick, 8, SOFT, align="right")
    stride = 500000 if total > 1500000 else 100000
    for tick in range(0, int(total) + 1, stride):
        line(c, x(tick), y0, x(tick), y0 - 3, SOFT, 0.6)
        label(c, x(tick), y0 - 13, f"{tick / 1e6:g}", 8, SOFT, align="center")
    line(c, x0, y0, x1, y0, SOFT)
    line(c, x0, y0, x0, y1, SOFT)
    label(c, 11, (y0 + y1) / 2, "每词元交叉熵（纳特）", 8.5, SOFT, align="center", angle=90)
    label(c, (x0 + x1) / 2, 3, "累计训练词元数（百万）", 8.5, SOFT, align="center")
    warm = x(vals[1]["tokens"])
    line(c, warm, y0, warm, y1, "#97ABB8", 0.7, (2, 2))
    label(c, warm + 5, y1 - 10, "预热结束", 7.6, SOFT)
    trace(c, [(x(r["tokens"]), y(r["train_ce"])) for r in rows], RAW, 0.4)
    trace(c, [(x(r["tokens"]), y(v)) for r, v in zip(rows, moving, strict=True)], TEAL, 1.55)
    coords = [(x(r["tokens"]), y(r["val_ce"])) for r in vals]
    trace(c, coords, ORANGE, 1.2, (4, 2))
    for px, py in coords:
        marker(c, px, py)
    for px, color, name in [
        (42, RAW, "训练单批"),
        (148, TEAL, f"训练（最近 {stats['window']} 步）"),
        (308, ORANGE, "完整验证集"),
    ]:
        line(c, px, 203, px + 21, 203, color, 1.6, (4, 2) if color == ORANGE else ())
        if color == ORANGE:
            marker(c, px + 10, 203)
        label(c, px + 27, 200, name, 8.6, INK)


def shade(value):
    # Piecewise linear continuous scale, with extra contrast for lower weights.
    anchors = [
        (0.0, (230, 244, 246)),
        (0.25, (112, 198, 194)),
        (0.5, (16, 141, 148)),
        (0.75, (9, 93, 117)),
        (1.0, (14, 48, 81)),
    ]
    for (lo, start), (hi, stop) in itertools.pairwise(anchors):
        if value <= hi:
            t = (value - lo) / (hi - lo)
            return Color(*[(a + t * (b - a)) / 255 for a, b in zip(start, stop)])
    raise ValueError(value)


def attention_chart(c, maps, layer, head):
    """Local drawing area 300 x 260 points. Use one-based layer/head labels."""
    matrix = np.asarray(maps["weights"][layer - 1][head - 1])
    names = [s.replace("\u0120", "·") for s in maps["tokens"]]
    n = len(names)
    assert matrix.shape == (n, n)
    size = 209
    step = size / n
    x0, y0 = 48, 44
    for i, name in enumerate(names):
        py = y0 + (n - 1 - i) * step
        px = x0 + i * step
        label(c, x0 - 5, py + step / 2 - 2.8, name, 8.2, TEXT, align="right")
        label(c, px + step / 2 + 2, y0 - 6, name, 8.2, TEXT, align="right", angle=53)
        for j in range(i + 1):
            value = matrix[i, j]
            cell_x = x0 + j * step
            c.setFillColor(shade(value))
            c.rect(cell_x, py, step, step, stroke=0, fill=1)
            if j == int(matrix[i].argmax()):
                label(
                    c,
                    cell_x + step / 2,
                    py + step / 2 - 2.1,
                    f"{value:.2f}",
                    6.55,
                    WHITE if value >= 0.48 else INK,
                    bold=True,
                    align="center",
                )
    for i in range(n + 1):
        v = i * step
        line(c, x0 + v, y0, x0 + v, y0 + size, WHITE, 0.55)
        line(c, x0, y0 + v, x0 + size, y0 + v, WHITE, 0.55)
    label(c, x0 + size / 2, 3, "键", 8.5, SOFT, align="center")
    label(c, 9, y0 + size / 2, "查询", 8.5, SOFT, align="center", angle=90)
    for k in range(160):
        c.setFillColor(shade(k / 159))
        c.rect(266, y0 + size * k / 160, 7.2, size / 160 + 0.15, stroke=0, fill=1)
    for v in [0, 0.25, 0.5, 0.75, 1]:
        label(c, 277, y0 + size * v - 2.5, f"{v:g}", 7.3, SOFT)
