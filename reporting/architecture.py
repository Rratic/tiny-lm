"""Draw the two-layer decoder and a single causal attention head."""

import math

from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

from src.paths import FIGURES

from .charts import new_canvas, save_png

W, H = 970, 738
INK, GRAY, EDGE = "#172E43", "#465D6D", "#304A5C"
BLUE, GOLD, GREEN = "#D6E9FB", "#FDE6BC", "#DCF0D6"
ROSE, VIOLET, MINT = "#FAD5D3", "#E6DEF6", "#C9EDE9"
BG, BORDER, TIE = "#F6F8FA", "#9EAFBD", "#A74F61"


class Drawing:
    """Draw with an upper-left origin."""

    def __init__(self):
        self.c = new_canvas((W, H))

    def label(self, x, y, s, size=17, bold=False, color=INK, angle=0):
        c = self.c
        c.saveState()
        c.setFillColor(HexColor(color))
        c.setFont("Bold" if bold else "Regular", size)
        c.translate(x, H - y)
        c.rotate(-angle)
        c.drawCentredString(0, -size * 0.34, s)
        c.restoreState()

    def box(self, x, y, w, h, fill, title="", size=17, edge=EDGE, r=8, bold=False):
        c = self.c
        c.setFillColor(HexColor(fill))
        c.setStrokeColor(HexColor(edge))
        c.setLineWidth(1.65)
        c.roundRect(x - w / 2, H - y - h / 2, w, h, r, stroke=1, fill=1)
        if title:
            if stringWidth(title, "Bold" if bold else "Regular", size) >= w - 11:
                raise ValueError("The diagram label is too wide for its box.")
            self.label(x, y, title, size, bold)

    def wire(self, *pts, arrow=True, dash=False, color=INK, width=1.9):
        c = self.c
        c.saveState()
        c.setLineJoin(1)
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        if dash:
            c.setDash([6, 5])
        p = c.beginPath()
        p.moveTo(pts[0][0], H - pts[0][1])
        for x, y in pts[1:]:
            p.lineTo(x, H - y)
        c.drawPath(p)
        c.restoreState()
        if arrow:
            x, y = pts[-1]
            dx, dy = x - pts[-2][0], y - pts[-2][1]
            a, b = dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)
            pts = [
                (x, y),
                (x - 10 * a - 4.3 * b, y - 10 * b + 4.3 * a),
                (x - 10 * a + 4.3 * b, y - 10 * b - 4.3 * a),
            ]
            p = c.beginPath()
            p.moveTo(x, H - y)
            for x, y in pts[1:]:
                p.lineTo(x, H - y)
            p.close()
            c.setFillColor(HexColor(color))
            c.drawPath(p, fill=1, stroke=0)

    def up(self, x, start, end):
        self.wire((x, start), (x, end))

    def dot(self, x, y):
        self.box(x, y, 4, 4, INK, edge=INK, r=2)

    def plus(self, x, y):
        self.box(x, y, 32, 32, "#FFFFFF", r=16)
        self.wire((x - 8, y), (x + 8, y), arrow=False)
        self.wire((x, y - 8), (x, y + 8), arrow=False)


def draw(folder=FIGURES):
    folder.mkdir(exist_ok=True, parents=True)
    d = Drawing()
    d.label(242, 22, "（甲）解码器结构", 21, True)
    d.label(730, 22, "（乙）因果自注意力", 21, True)
    d.wire((476, 10), (476, 728), arrow=False, color="#D3DCE3", width=1.2)
    d.box(250, 375, 370, 460, BG, edge=BORDER, r=18)
    d.label(407, 168, "2×", 23, True)
    d.label(233, 716, "输入词元编号（B × T）", 17, True)
    d.box(233, 658, 276, 46, ROSE, "词嵌入矩阵 E", 18, bold=True)
    d.up(233, 699, 681)
    d.up(233, 635, 543)
    d.label(314, 620, "B × T × 256", 15, False, GRAY)
    d.box(233, 523, 191, 40, GREEN, "均方根归一化", 18)
    d.up(233, 503, 480)
    d.box(233, 451, 272, 58, GOLD)
    d.label(233, 440, "因果自注意力", 18, True)
    d.label(233, 463, "4 个头，每头 64 维（见乙图）", 16)
    d.up(233, 422, 399)
    d.plus(233, 383)
    d.wire((233, 571), (399, 571), (399, 383), (249, 383))
    d.dot(233, 571)
    d.label(417, 479, "残差连接", 15, color=GRAY, angle=-90)
    d.up(233, 367, 328)
    d.box(233, 308, 191, 40, GREEN, "均方根归一化", 18)
    d.up(233, 288, 265)
    d.box(233, 236, 272, 58, BLUE)
    d.label(233, 225, "前馈网络（高斯误差线性单元）", 17, True)
    for x, size in [(159, "256"), (233, "1024"), (307, "256")]:
        d.label(x, 248, size, 16)
    for x in (179, 259):
        d.wire((x, 248), (x + 28, 248), width=1.5)
    d.up(233, 207, 194)
    d.plus(233, 178)
    d.wire((233, 347), (383, 347), (383, 178), (249, 178))
    d.dot(233, 347)
    d.label(404, 263, "残差连接", 15, color=GRAY, angle=-90)
    d.up(233, 162, 123)
    d.box(233, 100, 276, 46, ROSE, "词表投影（用 E 的转置）", 18, bold=True)
    d.up(233, 77, 61)
    d.label(233, 48, "词表得分（B × T × 8192）", 17, True)
    d.wire((95, 658), (33, 658), (33, 100), (95, 100), arrow=False, color=TIE, dash=True)
    d.label(17, 378, "共享权重（8192 × 256）", 16, True, TIE, -90)
    # One head is expanded. Q, K and V are views of a single fused projection.
    d.box(727, 375, 427, 430, BG, edge=BORDER, r=18)
    d.label(905, 184, "4×", 23, True)
    d.label(726, 716, "均方根归一化的输出（B × T × 256）", 17, True)
    d.up(726, 699, 681)
    d.box(726, 658, 340, 46, BLUE, "查询、键、值联合投影（256 → 768）", 17, bold=True)
    for x, name in [(588, "查询 Q"), (719, "键 K"), (867, "值 V")]:
        d.up(x, 635, 557)
        d.box(x, 537, 107, 40, GOLD, name, 17, bold=True)
    d.label(793, 611, "拆分为 4 个头", 15, color=GRAY)
    for x in (588, 719):
        d.up(x, 517, 490)
        d.box(x, 470, 107, 40, VIOLET, "旋转位置编码", 15, bold=True)
        d.up(x, 450, 420)
    d.box(654, 400, 239, 40, GOLD, "查询与键的点积 ÷ 8", 17)
    d.up(654, 380, 354)
    d.box(654, 334, 239, 40, VIOLET, "施加因果掩码", 17)
    d.up(654, 314, 288)
    d.box(654, 268, 239, 40, MINT, "在各键位置上做指数归一化", 17)
    d.up(654, 248, 222)
    d.box(715, 202, 285, 40, GOLD, "对值向量加权求和", 17, bold=True)
    d.wire((867, 517), (867, 232), (824, 232), (824, 222))
    d.label(890, 375, "值向量不旋转", 16, color=GRAY, angle=-90)
    d.up(715, 182, 146)
    d.box(715, 127, 317, 38, MINT, "拼接各头的输出（4 × 64）", 17)
    d.up(715, 108, 89)
    d.box(715, 69, 317, 40, BLUE, "输出投影（256 → 256）", 17, bold=True)
    save_png(d.c, folder / "architecture.png", scale=3)


if __name__ == "__main__":
    draw()
