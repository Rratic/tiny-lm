"""Compare schedules, optimizers and positional encoding."""

import math

import numpy as np
from reportlab.lib.colors import HexColor

from src.metrics import moving_average

from .charts import INK, LINE, ORANGE, SOFT, TEAL, WHITE, label, line, trace

PURPLE = "#7053A2"
BLUE = "#24568A"
BAND = "#ECF5F5"
COLORS = (TEAL, ORANGE, PURPLE)
DASHES = ((), (4, 2), (1.5, 2))
WIDTH = 515
LOSSES = (("train", "训练交叉熵（最近 50 步）"), ("valid", "验证交叉熵（完整验证集）"))
TOKEN_AXIS = "累计训练词元数（百万）"


def rect(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, fill=1, stroke=0)


def curves(logs, summaries):
    data = []
    for rows, s in zip(logs, summaries, strict=True):
        tokens, counts, losses, lr = [
            np.array([float(r[k]) for r in rows]) for k in ("tokens", "count", "train_ce", "lr")
        ]
        ma = moving_average(counts, losses, s["window"])
        assert abs(ma[-1] - s["train_ma_last"]) < 1e-8 and len(ma) == 2644
        valid = [(r["tokens"], r["val_ce"]) for r in s["validation"]]
        assert valid[-1][0] == tokens[-1] and valid[-1][1] == s["final_validation_ce"]
        data.append(
            {"train": list(zip(tokens, ma)), "valid": valid, "lr": [(0, 0), *zip(tokens, lr * 1000)]}
        )
    return data


def dot(c, x, y, color, filled=False):
    c.setFillColor(HexColor(color if filled else WHITE))
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(1.05)
    c.circle(x, y, 2.6 if filled else 1.85, fill=1, stroke=1)


def key(c, x, y, i, name):
    line(c, x, y + 3, x + 16, y + 3, COLORS[i], 1.5, DASHES[i])
    label(c, x + 20, y, name, 8.35, INK)


def panel(
    c,
    x,
    y,
    w,
    h,
    title,
    series,
    yrange,
    ticks,
    *,
    points=False,
    shade_from=None,
    mark=None,
    colors=COLORS,
    formatter=lambda v: f"{v:g}",
):
    x0, x1, y0, y1 = x + 29, x + w - 6, y + 18, y + h - 22
    end = series[0][-1][0]
    lo, hi = yrange

    def px(t):
        return x0 + t / end * (x1 - x0)

    def py(v):
        return y0 + (v - lo) / (hi - lo) * (y1 - y0)

    label(c, x, y + h - 10, title, 9.4, INK, True)
    if shade_from is not None:
        start = px(shade_from)
        rect(c, start, y0, x1 - start, y1 - y0, BAND)
        line(c, start, y0, start, y1, "#85B9B9", 0.7, (2, 2))
    for t in ticks:
        line(c, x0, py(t), x1, py(t), SOFT if t == 0 else LINE, 0.55)
        label(c, x0 - 5, py(t) - 2.5, formatter(t), 7.5, SOFT, align="right")
    for tick in range(0, int(end) + 1, 500000):
        line(c, px(tick), y0, px(tick), y0 - 3, SOFT, 0.6)
        label(c, px(tick), y0 - 12, f"{tick / 1e6:g}", 7.5, SOFT, align="center")
    line(c, x0, y0, x1, y0, SOFT)
    line(c, x0, y0, x0, y1, SOFT)
    for i, values in enumerate(series):
        assert all(0 <= t <= end and lo <= v <= hi for t, v in values)
        coords = [(px(t), py(v)) for t, v in values]
        trace(c, coords, colors[i], 1.2 if points else 1.05, DASHES[i])
        if points:
            for a, b in coords:
                dot(c, a, b, colors[i])
    if mark:
        t, val = mark
        dot(c, px(t), py(val), BLUE, True)
        label(c, x + w - 1, y + h - 10, f"最大绝对差  {abs(val):.4f}", 8.1, BLUE, True, "right")


def loss_scale(data):
    all_ce = [v for row in data for kind in ("train", "valid") for t, v in row[kind]]
    low = math.floor(2 * (min(all_ce) - 0.07)) * 0.5
    high = math.ceil(2 * (max(all_ce) + 0.07)) * 0.5
    stride = max(1, math.ceil((high - low) / 6))
    return (low, high), range(math.ceil(low), math.floor(high) + 1, stride)


def schedule_chart(c, data):
    """Two loss plots plus learning rates and validation differences, 515 x 319."""
    wsd = data[1]["lr"]
    peak = max(lr for _, lr in wsd)
    decay_start = max(t for t, lr in wsd if lr == peak)
    key(c, 0, 304, 0, "预热后余弦衰减")
    key(c, 120, 304, 1, "预热、稳定、衰减")
    rect(c, 316, 303, 14, 8, BAND)
    label(c, 335, 304, "浅色区为三阶段调度的衰减段（最后 20%）", 8.1, SOFT)
    scale, ticks = loss_scale(data)
    for i, (field, title) in enumerate(LOSSES):
        panel(
            c,
            i * 266,
            158,
            249,
            137,
            title,
            [s[field] for s in data],
            scale,
            ticks,
            points=i == 1,
            shade_from=decay_start,
        )
    panel(
        c,
        0,
        17,
        249,
        133,
        "学习率（单位为 0.001）",
        [s["lr"] for s in data],
        (0, 1.08),
        [0, 0.25, 0.5, 0.75, 1],
        shade_from=decay_start,
    )
    diff = [(b[0], b[1] - a[1]) for a, b in zip(data[0]["valid"], data[1]["valid"], strict=True)]
    top = max(diff, key=lambda r: abs(r[1]))
    step = next(
        t
        for t in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
        if (max(v for _, v in diff) - min(v for _, v in diff)) <= 5 * t
    )
    low = math.floor(min(v for _, v in diff) / step)
    high = math.ceil(max(v for _, v in diff) / step)
    panel(
        c,
        266,
        17,
        249,
        133,
        "验证交叉熵差值（三阶段减余弦）",
        [diff],
        ((low - 0.24) * step, (high + 0.24) * step),
        [k * step for k in range(low, high + 1)],
        points=True,
        shade_from=decay_start,
        mark=top,
        colors=[BLUE],
    )
    label(c, WIDTH / 2, 1, TOKEN_AXIS, 8.7, SOFT, align="center")


def optimizer_chart(c, data, summaries):
    """Use common axes for the six training and six validation curves, 515 x 331."""
    scale, ticks = loss_scale(data)
    for j, name in enumerate(("自适应矩估计（解耦权重衰减）", "随机梯度下降（动量 0.9）")):
        x = j * 266
        label(c, x, 320, name, 10.6, INK, True)
        label(c, x, 303, "峰值学习率", 8.1, SOFT)
        for k in range(3):
            key(c, x + 52 + k * 68, 303, k, f"{summaries[j * 3 + k]['peak_lr']:g}")
        for i, (field, title) in enumerate(LOSSES):
            panel(
                c,
                x,
                157 - 140 * i,
                249,
                134,
                title,
                [s[field] for s in data[3 * j : 3 * j + 3]],
                scale,
                ticks,
                points=i == 1,
            )
    label(c, WIDTH / 2, 1, TOKEN_AXIS, 8.7, SOFT, align="center")


def rope_chart(c, data):
    """Top row compares levels. Bottom row magnifies the paired CE differences."""
    key(c, 0, 302, 0, "启用旋转位置编码")
    key(c, 120, 302, 1, "关闭旋转位置编码")
    scale, ticks = loss_scale(data)
    for i, (field, title) in enumerate(LOSSES):
        panel(c, i * 266, 158, 249, 135, title, [s[field] for s in data], scale, ticks, points=i == 1)
    series = []
    for field in ("train", "valid"):
        a, b = [dict(s[field]) for s in data]
        series.append([(t, b[t] - a[t]) for t, _ in data[0]["valid"] if t in a])
    vals = [v for line_data in series for _, v in line_data]
    stride = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1) if max(vals) - min(vals) <= 6 * s)
    lo, hi = math.floor(min(0, min(vals)) / stride), math.ceil(max(0, max(vals)) / stride)
    panel(
        c,
        0,
        17,
        515,
        132,
        "各检查点的交叉熵差值（关闭组 − 启用组）",
        series,
        ((lo - 0.2) * stride, (hi + 0.2) * stride),
        [j * stride for j in range(lo, hi + 1)],
        points=True,
        colors=[BLUE, PURPLE],
    )
    for i, (name, color) in enumerate([("训练", BLUE), ("验证", PURPLE)]):
        x = 405 + i * 60
        line(c, x, 142, x + 16, 142, color, 1.4, DASHES[i])
        label(c, x + 20, 139, name, 8.35, INK)
    label(c, WIDTH / 2, 1, TOKEN_AXIS, 8.7, SOFT, align="center")
