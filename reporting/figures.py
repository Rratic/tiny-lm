"""Reproduce all six figures from the experiment logs and baseline attention weights."""

import argparse
import json
from functools import partial
from pathlib import Path

from src.compare import load_runs
from src.experiments import ALL, BASE, GROUPS
from src.paths import FIGURES, RESULTS

from . import architecture
from .charts import attention_chart, loss_chart, new_canvas, save_png
from .comparisons import curves, optimizer_chart, rope_chart, schedule_chart

COMPARISONS = {
    "3": ("part3_schedules", 319, schedule_chart),
    "4": ("part4_optimizers", 331, optimizer_chart),
    "5": ("part5_rope", 317, rope_chart),
}


def export(path, size, render, margin=12):
    w, h = size
    canvas = new_canvas((w + 2 * margin, h + 20))
    canvas.translate(margin, 10)
    render(canvas)
    save_png(canvas, path)


def draw(results, analysis, folder):
    stats, logs = load_runs(results, ALL)
    attention = analysis / "attention.json"
    if not attention.is_file():
        raise FileNotFoundError("Run src.compare --verify on trained models to extract attention.")
    maps = json.loads(attention.read_text(encoding="utf-8"))

    architecture.draw(folder)
    export(folder / "loss.png", (516, 213), lambda c: loss_chart(c, logs[BASE], stats[BASE]))
    export(folder / "attention.png", (300, 260), lambda c: attention_chart(c, maps, 1, 3))
    for part, (name, height, chart) in COMPARISONS.items():
        group = GROUPS[part]
        summary = [stats[exp] for exp in group]
        series = curves([logs[exp] for exp in group], summary)
        render = partial(chart, data=series)
        if chart is optimizer_chart:
            render = partial(render, summaries=summary)
        export(folder / f"{name}.png", (515, height), render, margin=18)
    print("Figures saved to", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS, help="Directory of experiment logs")
    parser.add_argument("--analysis", type=Path, help="Override the directory containing attention.json")
    parser.add_argument("--output", type=Path, default=FIGURES, help="PNG output directory")
    args = parser.parse_args()
    draw(args.root, args.analysis or args.root, args.output)
