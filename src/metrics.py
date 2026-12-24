"""Read training logs and calculate target-weighted cross entropy."""

import csv
import math

import numpy as np

from .optim import rate

WINDOW = 50


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def moving_average(counts, losses, window=WINDOW):
    """Weight each target equally, including the final partial sequence."""
    seen = np.r_[0, np.cumsum(counts)]
    nll = np.r_[0.0, np.cumsum(losses * counts)]
    left = np.maximum(0, np.arange(1, len(counts) + 1) - window)
    return (nll[1:] - nll[left]) / (seen[1:] - seen[left])


def read_metrics(rows, check_rows, info):
    total = info["updates"]
    assert len(rows) == total
    assert [int(r["step"]) for r in rows] == list(range(1, total + 1))
    assert [int(r["step"]) for r in check_rows] == info["validation_steps"]
    counts = np.array([int(r["count"]) for r in rows])
    tokens = np.array([int(r["tokens"]) for r in rows])
    assert np.array_equal(counts.cumsum(), tokens)
    assert tokens[-1] == info["data"]["train"]["targets"]
    assert all(
        float(r["lr"]) == rate(i, total, info.get("schedule", "cosine"), info["peak_lr"])
        for i, r in enumerate(rows, 1)
    )
    # A trailing mean weights each valid target equally, including the partial window.
    batch_ce = np.array([float(r["train_ce"]) for r in rows])
    assert np.isfinite(batch_ce).all()
    moving = moving_average(counts, batch_ce)
    seen = np.r_[0, tokens]
    checks = []
    for r in check_rows:
        step = int(r["step"])
        assert int(r["tokens"]) == seen[step] and math.isfinite(float(r["val_ce"]))
        checks.append(
            {
                "step": step,
                "tokens": int(seen[step]),
                "val_ce": float(r["val_ce"]),
                "train_ma": float(moving[step - 1]) if step else None,
            }
        )
    return {
        "window": WINDOW,
        "validation": checks,
        "epoch_online_ce": float(np.average(batch_ce, weights=counts)),
        "train_ma_last": float(moving[-1]),
        "clipped_steps": sum(float(r["grad_norm"]) > info["clip_norm"] for r in rows),
    }
