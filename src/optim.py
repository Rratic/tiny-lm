"""Learning-rate schedules and optimizer updates shared by all runs."""

import math

import torch

PEAK = 1e-3
CLIP = 1.0
DECAY = 0.1
MOMENTUM = 0.9
BETAS = (0.9, 0.95)
EPS = 1e-8


def boundaries(total, schedule):
    """Return the last warmup and last pre-decay update numbers."""
    if total < 2 or schedule not in ("cosine", "wsd"):
        raise ValueError("Expected at least two steps and a known schedule")
    warm = max(1, round(0.05 * total))
    return warm, warm if schedule == "cosine" else min(total - 1, round(0.80 * total))


def rate(step, total, schedule="cosine", peak=PEAK):
    warm, hold = boundaries(total, schedule)
    if not (0 <= step <= total and 0 < peak < math.inf):
        raise ValueError("Invalid step or peak learning rate")
    if step <= warm:
        return peak * step / warm
    if step <= hold:
        return peak
    return peak * 0.5 * (1 + math.cos(math.pi * (step - hold) / (total - hold)))


def make_optimizer(params, name, peak):
    if not 0 < peak < math.inf:
        raise ValueError("Invalid peak learning rate")
    if name == "adamw":
        return torch.optim.AdamW(params, lr=peak, betas=BETAS, eps=EPS, weight_decay=DECAY)
    if name == "sgd":
        # Coupled L2 would also enter the momentum buffer. Apply decay in update().
        return torch.optim.SGD(params, lr=peak, momentum=MOMENTUM, weight_decay=0.0)
    raise ValueError(name)


@torch.no_grad()
def update(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr
        if isinstance(optimizer, torch.optim.SGD):
            for param in group["params"]:
                if param.requires_grad:
                    param.mul_(1 - lr * DECAY)
    optimizer.step()
