"""Warm up, hold the learning rate steady, then finish with cosine decay."""

import math

PEAK = 0.001
CLIP = 1.0
DECAY = 0.1
BETAS = (0.9, 0.95)


def rate(step, total, peak=PEAK):
    if not 0 < step <= total or not 0 < peak < math.inf:
        raise ValueError("Invalid step or learning rate.")
    warm = max(1, min(200, round(0.05 * total)))
    hold = max(warm, min(total - 1, round(0.8 * total)))
    if step <= warm:
        return peak * step / warm
    if step <= hold:
        return peak
    progress = (step - hold) / (total - hold)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))
