"""Build next-token input/target windows from the verified BPE cache."""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from .paths import CACHE

BATCH = 4
IGNORE = -100


def make_windows(ids, context=256):
    """One label per adjacent pair. Windows share a boundary token, not labels."""
    ids = torch.as_tensor(ids, dtype=torch.long)
    if ids.ndim != 1 or len(ids) < 2:
        raise ValueError("Need at least two tokens")
    pad = (1 - len(ids)) % context
    inputs = F.pad(ids[:-1], (0, pad), value=0).view(-1, context)
    targets = F.pad(ids[1:], (0, pad), value=IGNORE).view(-1, context)
    return inputs, targets


def load_split(split, data_info, context):
    ids = np.load(CACHE / f"{split}.npy")
    if hashlib.sha256(ids.tobytes()).hexdigest() != data_info[split]["sha256"]:
        raise ValueError(f"{split} does not match the recorded data. Check the BPE cache.")
    return make_windows(ids, context)


def window_order(size, seed):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed))
