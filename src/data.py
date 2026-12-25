"""Memory-mapped token streams with one target for every adjacent pair."""

import hashlib
import json

import numpy as np
import torch

from .model import Config
from .paths import CACHE

IGNORE = -100


class Windows:
    def __init__(self, ids, context):
        if ids.ndim != 1 or len(ids) < 2 or context < 1:
            raise ValueError("Expected a token stream and a positive context length.")
        self.ids = ids
        self.context = context

    def __len__(self):
        return (len(self.ids) - 2) // self.context + 1

    def batch(self, indices, device):
        # Read just the requested windows. The last window can be shorter than context.
        positions = np.asarray(indices)[:, None] * self.context + np.arange(self.context + 1)
        valid = positions[:, 1:] < len(self.ids)
        tokens = self.ids.take(positions, mode="clip").astype(np.int64)
        labels = np.where(valid, tokens[:, 1:], IGNORE)
        x = torch.from_numpy(tokens[:, :-1]).to(device)
        y = torch.from_numpy(labels).to(device)
        return x, y, int(valid.sum())


def load_split(split, info, context, cache=CACHE):
    ids = np.load(cache / f"{split}.npy", mmap_mode="r")
    expected = info[split]
    if len(ids) != expected["targets"] + 1 or hashlib.sha256(ids).hexdigest() != expected["sha256"]:
        raise ValueError(f"Corrupt {split} cache. Run python -m src.prepare again.")
    return Windows(ids, context)


def load_data(cache=CACHE):
    path = cache / "stats.json"
    if not path.is_file():
        raise FileNotFoundError("Missing TinyStories cache. Run python -m src.prepare first.")
    info = json.loads(path.read_text(encoding="utf-8"))
    tokenizer = (cache / "tokenizer.json").read_bytes()
    if info["vocab"] != Config.vocab or hashlib.sha256(tokenizer).hexdigest() != info["tokenizer_sha256"]:
        raise ValueError("The cached tokenizer does not match the dataset.")
    train = load_split("train", info, Config.context, cache)
    valid = load_split("validation", info, Config.context, cache)
    return info, tokenizer, train, valid
