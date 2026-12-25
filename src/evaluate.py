"""Evaluate a checkpoint on the prepared TinyStories validation split."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .data import IGNORE, load_split
from .model import Config, TinyLM, default_device
from .paths import CACHE, RunFiles


@torch.inference_mode()
def evaluate(model, data, device, batch_size):
    was_training = model.training
    model.eval()
    nll, total = 0.0, 0
    for i in range(0, len(data), batch_size):
        indices = range(i, min(len(data), i + batch_size))
        x, y, count = data.batch(indices, device)
        logits = model(x)
        nll += F.cross_entropy(
            logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum"
        ).item()
        total += count
    model.train(was_training)
    return nll / total


def load_checkpoint(weights, device="cpu"):
    """New checkpoints carry their own tokenizer. Older weights use the adjacent JSON."""
    if not weights.is_file():
        raise FileNotFoundError(f"No model at {weights}. Run python -m src.train or specify --model.")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if "config" not in state or "tokenizer_sha256" not in state:
        raise ValueError(f"{weights} is not a model checkpoint.")
    data = state.get("tokenizer")
    if data is None:
        data = (weights.parent / "tokenizer.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != state["tokenizer_sha256"]:
        raise ValueError(f"The tokenizer does not match {weights}.")
    tok = Tokenizer.from_buffer(data)
    cfg = Config(**{"final_norm": False, **state["config"]})
    if tok.get_vocab_size() != cfg.vocab:
        raise ValueError("The model and tokenizer vocabulary sizes differ.")
    model = TinyLM(cfg)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), tok, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=RunFiles().weights)
    parser.add_argument("--device", default=default_device(), help="Use CUDA when available, otherwise CPU")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, _, state = load_checkpoint(args.model, args.device)
    info = json.loads((CACHE / "stats.json").read_text(encoding="utf-8"))
    if state["tokenizer_sha256"] != info["tokenizer_sha256"]:
        parser.error("The validation cache and model use different tokenizers.")
    valid = load_split("validation", info, model.cfg.context)
    ce = evaluate(model, valid, args.device, 4)
    print(f"Step {state['step']:,} | validation CE {ce:.6f} | perplexity {math.exp(ce):.2f}")


if __name__ == "__main__":
    main()
