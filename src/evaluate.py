"""Validation, final checkpoint loading and attention inspection."""

import torch
import torch.nn.functional as F

from .data import BATCH, IGNORE, load_split
from .model import Config, TinyLM

SENTENCE = "A boy saw a dog and the dog saw the boy."


@torch.inference_mode()
def evaluate(model, data, device):
    was_training = model.training
    model.eval()
    x, y = data
    nll = 0.0
    for i in range(0, len(x), BATCH):
        xb, yb = x[i : i + BATCH].to(device), y[i : i + BATCH].to(device)
        logits = model(xb)
        nll += F.cross_entropy(
            logits.flatten(0, 1), yb.flatten(), ignore_index=IGNORE, reduction="sum"
        ).item()
    model.train(was_training)
    return nll / (y != IGNORE).sum().item()


def evaluate_split(model, split, info, device):
    data = load_split(split, info["data"], model.cfg.context)
    return evaluate(model, data, device)


def load_checkpoint(weights, device, *, tokenizer_sha256, info=None):
    """Load a model independently of training logs, optionally cross-checking a run."""
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if "config" not in state or "tokenizer_sha256" not in state:
        raise ValueError(f"{weights} is not a final model checkpoint.")
    if state["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError(f"The tokenizer does not match {weights}.")
    assert (
        state["model"]["token_embedding.weight"].data_ptr()
        == state["model"]["lm_head.weight"].data_ptr()
    )
    model = TinyLM(Config(**state["config"]))
    model.load_state_dict(state["model"], strict=True)
    if info is not None:
        assert state["step"] == info["updates"] and state["tokens"] == info["data"]["train"]["targets"]
        assert model.cfg == Config(**info["model"])
        assert tokenizer_sha256 == info["tokenizer_sha256"]
        assert sum(p.numel() for p in model.parameters()) == info["params"]
    return model.to(device).eval()


@torch.inference_mode()
def extract_maps(model, tokenizer, device):
    encoding = tokenizer.encode(SENTENCE)
    ids = torch.tensor([encoding.ids], device=device)
    logits, maps = model(ids, return_weights=True)
    ordinary = model(ids)
    torch.testing.assert_close(ordinary, logits, atol=2e-4, rtol=2e-4)
    stack = torch.stack(maps)[:, 0]
    torch.testing.assert_close(stack.sum(-1), torch.ones_like(stack[..., 0]))
    assert stack.triu(1).count_nonzero().item() == 0
    assert tokenizer.decode(encoding.ids) == SENTENCE
    return {
        "sentence": SENTENCE,
        "tokens": encoding.tokens,
        "ids": encoding.ids,
        "weights": stack.cpu().tolist(),
    }
