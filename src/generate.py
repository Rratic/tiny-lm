"""Continue a prompt or inspect next-token probabilities with a trained TinyLM."""

import argparse
import math
from pathlib import Path

import torch

from .evaluate import load_checkpoint
from .model import default_device
from .paths import EOS, RunFiles


def load_run(weights, device="cpu"):
    model, tokenizer, _ = load_checkpoint(weights, device)
    return model, tokenizer


def prompt_ids(tokenizer, prompt):
    ids = tokenizer.encode(prompt).ids
    if not ids:
        raise ValueError("Enter a prompt with at least one token.")
    eos = tokenizer.token_to_id(EOS)
    if eos is not None and ids[0] != eos:
        ids.insert(0, eos)
    return ids


@torch.inference_mode()
def next_logits(model, ids):
    # Keep the full prompt for decoding, but slide the model's context window.
    window = ids[-model.cfg.context :]
    tokens = torch.tensor([window], dtype=torch.long, device=model.token_embedding.weight.device)
    return model(tokens, last_only=True)[0, -1]


def generate(model, tokenizer, prompt, *, max_new_tokens=128, temperature=0.8, generator=None):
    ids = prompt_ids(tokenizer, prompt)
    eos = tokenizer.token_to_id(EOS)
    for _ in range(max_new_tokens):
        logits = next_logits(model, ids)
        if temperature == 0:
            token = logits.argmax().item()
        else:
            scores, tokens = logits.topk(min(40, logits.numel()))
            probs = ((scores - scores[0]) / temperature).softmax(-1)
            index = torch.multinomial(probs, 1, generator=generator)
            token = tokens[index].item()
        if token == eos:
            break
        ids.append(token)
    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="English prompt. Omit to enter interactive mode.")
    parser.add_argument("--device", default=default_device(), help="Use CUDA when available, otherwise CPU")
    parser.add_argument(
        "--model", type=Path, default=RunFiles().weights,
        help="Trained checkpoint (default: model/tinystories.pt)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Stop after this many new tokens")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8). Use 0 for greedy decoding.",
    )
    parser.add_argument("--seed", type=int, help="Random seed for sampling")
    parser.add_argument("--next", type=int, metavar="N", help="Show the top N next-token probabilities")
    args = parser.parse_args()
    if args.prompt is not None and not args.prompt.strip():
        parser.error("The prompt cannot be empty.")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative.")

    torch.set_num_threads(4)
    try:
        model, tokenizer = load_run(args.model, args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.next is not None and not 1 <= args.next <= model.cfg.vocab:
        parser.error(f"--next must be between 1 and {model.cfg.vocab}.")
    rng = torch.Generator(device=args.device).manual_seed(args.seed) if args.seed is not None else None

    def respond(prompt):
        if args.next:
            probs = next_logits(model, prompt_ids(tokenizer, prompt)).softmax(-1)
            values, tokens = probs.topk(args.next)
            for prob, token in zip(values.tolist(), tokens.tolist(), strict=True):
                print(f"{prob:7.2%}  {tokenizer.decode([token], skip_special_tokens=False)!r}")
        else:
            result = generate(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                generator=rng,
            )
            print(result)

    if args.prompt is not None:
        respond(args.prompt)
        return
    print("Enter one English prompt per line. Press Enter on a blank line to exit.")
    try:
        while (prompt := input("> ")).strip():
            respond(prompt)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
