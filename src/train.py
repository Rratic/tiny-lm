"""Train TinyLM on a shuffled pass through the prepared TinyStories tokens."""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from .data import IGNORE, load_data
from .evaluate import evaluate
from .model import Config, TinyLM, default_device
from .optim import BETAS, CLIP, DECAY, PEAK, rate
from .paths import CACHE, NAME, RunFiles


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def log_row(path, **row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def truncate_log(path, step):
    if not path.is_file():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = lines[:1] + [s for s in lines[1:] if int(s.split(",")[0]) <= step]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train(
    files,
    *,
    device,
    threads=4,
    batch_size=4,
    seed=42,
    peak_lr=PEAK,
    resume=False,
    stop_after=None,
    eval_every=500,
    cache=CACHE,
):
    if min(threads, batch_size, eval_every) < 1 or not 0 < peak_lr < math.inf:
        raise ValueError("Threads, batch size, evaluation interval and learning rate must be positive.")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    cfg = Config()
    info, tokenizer, training, valid = load_data(cache)
    order = np.random.default_rng(seed).permutation(len(training))
    total = math.ceil(len(training) / batch_size)
    end = min(stop_after, total) if stop_after is not None else total
    if end < 1:
        raise ValueError("--stop-after must be positive.")
    model = TinyLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=BETAS, weight_decay=DECAY)
    run = {
        "model": asdict(cfg), "params": sum(p.numel() for p in model.parameters()),
        "seed": seed, "batch_size": batch_size, "updates": total, "peak_lr": peak_lr,
        "optimizer": "AdamW", "betas": list(BETAS), "decay": DECAY, "clip_norm": CLIP,
        "schedule": "wsd", "data": info,
    }
    files.weights.parent.mkdir(parents=True, exist_ok=True)
    files.config.parent.mkdir(parents=True, exist_ok=True)
    start, seen, best = 0, 0, math.inf
    if resume:
        state = torch.load(files.resume, map_location="cpu", weights_only=True)
        if state["run"] != run:
            raise ValueError("Resume requires the original dataset and training configuration.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, seen, best = state["step"], state["tokens"], state["best_ce"]
        del state
        if start >= end:
            raise ValueError(f"Already at step {start}. Increase or omit --stop-after.")
        for path in (files.train, files.validation):
            truncate_log(path, start)
    else:
        if any(p.exists() for p in (files.weights, files.resume, files.config, files.train, files.validation)):
            raise FileExistsError("Run already exists. Use --resume or choose another --name.")
        with files.config.open("x", encoding="utf-8") as fp:
            json.dump(run, fp, indent=2)

    target = next(model.parameters()).device
    hardware = f"{target} ({torch.cuda.get_device_name(target)})" if target.type == "cuda" else str(target)
    print(f"{hardware}, {run['params']:,} parameters, {start:,} -> {end:,} of {total:,} steps", flush=True)
    begin = time.perf_counter()
    first_tokens = seen

    def checkpoint(step):
        save_atomic({
            "run": run, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "step": step, "tokens": seen, "best_ce": best,
        }, files.resume)

    def validate(step):
        nonlocal best
        ce = evaluate(model, valid, device, batch_size)
        if not math.isfinite(ce):
            raise ValueError("Non-finite validation loss.")
        log_row(files.validation, step=step, tokens=seen, val_ce=ce, ppl=math.exp(ce))
        if step > 0 and ce < best:
            save_atomic({
                "model": model.state_dict(), "config": asdict(cfg), "step": step, "tokens": seen,
                "tokenizer": tokenizer, "tokenizer_sha256": info["tokenizer_sha256"], "val_ce": ce,
            }, files.weights)
            best = ce
        print(f"step {step:,} | validation CE {ce:.4f} | perplexity {math.exp(ce):.2f}", flush=True)

    if not resume:
        checkpoint(0)
        validate(0)
    model.train()
    for step in range(start + 1, end + 1):
        indices = order[(step - 1) * batch_size : step * batch_size]
        x, y, count = training.batch(indices, device)
        lr = rate(step, total, peak_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
        optimizer.step()
        seen += count
        ce = loss.item()
        log_row(files.train, step=step, tokens=seen, lr=lr, train_ce=ce, grad_norm=norm.item())
        del logits, loss
        validate_now = step == end or step == 100 or step % eval_every == 0
        if step in (1, 10) or step % 50 == 0 or validate_now:
            speed = (seen - first_tokens) / (time.perf_counter() - begin)
            print(f"step {step:,}/{total:,} | {seen:,} tokens | train CE {ce:.4f} | "
                  f"lr {lr:.6f} | {speed:,.0f} tokens/s", flush=True)
        if validate_now:
            validate(step)
        if validate_now or step % 250 == 0:
            checkpoint(step)

    if end == total:
        if seen != info["train"]["targets"]:
            raise RuntimeError("The training pass did not cover every target.")
        files.resume.unlink(missing_ok=True)
        print("Training complete.", flush=True)
    else:
        print(f"Paused at step {end:,}. Continue with --resume.", flush=True)
    print(f"Best validation CE {best:.4f} | {files.weights}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=NAME, help="File prefix in model/ and results/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=default_device(), help="Use CUDA when available, otherwise CPU")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--peak-lr", type=float, default=PEAK)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute step without changing the schedule")
    parser.add_argument("--resume", action="store_true")
    options = vars(parser.parse_args())
    try:
        files = RunFiles(options.pop("name"))
        train(files, **options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
