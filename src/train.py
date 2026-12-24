"""Train this model for one pass over adjacent token pairs and evaluate on the full validation set."""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import BATCH, IGNORE, load_split, window_order
from .evaluate import evaluate
from .model import Config, TinyLM
from .optim import (
    BETAS,
    CLIP,
    DECAY,
    EPS,
    MOMENTUM,
    PEAK,
    boundaries,
    make_optimizer,
    rate,
    update,
)
from .paths import CACHE, RESULTS, RunFiles


def validation_steps(total):
    return sorted({round(total * p / 100) for p in [0, 5, *range(10, 101, 10)]})


def training_settings(total, seed, optimizer, peak, schedule, rope):
    """Fields shared by new runs and the checks for completed experiments."""
    warm, hold = boundaries(total, schedule)
    options = (
        {"betas": list(BETAS), "eps": EPS}
        if optimizer == "AdamW"
        else {"momentum": MOMENTUM, "decoupled": True}
    )
    return {
        "model": asdict(Config(rope=rope)),
        "seed": seed,
        "updates": total,
        "batch": BATCH,
        "epochs": 1,
        "peak_lr": peak,
        "warmup_steps": warm,
        "clip_norm": CLIP,
        "validation_steps": validation_steps(total),
        "optimizer": optimizer,
        "decay": DECAY,
        "schedule": schedule,
        "decay_after": hold,
        **options,
    }


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def log_row(path, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def truncate_log(path, step):
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    keep = [lines[0]] + [line for line in lines[1:] if int(line.split(",")[0]) <= step]
    path.write_text("\n".join(keep) + "\n", encoding="utf-8")


def train(
    out,
    *,
    model_dir=None,
    seed=42,
    device="cpu",
    threads=4,
    schedule="cosine",
    optimizer_name="adamw",
    peak_lr=PEAK,
    resume=False,
    no_rope=False,
):
    device = torch.device(device)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    cfg = Config(rope=not no_rope)
    data_info = json.loads((CACHE / "stats.json").read_text(encoding="utf-8"))
    x, y = load_split("train", data_info, cfg.context)
    valid = load_split("validation", data_info, cfg.context)
    assert len(x) % BATCH == 0, "Expected a whole number of batches for this WikiText-2 cache."
    total = len(x) // BATCH
    order = window_order(len(x), seed)
    model = TinyLM(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert model.lm_head.weight is model.token_embedding.weight and param_count == 3675648
    optimizer = make_optimizer(model.parameters(), optimizer_name, peak_lr)
    run = training_settings(total, seed, type(optimizer).__name__, peak_lr, schedule, cfg.rope)
    run.update(
        device=str(device),
        threads=threads,
        python=platform.python_version(),
        torch=str(torch.__version__),
        params=param_count,
        data=data_info,
        tokenizer_sha256=hashlib.sha256((CACHE / "tokenizer.json").read_bytes()).hexdigest(),
        order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
    )
    checks = run["validation_steps"]
    files = RunFiles(out, model_dir)
    files.results.mkdir(parents=True, exist_ok=True)
    files.weights.parent.mkdir(parents=True, exist_ok=True)
    if files.weights.exists():
        raise FileExistsError(f"{files.weights} already exists. Choose a different --out prefix.")
    if files.tokenizer.exists():
        if hashlib.sha256(files.tokenizer.read_bytes()).hexdigest() != run["tokenizer_sha256"]:
            raise ValueError("The model directory contains a different tokenizer. Use --model-dir.")
    else:
        shutil.copyfile(CACHE / "tokenizer.json", files.tokenizer)
    # Keep completed logs available while rebuilding a missing model.
    pending = RunFiles(out.with_name(out.name + ".partial"), model_dir)
    config_path, train_csv, valid_csv = pending.logs
    ckpt = files.resume
    start, seen = 0, 0
    if resume:
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        saved["model"].setdefault("rope", True)
        saved.setdefault("schedule", "cosine")
        saved.setdefault("decay_after", run["warmup_steps"])
        saved.setdefault("order_sha256", run["order_sha256"])
        if saved != run:
            raise ValueError("Resume requires the same configuration and data")
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, seen = state["step"], state["tokens"]
        del state
        for path in (train_csv, valid_csv):
            truncate_log(path, start)
    else:
        if ckpt.exists() or any(path.exists() for path in pending.logs):
            raise FileExistsError("Use --resume or a new --out prefix")
        with config_path.open("x", encoding="utf-8") as fp:
            json.dump(run, fp, indent=2)
    print(f"{device}, {param_count:,} parameters, {total} steps, {len(x)} sequences", flush=True)
    begin = time.perf_counter()

    def validate(step, tokens):
        ce = evaluate(model, valid, device)
        if not math.isfinite(ce):
            raise ValueError("Non-finite validation CE")
        log_row(valid_csv, {"step": step, "tokens": tokens, "val_ce": ce})
        save_atomic(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "tokens": tokens,
            },
            ckpt,
        )
        print(f"step {step} validation CE {ce:.5f}", flush=True)

    if not resume:
        validate(0, 0)
    model.train()
    for step in range(start + 1, total + 1):
        indices = order[(step - 1) * BATCH : step * BATCH]
        xb, yb = x[indices].to(device), y[indices].to(device)
        count = int((yb != IGNORE).sum())
        lr = rate(step, total, schedule, peak_lr)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten(), ignore_index=IGNORE)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
        update(optimizer, lr)
        seen += count
        log_row(
            train_csv,
            {
                "step": step,
                "tokens": seen,
                "count": count,
                "lr": lr,
                "train_ce": loss.item(),
                "grad_norm": norm.item(),
            },
        )
        del logits, loss
        if step in checks:
            validate(step, seen)
        if step in (1, 10) or step % 50 == 0 or step in checks:
            print(
                f"step {step}/{total}  tokens={seen:,}  lr={lr:.7f}  "
                f"elapsed={time.perf_counter() - begin:.1f}s",
                flush=True,
            )
    assert seen == data_info["train"]["targets"]
    # Keep the previous logs and the resume checkpoint intact until serialization succeeds.
    tmp = files.weights.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "step": total,
            "tokens": seen,
            "tokenizer_sha256": run["tokenizer_sha256"],
        },
        tmp,
    )
    for source, dest in zip(pending.logs, files.logs, strict=True):
        source.replace(dest)
    tmp.replace(files.weights)
    ckpt.unlink(missing_ok=True)
    print("Saved", files.weights, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "baseline", help="Result file prefix")
    parser.add_argument("--model-dir", type=Path, help="Override the checkpoint directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    parser.add_argument("--optimizer", dest="optimizer_name", choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--peak-lr", type=float, default=PEAK)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-rope", action="store_true", help="Disable query and key rotations")
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
