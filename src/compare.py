"""Check experiment logs, compare matched runs and optionally rescore final checkpoints."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .data import BATCH, window_order
from .evaluate import evaluate_split, extract_maps, load_checkpoint
from .experiments import ADAM, BASE, GROUPS, NO_ROPE, SGD, WSD
from .metrics import WINDOW, read_csv, read_metrics
from .paths import RESULTS, RunFiles


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        table = csv.DictWriter(fp, list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def read_run(root, exp, reference):
    files = RunFiles(root / exp.name)
    info = json.loads(files.config.read_text(encoding="utf-8"))
    exp.verify(info)
    # Experiment.verify checks the complete model, including its RoPE flag.
    for field in (
        "seed",
        "params",
        "data",
        "tokenizer_sha256",
        "batch",
        "clip_norm",
        "decay",
        "epochs",
        "updates",
        "validation_steps",
    ):
        if info[field] != reference[field]:
            raise ValueError(f"{exp.name} differs from the baseline in {field}")
    rows = read_csv(files.train)
    stats = read_metrics(rows, read_csv(files.validation), info)
    # Derive the position of the short window independently from the saved seed.
    n = info["updates"] * BATCH
    context = info["model"]["context"]
    order = window_order(n, info["seed"])
    digest = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    if exp != BASE or "order_sha256" in info:
        assert info["order_sha256"] == digest
    counts = np.full(n, context)
    counts[-1] = info["data"]["train"]["targets"] - (n - 1) * context
    assert 0 < counts[-1] <= context
    expected = counts[order.numpy()].reshape(-1, BATCH).sum(1)
    np.testing.assert_array_equal([int(r["count"]) for r in rows], expected)
    assert all(math.isfinite(float(r["grad_norm"])) and float(r["grad_norm"]) >= 0 for r in rows)
    values = np.array([float(r["train_ce"]) for r in rows])
    stats["order_sha256"] = digest
    assert math.isclose(stats["train_ma_last"], np.average(values[-WINDOW:], weights=expected[-WINDOW:]))
    final = stats["validation"][-1]
    stats.update(
        optimizer=exp.optimizer,
        peak_lr=exp.peak,
        schedule=exp.schedule,
        rope=exp.rope,
        final_validation_ce=final["val_ce"],
    )
    print(
        f"{exp.name:23s} trailing CE {stats['train_ma_last']:.6f}   "
        f"validation CE {final['val_ce']:.6f}",
        flush=True,
    )
    return stats, rows


def rescore(root, exp, stats, device, output, full_train, model_dir):
    files = RunFiles(root / exp.name, model_dir)
    info = json.loads(files.config.read_text(encoding="utf-8"))
    data = files.tokenizer.read_bytes()
    model = load_checkpoint(
        files.weights, device, tokenizer_sha256=hashlib.sha256(data).hexdigest(), info=info
    )
    if exp == BASE:
        tokenizer = Tokenizer.from_buffer(data)
        maps = extract_maps(model, tokenizer, device)
        (output / "attention.json").write_text(json.dumps(maps, indent=2), encoding="utf-8")
        if full_train:
            ce = evaluate_split(model, "train", info, device)
            print(f"Frozen baseline training CE {ce:.8f}", flush=True)
            write_rows(output / "verified_train.csv", [{"run": exp.name, "train_ce": ce}])
    ce = evaluate_split(model, "validation", info, device)
    delta = abs(ce - stats["final_validation_ce"])
    if delta > 2e-4 or not math.isfinite(delta):
        raise ValueError(f"{exp.name}: reloaded validation CE differs by {delta}")
    print(
        f"{exp.name}: reloaded validation CE {ce:.8f}   absolute difference {delta:.3g}", flush=True
    )
    return {
        "run": exp.name,
        "logged_ce": stats["final_validation_ce"],
        "reloaded_ce": ce,
        "absolute_error": delta,
        "checkpoint_sha256": hashlib.sha256(files.weights.read_bytes()).hexdigest(),
    }


def schedule_diff(data, logs):
    result = []
    for a, b in zip(data[BASE]["validation"], data[WSD]["validation"], strict=True):
        step = a["step"]
        assert (step, a["tokens"]) == (b["step"], b["tokens"])
        result.append(
            {
                "step": step,
                "tokens": a["tokens"],
                "cosine_ce": a["val_ce"],
                "wsd_ce": b["val_ce"],
                "wsd_minus_cosine": b["val_ce"] - a["val_ce"],
                "cosine_lr": float(logs[BASE][step - 1]["lr"]) if step else 0.0,
                "wsd_lr": float(logs[WSD][step - 1]["lr"]) if step else 0.0,
            }
        )
    # Same initial parameters, data order and learning rates through the warmup.
    for col in ("lr", "train_ce", "grad_norm"):
        np.testing.assert_allclose(
            [float(r[col]) for r in logs[BASE][:132]],
            [float(r[col]) for r in logs[WSD][:132]],
            rtol=1e-5,
            atol=1e-6,
        )
    assert abs(result[1]["wsd_minus_cosine"]) < 2e-5
    return result


def load_runs(root, runs):
    """Read and validate the requested runs against the baseline."""
    ref = json.loads(RunFiles(root / BASE.name).config.read_text(encoding="utf-8"))
    stats, logs = {}, {}
    for exp in runs:
        stats[exp], logs[exp] = read_run(root, exp, ref)
    # Identical parameters need not give identical predictions without RoPE.
    initial = [stats[exp]["validation"][0]["val_ce"] for exp in runs if exp.rope]
    first = [float(logs[exp][0]["train_ce"]) for exp in runs if exp.rope]
    assert max(initial) - min(initial) < 2e-5 and max(first) - min(first) < 2e-5
    return stats, logs


def run_analysis(root, output, part, verify, device, full_train=False, model_dir=None):
    output.mkdir(parents=True, exist_ok=True)
    runs = GROUPS[part]
    stats, logs = load_runs(root, runs)
    if WSD in runs:
        diffs = schedule_diff(stats, logs)
        write_rows(output / "part3_differences.csv", diffs)
        print("Largest observed difference", max(diffs, key=lambda r: abs(r["wsd_minus_cosine"])))
    if SGD[0] in runs:
        ranking = []
        for group in (ADAM, SGD):
            for rank, exp in enumerate(sorted(group, key=lambda e: stats[e]["final_validation_ce"]), 1):
                row = stats[exp]
                ranking.append(
                    {
                        "optimizer": exp.optimizer,
                        "peak_lr": exp.peak,
                        "rank": rank,
                        "train_last50": row["train_ma_last"],
                        "val_final": row["final_validation_ce"],
                        "train_online": row["epoch_online_ce"],
                        "clipped_steps": row["clipped_steps"],
                        "run": exp.name,
                    }
                )
        write_rows(output / "part4_ranking.csv", ranking)
    if NO_ROPE in runs:
        rows = []
        assert [r["lr"] for r in logs[BASE]] == [r["lr"] for r in logs[NO_ROPE]]
        for a, b in zip(stats[BASE]["validation"], stats[NO_ROPE]["validation"], strict=True):
            assert (a["step"], a["tokens"]) == (b["step"], b["tokens"])
            rows.append(
                {
                    "step": a["step"],
                    "tokens": a["tokens"],
                    "rope_train": a["train_ma"],
                    "plain_train": b["train_ma"],
                    "rope_val": a["val_ce"],
                    "plain_val": b["val_ce"],
                    "val_gap": b["val_ce"] - a["val_ce"],
                    "train_gap": b["train_ma"] - a["train_ma"] if a["step"] else None,
                }
            )
        write_rows(output / "part5_differences.csv", rows)
    if verify or full_train:
        checked = [rescore(root, exp, stats[exp], device, output, full_train, model_dir) for exp in runs]
        write_rows(output / f"verified_{part}.csv", checked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RESULTS, help="Experiment log directory")
    p.add_argument("--model-dir", type=Path, help="Override the checkpoint directory")
    p.add_argument("--output", type=Path, help="Write comparisons here instead of the log directory")
    p.add_argument("--part", choices=GROUPS, default="all")
    p.add_argument("--verify", action="store_true", help="Recompute full validation CE from weights")
    p.add_argument("--full-train", action="store_true", help="Also rescore the frozen baseline on train")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run_analysis(
        args.root, args.output or args.root, args.part, args.verify, torch.device(args.device),
        args.full_train, args.model_dir,
    )
