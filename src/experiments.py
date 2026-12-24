"""Run the eight experiment configurations and reuse matching completed runs."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .paths import CACHE, RESULTS, RunFiles
from .train import train, training_settings


@dataclass(frozen=True)
class Experiment:
    name: str
    optimizer: str
    peak: float
    schedule: str = "cosine"
    rope: bool = True

    def verify(self, info):
        expected = training_settings(2644, 42, self.optimizer, self.peak, self.schedule, self.rope)
        expected["params"] = 3675648
        # Older baseline configurations omit the optional schedule fields.
        actual = {"schedule": "cosine", "decay_after": expected["warmup_steps"]}
        actual.update(info)
        actual["model"] = {"rope": True, **info["model"]}
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"{self.name}: expected {key}={value}, got {actual.get(key)}")


BASE = Experiment("baseline", "AdamW", 0.001)
WSD = Experiment("wsd", "AdamW", 0.001, "wsd")
ADAM = (
    Experiment("adamw_3e-4", "AdamW", 0.0003),
    BASE,
    Experiment("adamw_3e-3", "AdamW", 0.003),
)
SGD = tuple(
    Experiment(f"sgd_{name}", "SGD", peak)
    for name, peak in [("3e-3", 0.003), ("1e-2", 0.01), ("3e-2", 0.03)]
)
NO_ROPE = Experiment("no_rope", "AdamW", 0.001, rope=False)
ALL = (BASE, WSD, ADAM[0], ADAM[2], *SGD, NO_ROPE)
GROUPS = {"2": (BASE,), "3": (BASE, WSD), "4": (*ADAM, *SGD), "5": (BASE, NO_ROPE), "all": ALL}


def run_one(exp, root, threads, device, model_dir=None):
    prefix = root / exp.name
    files = RunFiles(prefix, model_dir)
    if files.weights.is_file():
        info = json.loads(files.config.read_text(encoding="utf-8"))
        exp.verify(info)
        if (
            info["data"] != json.loads((CACHE / "stats.json").read_text(encoding="utf-8"))
            or info["tokenizer_sha256"]
            != hashlib.sha256((CACHE / "tokenizer.json").read_bytes()).hexdigest()
        ):
            raise ValueError(f"{exp.name}: dataset or tokenizer mismatch")
        for path in files.logs:
            if not path.is_file():
                raise FileNotFoundError(path)
        if hashlib.sha256(files.tokenizer.read_bytes()).hexdigest() != info["tokenizer_sha256"]:
            raise ValueError(f"{exp.name}: saved tokenizer differs from the training configuration")
        print("Reuse", files.weights, flush=True)
        return
    resume = files.resume.is_file()
    print("Resume" if resume else "Train", files.weights, flush=True)
    train(
        prefix,
        model_dir=model_dir,
        seed=42,
        threads=threads,
        device=device,
        schedule=exp.schedule,
        optimizer_name=exp.optimizer.lower(),
        peak_lr=exp.peak,
        no_rope=not exp.rope,
        resume=resume,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS, help="Experiment log directory")
    parser.add_argument("--model-dir", type=Path, help="Override the checkpoint directory")
    parser.add_argument("--part", choices=GROUPS, default="all")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for exp in GROUPS[args.part]:
        run_one(exp, args.root, args.threads, args.device, args.model_dir)


if __name__ == "__main__":
    main()
