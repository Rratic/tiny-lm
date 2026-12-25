"""Separate the TinyStories data and weights from other local experiments."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/tinystories"
CACHE = RAW / "bpe4096"
NAME = "tinystories"
EOS = "<|endoftext|>"
MODEL = ROOT / "model"
RESULTS = ROOT / "results"


class RunFiles:
    def __init__(self, name=NAME, model_dir=MODEL, results=RESULTS):
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("Use a simple filename for the run name.")
        self.weights = model_dir / f"{name}.pt"
        self.resume = model_dir / f"{name}.resume.pt"
        self.config = results / f"{name}.config.json"
        self.train = results / f"{name}.train.csv"
        self.validation = results / f"{name}.validation.csv"
