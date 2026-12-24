"""Project defaults. Explicit command-line paths remain relative to the caller."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/wikitext-2-raw-v1"
CACHE = ROOT / "data/bpe8192"
MODEL = ROOT / "model"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "output"
FIGURES = ROOT / "figures"


class RunFiles:
    """Keep each experiment's files flat and distinguish them by name."""

    def __init__(self, prefix, model_dir=None):
        self.name = prefix.name
        self.results = prefix.parent
        if model_dir is None:
            model_dir = MODEL if self.results.resolve() == RESULTS else self.results / "model"
        self.weights = model_dir / f"{self.name}.pt"
        self.resume = model_dir / f"{self.name}.resume.pt"
        self.tokenizer = model_dir / "tokenizer.json"
        self.config = self.results / f"{self.name}.config.json"
        self.train = self.results / f"{self.name}.train.csv"
        self.validation = self.results / f"{self.name}.validation.csv"

    @property
    def logs(self):
        return self.config, self.train, self.validation
