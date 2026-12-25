"""Download verified TinyStories shards and pack stories into byte-level BPE streams."""

import argparse
import hashlib
import json
import os
import shutil
from itertools import islice
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .data import load_data
from .model import Config
from .paths import CACHE, EOS, RAW

DATASET = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
SOURCE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data"
TRAIN = {
    "train-00000-of-00004-2d5a1467fff1081b.parquet":
        "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b",
    "train-00001-of-00004-5852b56a2bd28fd9.parquet":
        "e2f173a6dcc2b5895183e8ad376e115bd5c06764eb0cfc01ce1add156b2d017f",
    "train-00002-of-00004-a26307300439e943.parquet":
        "cac73cd1a0973a7fccde022a5a5c78f8ba58ea6849541835c58e7c5fc747f2ef",
    "train-00003-of-00004-d243063613e5a057.parquet":
        "862514ae75723ddd339337f1ef7617b88f82290dcddd57445e1d38d257ca7891",
}
VALIDATION = {
    "validation-00000-of-00001-869c898b519ad725.parquet":
        "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab",
}
FIT_STORIES = 16_384


def download(name, digest):
    path = RAW / name
    source = path if path.is_file() else path.with_suffix(".part")
    if source != path:
        print(f"Downloading {name}", flush=True)
        with urlopen(f"{SOURCE}/{name}?download=true", timeout=120) as response, source.open("wb") as fp:
            shutil.copyfileobj(response, fp, 1024 * 1024)
    with source.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {source}. Remove it and retry.")
    if source != path:
        source.replace(path)
    return path


def stories(shards):
    for name, digest in shards.items():
        with pq.ParquetFile(download(name, digest)) as parquet:
            for batch in parquet.iter_batches(batch_size=512, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if text := (text or "").strip():
                        yield text


def fit_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=Config.vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[EOS], show_progress=False,
    )
    tok.train_from_iterator(islice(stories(TRAIN), FIT_STORIES), trainer=trainer, length=FIT_STORIES)
    if tok.get_vocab_size() != Config.vocab or tok.token_to_id(EOS) != 0:
        raise ValueError("Unexpected TinyStories vocabulary")
    return tok


def encode(split, shards, tok, targets):
    # One separator acts as both the previous story's end and the next story's start.
    ids = np.empty(targets + 1, dtype=np.uint16)
    eos = tok.token_to_id(EOS)
    ids[0] = eos
    offset, rows = 1, 0
    stream = stories(shards)
    while offset < len(ids):
        batch = list(islice(stream, 512))
        if not batch:
            raise ValueError(f"Only {offset - 1:,} targets available in {split}. Reduce the token budget.")
        for encoded in tok.encode_batch(batch):
            tokens = encoded.ids + [eos]
            count = min(len(tokens), len(ids) - offset)
            ids[offset : offset + count] = tokens[:count]
            offset += count
            rows += 1
            if offset == len(ids):
                break
        if rows % 32768 == 0:
            print(f"{split}: {offset - 1:,}/{targets:,} targets", flush=True)
    tmp = CACHE / f"{split}.tmp.npy"
    np.save(tmp, ids)
    tmp.replace(CACHE / f"{split}.npy")
    print(f"{split}: {rows:,} stories, {targets:,} targets", flush=True)
    return {"stories": rows, "targets": targets, "sha256": hashlib.sha256(ids).hexdigest()}


def ready(train_tokens, validation_tokens):
    try:
        info, _, _, _ = load_data()
    except (OSError, ValueError, KeyError):
        return False
    return (
        info.get("dataset") == DATASET
        and info.get("revision") == REVISION
        and info["train"]["targets"] == train_tokens
        and info["validation"]["targets"] == validation_tokens
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tokens", type=int, default=50_000_000)
    parser.add_argument("--validation-tokens", type=int, default=65_536)
    args = parser.parse_args()
    if min(args.train_tokens, args.validation_tokens) < 1:
        parser.error("Token budgets must be positive.")
    if ready(args.train_tokens, args.validation_tokens):
        print("Reusing verified cache", CACHE)
        return
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"Fitting a {Config.vocab:,}-token BPE on the first {FIT_STORIES:,} training stories", flush=True)
    tok = fit_tokenizer()
    data = tok.to_str().encode("utf-8")
    info = {
        "dataset": DATASET, "revision": REVISION, "vocab": tok.get_vocab_size(),
        "tokenizer_sha256": hashlib.sha256(data).hexdigest(),
        "train": encode("train", TRAIN, tok, args.train_tokens),
        "validation": encode("validation", VALIDATION, tok, args.validation_tokens),
    }
    (CACHE / "tokenizer.json").write_bytes(data)
    (CACHE / "stats.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Saved", CACHE)


if __name__ == "__main__":
    main()
