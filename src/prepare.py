"""Fit byte-level BPE on the training data and encode both required splits."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .paths import CACHE, RAW

VOCAB = 8192
HASHES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}
SOURCE = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/"


def read_lines(split):
    path = RAW / f"{split}-00000-of-00001.parquet"
    if not path.is_file():
        RAW.mkdir(exist_ok=True, parents=True)
        with urlopen(SOURCE + path.name + "?download=true", timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != HASHES[split]:
            raise RuntimeError(f"{split} download failed the SHA-256 check")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[split]:
        raise RuntimeError(f"The local file {path} differs from the original WikiText-2 split")
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    # One line break per source row, preserving empty lines and surrounding spaces.
    return [row.rstrip("\r\n") + "\n" for row in rows]


def encode(tokenizer, lines):
    chunks = []
    for start in range(0, len(lines), 1024):
        encodings = tokenizer.encode_batch(lines[start : start + 1024])
        chunks.extend(e.ids for e in encodings)
    return np.fromiter((t for row in chunks for t in row), dtype=np.uint16)


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="Reuse the saved BPE instead of fitting it")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    train = read_lines("train")
    tokpath = CACHE / "tokenizer.json"
    if args.tokenizer:
        tok = Tokenizer.from_file(str(args.tokenizer))
        if args.tokenizer.resolve() != tokpath.resolve():
            shutil.copyfile(args.tokenizer, tokpath)
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
        tok.train_from_iterator(train, trainer=trainer, length=len(train))
        tok.save(str(tokpath))
    assert tok.get_vocab_size() == VOCAB
    info = {"vocab_size": VOCAB, "tokenizers": tokenizers.__version__}
    for split, rows in [("train", train), ("validation", read_lines("validation"))]:
        ids = encode(tok, rows)
        assert int(ids.max()) < VOCAB
        assert tok.decode(ids.tolist()) == "".join(rows)
        np.save(CACHE / f"{split}.npy", ids)
        info[split] = {
            "rows": len(rows),
            "tokens": len(ids),
            "targets": len(ids) - 1,
            "sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        }
    print(json.dumps(info, indent=2))
    (CACHE / "stats.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
