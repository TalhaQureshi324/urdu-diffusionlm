"""Encode all three official splits with a fitted tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from corpus import DATASET_DIR, SPLITS, read_documents
from tokenizer import TOKENIZER_DIR, UrduTokenizer


DATA_DIR = Path("artifacts/data")


def encode_split(
    documents: list[str], tokenizer: UrduTokenizer
) -> tuple[np.ndarray, dict]:
    ids = []
    lengths = []
    for document in documents:
        content = tokenizer.encode(document)
        lengths.append(len(content))
        ids.extend(content)
        ids.append(tokenizer.eos_id)

    array = np.array(ids, dtype=np.int64)
    if array.min() < 0 or array.max() >= tokenizer.vocab_size:
        raise ValueError("Found a token ID outside the fitted vocabulary")
    if np.count_nonzero(array == tokenizer.eos_id) != len(documents):
        raise ValueError("Expected exactly one EOS token per document")

    return array, {
        "documents": len(documents),
        "tokens_including_eos": int(array.size),
        "tokens_excluding_eos": sum(lengths),
        "unknown_tokens": int(np.count_nonzero(array == tokenizer.unk_id)),
        "document_tokens_excluding_eos": {
            "min": min(lengths),
            "mean": round(sum(lengths) / len(lengths), 2),
            "median": float(np.median(lengths)),
            "max": max(lengths),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_DIR / "tokenizer.model")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    tokenizer = UrduTokenizer.load(args.tokenizer)
    if tokenizer.eos_id < 0:
        parser.error("The tokenizer must define EOS")
    results = {}
    for split in SPLITS:
        path = args.dataset_dir / f"{split}.txt"
        results[split] = encode_split(read_documents(path), tokenizer)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, (array, _) in results.items():
        np.save(args.out_dir / f"{split}.npy", array, allow_pickle=False)

    report = {
        "vocab_size": tokenizer.vocab_size,
        "eos_id": tokenizer.eos_id,
        "unk_id": tokenizer.unk_id,
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "splits": {split: stats for split, (_, stats) in results.items()},
    }
    rendered = json.dumps(report, indent=2)
    (args.out_dir / "token_counts.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
