"""Fit and load the assignment's SentencePiece BPE tokenizer.

Assignment 4 extension: the diffusion model needs a dedicated [MASK] token.
A trained SentencePiece proto is immutable, so [MASK] is appended after the
fitted vocabulary instead of being added to the model itself: it receives
ID ``vocab_size`` and every existing token ID stays unchanged (requirement
1.1). ``save`` writes the model plus a small manifest describing [MASK];
``load`` restores the same behaviour from disk.
"""

import argparse
import io
import json
from pathlib import Path

import sentencepiece as spm

from corpus import DATASET_DIR, normalize_text, read_documents


TOKENIZER_DIR = Path("artifacts/tokenizer")
VOCAB_SIZE = 2000
MASK_PIECE = "[MASK]"
MANIFEST_NAME = "tokenizer_mask.json"


class UrduTokenizer:
    def __init__(self, processor: spm.SentencePieceProcessor, mask_piece: str = MASK_PIECE):
        self._processor = processor
        self.mask_piece = mask_piece
        # [MASK] takes the first free ID after the fitted vocabulary, so the
        # IDs 0..vocab_size-1 used by Assignment 3 are untouched.
        self.mask_id = processor.get_piece_size()

    @classmethod
    def load(cls, model_path: str | Path, mask_piece: str = MASK_PIECE) -> "UrduTokenizer":
        return cls(spm.SentencePieceProcessor(model_file=str(model_path)), mask_piece)

    def save(self, output_dir: str | Path) -> None:
        """Save the SentencePiece model plus a manifest describing [MASK]."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "tokenizer.model").write_bytes(
            self._processor.serialized_model_proto()
        )
        manifest = {
            "mask_piece": self.mask_piece,
            "mask_id": self.mask_id,
            "base_vocab_size": self.vocab_size,
            "extended_vocab_size": self.extended_vocab_size,
        }
        with (output_dir / MANIFEST_NAME).open("w", encoding="utf-8") as manifest_file:
            manifest_file.write(json.dumps(manifest, indent=2) + "\n")

    @property
    def vocab_size(self) -> int:
        """Size of the fitted vocabulary, unchanged by [MASK]."""
        return self._processor.get_piece_size()

    @property
    def extended_vocab_size(self) -> int:
        """Fitted vocabulary plus the appended [MASK] token."""
        return self._processor.get_piece_size() + 1

    @property
    def eos_id(self) -> int:
        return self._processor.eos_id()

    @property
    def unk_id(self) -> int:
        return self._processor.unk_id()

    def encode(self, text: str) -> list[int]:
        return self._processor.encode(normalize_text(text), out_type=int)

    def decode(self, ids: list[int]) -> str:
        pieces = [
            self.mask_piece if i == self.mask_id else self._processor.id_to_piece(i)
            for i in ids
        ]
        return self._processor.decode_pieces(pieces)

    def pieces(self, ids: list[int]) -> list[str]:
        return [
            self.mask_piece if i == self.mask_id else self._processor.id_to_piece(i)
            for i in ids
        ]


def fit_tokenizer(dataset_dir: Path, output_dir: Path) -> None:
    training = [normalize_text(doc) for doc in read_documents(dataset_dir / "train.txt")]
    # SentencePiece skips records over its byte limit. The official corpus
    # includes long documents, so size the limit from the normalized input.
    max_sentence_length = max(len(doc.encode("utf-8")) for doc in training)
    buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(training),
        model_writer=buffer,
        model_type="bpe",
        vocab_size=VOCAB_SIZE,
        normalization_rule_name="identity",
        character_coverage=1.0,
        unk_id=0,
        eos_id=1,
        bos_id=-1,
        pad_id=-1,
        shuffle_input_sentence=False,
        num_threads=1,
        max_sentence_length=max_sentence_length,
    )

    model_bytes = buffer.getvalue()
    fitted = spm.SentencePieceProcessor(model_proto=model_bytes)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "tokenizer.model"
    model_path.write_bytes(model_bytes)
    with (output_dir / "tokenizer.vocab").open("w", encoding="utf-8") as vocab:
        for token_id in range(fitted.get_piece_size()):
            piece = fitted.id_to_piece(token_id)
            score = fitted.get_score(token_id)
            vocab.write(f"{piece}\t{score:g}\n")

    reloaded = UrduTokenizer.load(model_path)
    for text in training:
        if fitted.encode(text) != reloaded.encode(text):
            raise RuntimeError("Reloaded tokenizer produced different training IDs")
    print(f"Saved and verified {reloaded.vocab_size} tokens in {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=TOKENIZER_DIR)
    args = parser.parse_args()
    fit_tokenizer(args.dataset_dir, args.out_dir)


if __name__ == "__main__":
    main()
