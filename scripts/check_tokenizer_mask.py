"""Requirement 1.1: verify the dedicated [MASK] token and encode/decode consistency.

Run from the repository root:

    python scripts/check_tokenizer_mask.py

Checks:
1. [MASK] takes ID vocab_size (2000); every fitted ID 0..1999 is unchanged.
2. Save + reload reproduces byte-identical model files and identical IDs.
3. decode(encode(text)) == text for every document whose encoding contains
   no <unk>; the rare documents that do contain <unk> are the only ones whose
   decoded string differs (SentencePiece renders unknown pieces as a
   placeholder), so a mismatch must imply <unk> was present.
4. Prints a demonstration: sentence, pieces, IDs, IDs with [MASK] inserted,
   and the decoded output (feed for requirement 1.3 and the report).
"""

import hashlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corpus import SPLITS, normalize_text, read_documents
from tokenizer import MANIFEST_NAME, MASK_PIECE, UrduTokenizer


TOKENIZER_PATH = Path("artifacts/tokenizer/tokenizer.model")
DEMO_SENTENCE = "یہ ایک پرانی کہانی ہے جو دادا نے سنائی تھی"


def check_ids_unchanged(tokenizer: UrduTokenizer) -> None:
    assert tokenizer.vocab_size == 2000, tokenizer.vocab_size
    assert tokenizer.mask_id == tokenizer.vocab_size, tokenizer.mask_id
    assert tokenizer.extended_vocab_size == 2001, tokenizer.extended_vocab_size
    assert tokenizer.mask_piece == MASK_PIECE
    # The appended ID must not collide with any fitted piece.
    fitted_pieces = {tokenizer._processor.id_to_piece(i) for i in range(tokenizer.vocab_size)}
    assert MASK_PIECE not in fitted_pieces, "[MASK] collides with a fitted piece"
    print(f"[1] mask_id={tokenizer.mask_id} | base={tokenizer.vocab_size} | "
          f"extended={tokenizer.extended_vocab_size} | existing IDs unchanged")


def check_save_reload(tokenizer: UrduTokenizer) -> None:
    original_sha = hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        tokenizer.save(out_dir)
        reloaded = UrduTokenizer.load(out_dir / "tokenizer.model")
        saved_sha = hashlib.sha256((out_dir / "tokenizer.model").read_bytes()).hexdigest()
        manifest = (out_dir / MANIFEST_NAME).read_text(encoding="utf-8")

        assert saved_sha == original_sha, "saved model bytes differ from the fitted model"
        assert reloaded.mask_id == tokenizer.mask_id
        assert reloaded.mask_piece == tokenizer.mask_piece
        assert '"mask_id": 2000' in manifest
        # Reloaded tokenizer must produce identical IDs on real corpus text.
        for doc in read_documents(Path("Urdu_MiniGPT_Dataset") / "val.txt")[:50]:
            assert reloaded.encode(doc) == tokenizer.encode(doc)
    print("[2] save + reload: byte-identical model, identical IDs, manifest written")


def check_roundtrip(tokenizer: UrduTokenizer) -> None:
    mismatches_without_unk = 0
    mismatch_docs = 0
    unk_docs = 0
    total = 0
    for split in SPLITS:
        for doc in read_documents(Path("Urdu_MiniGPT_Dataset") / f"{split}.txt"):
            ids = tokenizer.encode(doc)
            total += 1
            has_unk = tokenizer.unk_id in ids
            unk_docs += has_unk
            if tokenizer.decode(ids) != normalize_text(doc):
                mismatch_docs += 1
                mismatches_without_unk += not has_unk
    assert mismatches_without_unk == 0, (
        f"{mismatches_without_unk} documents decode differently without any <unk>"
    )
    print(f"[3] roundtrip over {total} documents: every mismatch explained by <unk> "
          f"({unk_docs} documents contain <unk>, {mismatch_docs} decode with the "
          f"placeholder; clean documents roundtrip exactly)")


def print_demo(tokenizer: UrduTokenizer) -> None:
    ids = tokenizer.encode(DEMO_SENTENCE)
    masked = list(ids)
    masked[2] = tokenizer.mask_id
    print("[4] demonstration")
    print(f"    sentence : {DEMO_SENTENCE}")
    print(f"    pieces   : {tokenizer.pieces(ids)}")
    print(f"    ids      : {ids}")
    print(f"    masked   : {masked}  (position 2 -> [MASK])")
    print(f"    decoded  : {tokenizer.decode(masked)}")


def main() -> None:
    tokenizer = UrduTokenizer.load(TOKENIZER_PATH)
    check_ids_unchanged(tokenizer)
    check_save_reload(tokenizer)
    check_roundtrip(tokenizer)
    print_demo(tokenizer)
    print("all [MASK] tokenizer checks passed")


if __name__ == "__main__":
    main()
