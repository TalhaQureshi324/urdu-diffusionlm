"""Read the course-provided Urdu corpus without changing split membership."""

import unicodedata
from pathlib import Path


DATASET_DIR = Path("Urdu_MiniGPT_Dataset")
SPLITS = ("train", "val", "test")


def normalize_text(text: str) -> str:
    """Apply NFC and collapse whitespace within a document.

    Preserve Urdu punctuation, diacritics, and join controls used in the
    script. Drop other non-whitespace control and format characters.
    """
    kept = (
        char for char in text
        if char.isspace() or char in "\u200c\u200d"
        or unicodedata.category(char) not in {"Cc", "Cf"}
    )
    return unicodedata.normalize("NFC", " ".join("".join(kept).split()))


def read_documents(path: Path) -> list[str]:
    """Read one document per nonempty line, in the original file order."""
    documents = [
        line for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    if not documents:
        raise ValueError(f"No documents in {path}")
    return documents
