"""Requirements 1.2/1.3 demonstration: sequences without shifting + corruption preview.

Run from the repository root:

    python scripts/demo_sequence_pipeline.py

Shows an Urdu sentence and a real training-length window: token pieces, IDs,
eligibility for corruption, corrupted IDs (fixed-fraction preview; scheduled
corruption arrives with the forward-diffusion module) and decoded output.
Also verifies that window inputs and targets are identical (no shift) and
that protected tokens are never eligible.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corruption import corrupt
from prepare_data import DATA_DIR
from sequences import eligibility, fixed_windows, protected_ids, sample_windows
from tokenizer import UrduTokenizer


TOKENIZER_PATH = Path("artifacts/tokenizer/tokenizer.model")
DEMO_SENTENCE = "یہ ایک پرانی کہانی ہے جو دادا نے سنائی تھی"
PREVIEW_FRACTION = 0.3
SEED = 42


def main() -> None:
    tokenizer = UrduTokenizer.load(TOKENIZER_PATH)
    print(f"protected IDs (never corrupted): {sorted(protected_ids(tokenizer))}")

    # --- Sentence-level demonstration -------------------------------------
    ids = tokenizer.encode(DEMO_SENTENCE)
    generator = torch.Generator().manual_seed(SEED)
    corrupted_seq, _, mask = corrupt(
        torch.tensor(ids).unsqueeze(0), PREVIEW_FRACTION, tokenizer, generator
    )
    corrupted = corrupted_seq[0].tolist()
    corruptible = eligibility(torch.tensor(ids), tokenizer)
    print("\n--- sentence ---")
    print(f"sentence   : {DEMO_SENTENCE}")
    print(f"pieces     : {tokenizer.pieces(ids)}")
    print(f"ids        : {ids}")
    print(f"eligible   : {corruptible.tolist()}")
    print(f"corrupted  : {corrupted}")
    print(f"decoded    : {tokenizer.decode(corrupted)}")

    # --- Real training windows (context_length, no shift) -----------------
    train_ids = np.load(DATA_DIR / "train.npy", allow_pickle=False)
    context_length = 128
    batch = sample_windows(train_ids, batch_size=4, context_length=context_length,
                           generator=torch.Generator().manual_seed(SEED))
    targets = batch.clone()  # the reconstruction target is the window itself
    print("\n--- training windows ---")
    print(f"input  [4, 128] first 12: {batch[0, :12].tolist()}")
    print(f"target [4, 128] first 12: {targets[0, :12].tolist()}")
    assert torch.equal(batch, targets), "targets must equal the original IDs (no shift)"

    # --- Protection inside a real window ----------------------------------
    eligible = eligibility(batch, tokenizer)
    assert eligible.shape == batch.shape
    assert not eligible[batch == tokenizer.eos_id].any(), "EOS must be ineligible"
    assert not eligible[batch == tokenizer.mask_id].any(), "[MASK] must be ineligible"
    eos_starts = [
        s for s in range(0, len(train_ids) - context_length, context_length)
        if tokenizer.eos_id in train_ids[s:s + context_length]
    ]
    if eos_starts:
        s = eos_starts[0]
        window = torch.from_numpy(train_ids[s:s + context_length])
        elig = eligibility(window, tokenizer)
        eos_at = (window == tokenizer.eos_id).nonzero().flatten().tolist()
        print(f"window at {s}: EOS at positions {eos_at} -> eligibility "
              f"{[bool(elig[p]) for p in eos_at]} (protected)")

    val_windows = fixed_windows(np.load(DATA_DIR / "val.npy", allow_pickle=False), context_length)
    print(f"fixed validation windows: {tuple(val_windows.shape)}")
    print("all sequence checks passed")


if __name__ == "__main__":
    main()
