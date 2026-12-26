"""Requirement 2.1: forward corruption contract checks and demonstration.

Run from the repository root:

    python scripts/check_forward_diffusion.py

Verifies that ``corrupt`` returns (corrupted, targets, mask) with
    * targets == the original IDs, never shifted,
    * [MASK] only ever placed at eligible positions,
    * protected tokens (EOS, [MASK]) never touched,
    * observed corruption fractions matching the requested probabilities,
and prints a per-sequence demonstration over a real training batch.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corruption import corrupt, sample_timesteps
from prepare_data import DATA_DIR
from sequences import eligibility, sample_windows
from tokenizer import UrduTokenizer


TOKENIZER_PATH = Path("artifacts/tokenizer/tokenizer.model")
SEED = 42
NUM_TIMESTEPS = 100


def check_contract(tokenizer: UrduTokenizer, batch: torch.Tensor) -> None:
    generator = torch.Generator().manual_seed(SEED)
    corrupted, targets, mask = corrupt(batch, 0.5, tokenizer, generator)

    assert corrupted.shape == targets.shape == mask.shape == batch.shape
    assert torch.equal(targets, batch), "targets must be the unshifted original IDs"
    assert (corrupted[mask] == tokenizer.mask_id).all(), "masked positions must hold [MASK]"
    assert torch.equal(corrupted[~mask], batch[~mask]), "visible positions must be unchanged"
    protected = torch.isin(batch, torch.tensor([tokenizer.eos_id, tokenizer.mask_id]))
    assert not (mask & protected).any(), "protected tokens must never be corrupted"
    assert torch.equal(corrupted[batch == tokenizer.eos_id],
                       batch[batch == tokenizer.eos_id]), "EOS must survive"
    print(f"[1] contract OK on batch {tuple(batch.shape)} "
          f"({int(mask.sum())} corrupted positions at p=0.5)")


def check_fractions(tokenizer: UrduTokenizer, batch: torch.Tensor, repeats: int = 10) -> None:
    """Observed masking fraction, averaged over draws, must match the request."""
    eligible = eligibility(batch, tokenizer)
    for prob in (0.0, 0.25, 0.5, 0.75, 1.0):
        masked_total = 0
        for draw_index in range(repeats):
            generator = torch.Generator().manual_seed(SEED + draw_index)
            _, _, mask = corrupt(batch, prob, tokenizer, generator)
            masked_total += int(mask.sum())
        observed = masked_total / (repeats * eligible.sum().item())
        assert abs(observed - prob) < 0.02, (prob, observed)
        if prob == 0.0:
            assert masked_total == 0
        if prob == 1.0:
            generator = torch.Generator().manual_seed(SEED)
            _, _, mask = corrupt(batch, prob, tokenizer, generator)
            assert mask[eligible].all() and not mask[~eligible].any()
        print(f"[2] p={prob:<4} observed fraction among eligible = {observed:.3f} "
              f"(mean of {repeats} draws)")


def print_demo(tokenizer: UrduTokenizer, batch: torch.Tensor) -> None:
    """Per-sequence timesteps, per-sequence corruption levels."""
    generator = torch.Generator().manual_seed(SEED)
    t = sample_timesteps(batch.size(0), NUM_TIMESTEPS, generator)
    print(f"[3] sampled timesteps for the batch (T={NUM_TIMESTEPS}): {t.tolist()}")
    probs = torch.tensor([0.25, 0.5, 0.75, 1.0]).unsqueeze(1)  # [B, 1]
    corrupted, _, mask = corrupt(batch, probs, tokenizer, generator)
    for row in range(batch.size(0)):
        original = tokenizer.decode(batch[row].tolist())
        corrupted_text = tokenizer.decode(corrupted[row].tolist())
        n_masked = int(mask[row].sum())
        print(f"    seq {row} | p={probs[row, 0].item():.2f} | masked {n_masked:>3}/{batch.size(1)}")
        print(f"      original : {original[:70]}")
        print(f"      corrupted: {corrupted_text[:70]}")


def main() -> None:
    tokenizer = UrduTokenizer.load(TOKENIZER_PATH)
    train_ids = np.load(DATA_DIR / "train.npy", allow_pickle=False)
    batch = sample_windows(train_ids, batch_size=4, context_length=128,
                           generator=torch.Generator().manual_seed(SEED))
    check_contract(tokenizer, batch)
    check_fractions(tokenizer, batch)
    print_demo(tokenizer, batch)
    print("all forward-diffusion checks passed")


if __name__ == "__main__":
    main()
