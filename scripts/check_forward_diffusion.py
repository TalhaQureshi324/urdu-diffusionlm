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
from schedules import mask_prob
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


def check_schedules(tokenizer: UrduTokenizer, batch: torch.Tensor, repeats: int = 10) -> None:
    """Requirement 2.3: observed corruption matches m(t) for both schedules and
    protected tokens survive every draw."""
    eos_positions = batch == tokenizer.eos_id
    mask_positions = batch == tokenizer.mask_id
    eligible_count = eligibility(batch, tokenizer).sum().item()
    for name in ("linear", "cosine"):
        for t in (0, 25, 50, 75, 100):
            m = float(mask_prob(name, t, NUM_TIMESTEPS))
            masked_total = 0
            for draw_index in range(repeats):
                generator = torch.Generator().manual_seed(SEED + draw_index)
                corrupted, targets, mask = corrupt(batch, m, tokenizer, generator)
                masked_total += int(mask.sum())
                assert torch.equal(targets, batch)
                assert torch.equal(corrupted[eos_positions], batch[eos_positions]), \
                    "EOS changed during corruption"
                assert torch.equal(corrupted[mask_positions], batch[mask_positions]), \
                    "[MASK] position changed during corruption"
                assert not (mask & (eos_positions | mask_positions)).any()
            observed = masked_total / (repeats * eligible_count)
            assert abs(observed - m) < 0.02, (name, t, m, observed)
            print(f"[4] {name:>6} t={t:>3} | m(t)={m:.3f} | observed={observed:.3f} | "
                  f"protected tokens intact in all {repeats} draws")


def print_demo(tokenizer: UrduTokenizer, batch: torch.Tensor) -> None:
    """Per-sequence timesteps under the linear schedule: t=0,25,50,75,100."""
    schedule = "linear"
    ts = (0, 25, 50, 75, 100)
    generator = torch.Generator().manual_seed(SEED)
    print(f"[5] sampled timesteps for the batch (T={NUM_TIMESTEPS}): "
          f"{sample_timesteps(batch.size(0), NUM_TIMESTEPS, generator).tolist()}")
    t = torch.tensor(ts, dtype=torch.float64)
    probs = mask_prob(schedule, t, NUM_TIMESTEPS).unsqueeze(1)  # [B, 1]
    corrupted, _, mask = corrupt(batch, probs, tokenizer, generator)
    for row, t_value in enumerate(ts):
        original = tokenizer.decode(batch[row].tolist())
        corrupted_text = tokenizer.decode(corrupted[row].tolist())
        n_masked = int(mask[row].sum())
        print(f"    seq {row} | t={t_value:>3} | m({t_value})="
              f"{probs[row, 0].item():.2f} | masked {n_masked:>3}/{batch.size(1)}")
        print(f"      original : {original[:70]}")
        print(f"      corrupted: {corrupted_text[:70]}")


def main() -> None:
    tokenizer = UrduTokenizer.load(TOKENIZER_PATH)
    train_ids = np.load(DATA_DIR / "train.npy", allow_pickle=False)
    batch = sample_windows(train_ids, batch_size=5, context_length=128,
                           generator=torch.Generator().manual_seed(SEED))
    check_contract(tokenizer, batch)
    check_fractions(tokenizer, batch)
    check_schedules(tokenizer, batch)
    print_demo(tokenizer, batch)
    print("all forward-diffusion checks passed")


if __name__ == "__main__":
    main()
