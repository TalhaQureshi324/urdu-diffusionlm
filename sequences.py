"""Fixed-length sequence windows for diffusion training (requirement 1.2).

Assignment 3 shifted targets by one position because the GPT predicts the
*next* token. A masked diffusion model reconstructs the *current* positions
instead: every window keeps the original token IDs as its own targets with
no shifting. Windows also expose which positions are eligible for
corruption; padding and protected special tokens are excluded from
corruption (EOS separates documents inside the token stream, and [MASK] is
never a legitimate reconstruction target).
"""

import numpy as np
import torch


def protected_ids(tokenizer) -> frozenset[int]:
    """IDs that are never corrupted and never produced as content targets."""
    return frozenset({tokenizer.eos_id, tokenizer.mask_id})


def eligibility(window_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Bool tensor matching ``window_ids``: True where corruption is allowed."""
    protected = torch.tensor(sorted(protected_ids(tokenizer)), dtype=torch.long)
    return ~torch.isin(window_ids, protected)


def sample_windows(
    ids: np.ndarray, batch_size: int, context_length: int, generator: torch.Generator
) -> torch.Tensor:
    """Random-start windows [B, L]; input and target are the same IDs."""
    max_start = len(ids) - context_length
    starts = torch.randint(max_start + 1, (batch_size,), generator=generator)
    return torch.stack(
        [torch.from_numpy(ids[s:s + context_length]) for s in starts.tolist()]
    )


def fixed_windows(ids: np.ndarray, context_length: int) -> torch.Tensor:
    """Non-overlapping windows from position 0, for reproducible validation."""
    starts = range(0, len(ids) - context_length + 1, context_length)
    return torch.stack(
        [torch.from_numpy(ids[s:s + context_length]) for s in starts]
    )
