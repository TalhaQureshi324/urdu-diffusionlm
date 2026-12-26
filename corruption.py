"""Forward diffusion as independent random masking (requirement 2.1).

For a clean sequence x0 and a timestep t, every token whose position is
eligible is replaced by [MASK] with probability m(t); all replacements are
independent. The caller chooses m(t) from a masking schedule (schedules.py);
this module only applies a given corruption level and returns everything
the training objective needs:

    corrupted  x0 with eligible positions replaced by [MASK]
    targets    the original token IDs (no shift; requirement 1.2)
    mask       bool tensor, True at corrupted positions
"""

import torch

from sequences import eligibility


def sample_timesteps(
    batch_size: int, num_timesteps: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Sample one timestep per sequence, uniform in [1, T]."""
    if num_timesteps < 1:
        raise ValueError(f"num_timesteps must be >= 1, got {num_timesteps}")
    return torch.randint(1, num_timesteps + 1, (batch_size,), generator=generator)


def corrupt(
    x0: torch.Tensor,
    mask_prob,
    tokenizer,
    generator: torch.Generator | None = None,
):
    """Apply one forward-diffusion step.

    Args:
        x0: clean token IDs, [L] or [B, L] long tensor.
        mask_prob: corruption probability m(t); a float in [0, 1] or a
            tensor broadcastable to x0 (e.g. [B, 1] for per-sequence levels).
        tokenizer: provides mask_id and the eligibility policy.
        generator: optional CPU generator for reproducible corruption.

    Returns:
        (corrupted, targets, mask) where corrupted/targets are long tensors
        shaped like x0 and mask is a bool tensor marking corrupted positions.
    """
    if x0.dim() not in (1, 2):
        raise ValueError(f"x0 must be [L] or [B, L], got {tuple(x0.shape)}")
    probs = torch.as_tensor(mask_prob, dtype=torch.float32)
    if probs.dim() == 0:
        if not 0.0 <= float(probs) <= 1.0:
            raise ValueError(f"mask_prob must be in [0, 1], got {float(probs)}")
    targets = x0.clone()
    eligible = eligibility(x0, tokenizer)
    if generator is not None:
        draw = torch.rand(x0.shape, generator=generator).to(x0.device)
    else:
        draw = torch.rand(x0.shape, device=x0.device)
    mask = (draw < probs.to(draw.device)) & eligible
    corrupted = targets.clone()
    corrupted[mask] = tokenizer.mask_id
    return corrupted, targets, mask
