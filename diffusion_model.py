"""Diffusion Transformer for Urdu DiffusionLM (Member 2).

Requirement 3.2 (this commit): the learned timestep embedding. The full
model assembly (bidirectional blocks, final norm, vocabulary projection)
follows in requirement 3.3.

How the timestep informs the denoiser of the corruption level:
every position's input representation is the sum
    token_embedding + position_embedding + timestep_embedding(t),
broadcast across the sequence. The timestep embedding is a learned lookup
(one vector per t in 0..T). Because corruption followed probability m(t),
t tells the network how much of its input is still genuine Urdu versus
[MASK]: at low t the denoiser mainly polishes a mostly visible sequence,
at high t it must reconstruct from context and learned priors alone.
Without this conditioning the same heavily-masked input pattern would need
to map to conflicting targets across examples; with it, a single set of
weights covers every corruption level, which is what makes one network able
to denoise t=1 and t=95 alike.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class DiffusionConfig:
    """Model configuration (requirement 3.4 defaults)."""

    vocab_size: int = 2001        # fitted vocabulary + [MASK]
    context_length: int = 128
    d_model: int = 128            # 128-256 allowed; 128 matches CPU budget
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    num_timesteps: int = 100      # T, maximum corruption level


class TimestepEmbedding(nn.Module):
    """Learned embedding of the diffusion timestep (requirement 3.2).

    One nn.Embedding row per timestep in [0, T]; index 0 is reserved for a
    clean (uncorrupted) sequence so every evaluation path has a valid code.
    The output is broadcast-added to token and positional embeddings, so
    every attention layer and MLP in the stack sees the corruption level.
    """

    def __init__(self, num_timesteps: int, d_model: int):
        super().__init__()
        if num_timesteps < 1:
            raise ValueError(f"num_timesteps must be >= 1, got {num_timesteps}")
        self.num_timesteps = num_timesteps
        self.d_model = d_model
        self.embedding = nn.Embedding(num_timesteps + 1, d_model)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: scalar or [B] long tensor in [0, num_timesteps] -> [..., d_model]."""
        if t.dtype != torch.long:
            raise TypeError(f"timesteps must be torch.long, got {t.dtype}")
        if t.numel() and (int(t.min()) < 0 or int(t.max()) > self.num_timesteps):
            raise ValueError(
                f"timesteps must lie in [0, {self.num_timesteps}], "
                f"got range {int(t.min())}..{int(t.max())}"
            )
        return self.embedding(t)
