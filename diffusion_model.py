"""Diffusion Transformer for Urdu DiffusionLM (Member 2).

Requirement 3.2: the learned timestep embedding. Requirement 3.3: the full
assembly -- bidirectional attention blocks with MLPs, LayerNorm and residual
connections (pre-LayerNorm, as in Assignment 3), a final LayerNorm and a
vocabulary projection. Requirement 3.4: DiffusionConfig carries the handout
defaults; see scripts/check_diffusion_model.py for the shape trace
[B, L] -> [B, L, D] -> [B, L, V] and the hardware-driven choice of d_model.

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

from attention import BidirectionalSelfAttention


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


class MLP(nn.Module):
    """Position-wise feed-forward: Linear -> GELU -> Linear -> dropout."""

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.act = nn.GELU()
        self.proj = nn.Linear(4 * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.proj(self.act(self.fc(x))))


class DiffusionBlock(nn.Module):
    """Pre-LayerNorm block: x + attn(ln(x)) then x + mlp(ln(x)).

    Attention is bidirectional (requirement 3.1) and already applies
    residual dropout internally, so no extra dropout follows it here.
    """

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = BidirectionalSelfAttention(
            config.d_model, config.n_heads, config.context_length, config.dropout
        )
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config.d_model, config.dropout)

    def forward(self, x, attn_padding_mask=None):
        x = x + self.attn(self.ln_1(x), attn_padding_mask=attn_padding_mask)
        return x + self.mlp(self.ln_2(x))


class DiffusionTransformer(nn.Module):
    """Bidirectional denoiser: corrupted tokens in, vocabulary logits out.

    forward(ids, timesteps, attn_padding_mask=None) takes long tensors
    ids [B, L] and timesteps [B] (one per sequence) and returns raw logits
    [B, L, vocab_size]: the predicted original token at every position,
    visible or masked. Weights are randomly initialized (requirement 3.3);
    nothing is loaded from the Assignment 3 GPT checkpoint.
    """

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.timestep_embedding = TimestepEmbedding(config.num_timesteps, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(DiffusionBlock(config) for _ in range(config.n_layers))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        for block in self.blocks:
            std = 0.02 / math.sqrt(2 * config.n_layers)
            nn.init.normal_(block.attn.out_proj.weight, std=std)
            nn.init.normal_(block.mlp.proj.weight, std=std)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        ids: torch.Tensor,
        timesteps: torch.Tensor,
        attn_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ids.dim() != 2:
            raise ValueError(f"expected ids [B, L], got {tuple(ids.shape)}")
        if ids.is_floating_point():
            raise TypeError(f"ids must be an integer tensor, got {ids.dtype}")
        L = ids.size(1)
        if L > self.config.context_length:
            raise ValueError(
                f"sequence length {L} exceeds context_length {self.config.context_length}"
            )
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab_size):
            raise ValueError(
                f"token IDs must be in 0..{self.config.vocab_size - 1}, got range "
                f"{int(ids.min())}..{int(ids.max())}"
            )

        B = ids.size(0)
        timesteps = timesteps.to(ids.device)
        if timesteps.dim() == 0:
            timesteps = timesteps.expand(B)
        if timesteps.shape != (B,):
            raise ValueError(f"expected timesteps [{B}], got {tuple(timesteps.shape)}")

        positions = torch.arange(L, device=ids.device)
        x = (
            self.token_embedding(ids)                      # [B, L, D]
            + self.position_embedding(positions)           # [L, D]
            + self.timestep_embedding(timesteps).unsqueeze(1)  # [B, 1, D]
        )
        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x, attn_padding_mask=attn_padding_mask)
        x = self.ln_f(x)
        return self.lm_head(x)                             # [B, L, V]

    def num_parameters(self, trainable_only=True):
        return sum(
            p.numel() for p in self.parameters() if p.requires_grad or not trainable_only
        )


def save_checkpoint(path, model, tokenizer_sha256, step, val_loss):
    torch.save(
        {
            "model_config": asdict(model.config),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "tokenizer_sha256": tokenizer_sha256,
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = DiffusionTransformer(DiffusionConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint
