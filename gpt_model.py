"""Decoder-only GPT for Urdu MiniGPT (Member 3).

Each block is pre-LayerNorm: x = x + attention(ln_1(x)) followed by
x = mlp(ln_2(x)) + x. A final LayerNorm feeds the vocabulary projection.
CausalSelfAttention is imported from attention.py and already applies
residual dropout, so the block adds no further dropout after attention.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from attention import CausalSelfAttention


@dataclass
class GPTConfig:
    vocab_size: int = 2000
    context_length: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1


class MLP(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.act = nn.GELU()
        self.proj = nn.Linear(4 * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.proj(self.act(self.fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(
            config.d_model, config.n_heads, config.context_length, config.dropout
        )
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config.d_model, config.dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    """Learned token + position embeddings, pre-LN blocks, LM head.

    model(ids) takes torch.long ids [B, T] with T <= context_length and
    returns raw logits [B, T, vocab_size].
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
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

    def forward(self, ids):
        if ids.dim() != 2:
            raise ValueError(f"expected ids [B, T], got {tuple(ids.shape)}")
        if ids.is_floating_point():
            raise TypeError(f"ids must be an integer tensor, got {ids.dtype}")
        T = ids.size(1)
        if T > self.config.context_length:
            raise ValueError(
                f"sequence length {T} exceeds context_length "
                f"{self.config.context_length}; crop the input to the last "
                f"{self.config.context_length} tokens"
            )
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab_size):
            raise ValueError(
                f"token IDs must be in 0..{self.config.vocab_size - 1}, got range "
                f"{int(ids.min())}..{int(ids.max())}"
            )

        positions = torch.arange(T, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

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
    model = GPT(GPTConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint
