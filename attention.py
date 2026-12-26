"""Multi-head self-attention for the Urdu language models (Member 2).

Built only from nn.Linear, nn.Dropout, matmul and softmax. No built-in
attention or Transformer modules are used.

CausalSelfAttention is the Assignment 3 decoder attention: a lower
triangular mask hides future keys. BidirectionalSelfAttention (requirement
3.1) is the diffusion denoiser's attention: the causal restriction is
removed so every position can see both directions, while an optional
[B, T] key padding mask still hides padded positions in both classes.

Shapes (B = batch, T = sequence length, D = d_model, H = n_heads, hd = D / H):

    x                        [B, T, D]
    q_proj / k_proj / v_proj [B, T, D]
    split_heads -> Q, K, V   [B, H, T, hd]
    scores = Q K^T / sqrt(hd)[B, H, T, T]
    causal mask (-inf above the diagonal), softmax over keys
    weights                  [B, H, T, T]
    weights @ V              [B, H, T, hd]
    merge_heads (concat)     [B, T, D]
    out_proj                 [B, T, D]

LayerNorm and the residual add are NOT done here; the GPT decoder block
(model.py) does `x = x + attention(ln_1(x))`. Residual dropout IS applied
here, so the block should not add another dropout after this module.
"""

import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """Masked multi-head self-attention for a decoder-only language model.

    Args:
        d_model: embedding dimension D. Must be divisible by n_heads.
        n_heads: number of attention heads H. Each head has D / H features.
        context_length: maximum sequence length; size of the causal mask.
        dropout: dropout on the attention weights and on the output.
        bias: whether the Q/K/V/output projections use a bias.
    """

    def __init__(self, d_model, n_heads, context_length, dropout=0.1, bias=True):
        super().__init__()
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.context_length = context_length
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Separate projections so Q, K and V map one-to-one onto the maths.
        # All heads share each Linear: head h uses output features
        # [h * head_dim, (h + 1) * head_dim).
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Lower-triangular boolean mask: True where query i may attend to key j
        # (j <= i). A buffer moves with .to(device) but is never trained.
        # Not persistent: it is rebuilt from context_length, so checkpoints
        # do not need to store it.
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer(
            "causal_mask", mask.view(1, 1, context_length, context_length), persistent=False
        )

        # Set save_attn = True to keep the last attention weights (detached) in
        # last_attn, e.g. to plot a trained model's attention without changing
        # the GPT forward signature.
        self.save_attn = False
        self.last_attn = None

    def split_heads(self, x):
        """[B, T, D] -> [B, H, T, hd]."""
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def merge_heads(self, x):
        """[B, H, T, hd] -> [B, T, D] (concatenates the heads)."""
        B, H, T, hd = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * hd)

    def attention_scores(self, q, k):
        """Scaled dot products: [B, H, T, hd] x [B, H, T, hd] -> [B, H, T, T]."""
        return (q @ k.transpose(-2, -1)) * self.scale

    def apply_causal_mask(self, scores):
        """Set scores for future keys (j > i) to -inf, so softmax gives exactly 0."""
        T = scores.size(-1)
        allowed = self.causal_mask[:, :, :T, :T]
        return scores.masked_fill(~allowed, float("-inf"))

    def apply_key_padding_mask(self, scores, attn_padding_mask):
        """Set scores at padded key positions to -inf so softmax gives exactly 0.

        attn_padding_mask: [B, T] bool tensor, True at padded positions, or
        None. Only keys are masked, so every query row still sees at least
        the non-padded tokens of its sequence (each sequence must have at
        least one visible token).
        """
        if attn_padding_mask is None:
            return scores
        if attn_padding_mask.dim() != 2 or attn_padding_mask.shape[1] != scores.size(-1):
            raise ValueError(
                f"attn_padding_mask must be [B, T] with T={scores.size(-1)}, "
                f"got {tuple(attn_padding_mask.shape)}"
            )
        return scores.masked_fill(attn_padding_mask[:, None, None, :].to(scores.device), float("-inf"))

    def mask_scores(self, scores, attn_padding_mask):
        """Combine the causal restriction with any key padding mask."""
        scores = self.apply_causal_mask(scores)
        return self.apply_key_padding_mask(scores, attn_padding_mask)

    def forward(self, x, return_attn=False, attn_padding_mask=None):
        """x: [B, T, D] -> [B, T, D].

        If return_attn is True, also returns the attention weights
        [B, H, T, T] (softmax output, before attention dropout).
        attn_padding_mask optionally hides padded key positions.
        """
        if x.dim() != 3 or x.size(-1) != self.d_model:
            raise ValueError(f"expected input [B, T, {self.d_model}], got {tuple(x.shape)}")
        T = x.size(1)
        if T > self.context_length:
            raise ValueError(
                f"sequence length {T} exceeds context_length {self.context_length}; "
                "crop the input to the last context_length tokens"
            )

        q = self.split_heads(self.q_proj(x))  # [B, H, T, hd]
        k = self.split_heads(self.k_proj(x))  # [B, H, T, hd]
        v = self.split_heads(self.v_proj(x))  # [B, H, T, hd]

        scores = self.mask_scores(self.attention_scores(q, k), attn_padding_mask)  # [B, H, T, T]
        weights = torch.softmax(scores, dim=-1)  # normalise over key positions
        if self.save_attn:
            self.last_attn = weights.detach()

        # Dropout comes after softmax: masked weights are already exactly 0
        # and dropout can only zero more of them, never un-mask a hidden key.
        heads = self.attn_dropout(weights) @ v  # [B, H, T, hd]
        out = self.resid_dropout(self.out_proj(self.merge_heads(heads)))  # [B, T, D]

        if return_attn:
            return out, weights
        return out

    def extra_repr(self):
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads}, "
            f"head_dim={self.head_dim}, context_length={self.context_length}"
        )


class BidirectionalSelfAttention(CausalSelfAttention):
    """Assignment 3 attention with the causal restriction removed (req. 3.1).

    The projections, head splitting, scaling and dropout are inherited from
    CausalSelfAttention; only the masking differs: every query may attend to
    every visible key in both directions, while padded positions stay
    hidden through the same key padding mask. The diffusion denoiser needs
    this because a masked position must gather context from tokens on both
    of its sides. The inherited causal mask buffer is simply never applied.
    """

    def mask_scores(self, scores, attn_padding_mask):
        """No causal restriction; keep only the padding mask."""
        return self.apply_key_padding_mask(scores, attn_padding_mask)
