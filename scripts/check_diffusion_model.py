"""Requirements 3.3/3.4: model assembly checks and the tensor shape trace.

Run from the repository root:

    python scripts/check_diffusion_model.py

Builds the DiffusionTransformer from the handout defaults (context 128,
d_model 128, 4 heads, 4 blocks, dropout 0.1, T = 100) with randomly
initialized weights, traces [B, L] -> [B, L, D] -> [B, L, V], verifies the
random init and the padding-mask path, and prints the hardware
justification for d_model.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corruption import corrupt
from diffusion_model import DiffusionConfig, DiffusionTransformer
from schedules import mask_prob
from sequences import sample_windows
from tokenizer import UrduTokenizer


TOKENIZER_PATH = Path("artifacts/tokenizer/tokenizer.model")
SEED = 42


def main() -> None:
    tokenizer = UrduTokenizer.load(TOKENIZER_PATH)
    config = DiffusionConfig(vocab_size=tokenizer.extended_vocab_size)
    torch.manual_seed(SEED)
    model = DiffusionTransformer(config)
    print(f"[1] config: L={config.context_length}, D={config.d_model}, "
          f"H={config.n_heads}, blocks={config.n_layers}, dropout={config.dropout}, "
          f"T={config.num_timesteps}, V={config.vocab_size}")
    print(f"    randomly initialized weights: {model.num_parameters():,} parameters")

    # --- Shape trace: [B, L] -> [B, L, D] -> [B, L, V] --------------------
    torch.manual_seed(SEED)
    B, L = 4, config.context_length
    ids = torch.randint(0, config.vocab_size - 1, (B, L))  # exclude [MASK] from clean input
    timesteps = torch.tensor([10, 40, 70, 100])
    embedding_sum = (
        model.token_embedding(ids)
        + model.position_embedding(torch.arange(L))
        + model.timestep_embedding(timesteps).unsqueeze(1)
    )
    print(f"[2] ids {tuple(ids.shape)} -> embedding sum {tuple(embedding_sum.shape)}")
    x = model.embedding_dropout(embedding_sum)
    for index, block in enumerate(model.blocks):
        x = block(x)
        print(f"    block {index}: {tuple(x.shape)}")
    with torch.no_grad():
        logits = model(ids, timesteps)
    assert logits.shape == (B, L, config.vocab_size)
    assert torch.isfinite(logits).all()
    print(f"[3] final LayerNorm + vocab projection -> logits {tuple(logits.shape)} "
          "= [B, L, V]")

    # --- Predictions on a real corrupted batch (untrained model) ----------
    corrupted, targets, mask = corrupt(ids, float(mask_prob("linear", 50, config.num_timesteps)),
                                       tokenizer, torch.Generator().manual_seed(SEED))
    model.eval()  # deterministic forward passes: dropout off
    with torch.no_grad():
        predictions = model(corrupted, torch.full((B,), 50, dtype=torch.long)).argmax(-1)
    hit = (predictions == targets) & mask
    print(f"[4] untrained reconstruction at t=50: {int(hit.sum())}/{int(mask.sum())} "
          f"masked positions hit by chance (~{100 / config.vocab_size:.2f}% expected)")

    # --- Padding-mask path: padding must not leak -------------------------
    short = ids[0, :32]
    filler = torch.zeros(config.context_length - 32, dtype=torch.long)
    padded = torch.cat([short, filler]).unsqueeze(0)
    padding = torch.zeros(1, config.context_length, dtype=torch.bool)
    padding[0, 32:] = True
    with torch.no_grad():
        alone = model(short.unsqueeze(0), torch.tensor([50]))
        with_pad = model(padded, torch.tensor([50]), attn_padding_mask=padding)
        without_pad = model(padded, torch.tensor([50]))
    assert torch.allclose(alone, with_pad[:, :32], atol=1e-5), \
        "padding must not influence visible positions when masked"
    assert not torch.allclose(alone, without_pad[:, :32], atol=1e-4), \
        "without the mask, padding would leak into visible positions"
    print("[5] padding mask: logits at visible positions identical with/without "
          "padding present (mask hides it); unmasked padding leaks (control)")

    # --- Hardware justification -------------------------------------------
    print(
        "\nHardware justification (3.4): d_model=128 (not 256) keeps the 1.3M\n"
        "parameter model trainable on this machine's CPU-only torch build with\n"
        "context 128 and batch 32; heads=4 and blocks=4 follow the handout\n"
        "defaults. On a CUDA GPU, d_model=256 fits comfortably and would be the\n"
        "first knob to raise."
    )
    print("all diffusion model checks passed")


if __name__ == "__main__":
    main()
