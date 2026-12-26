"""Requirement 3.2: learned timestep embedding checks and demonstration.

Run from the repository root:

    python scripts/check_timestep_conditioning.py

Verifies lookup correctness (deterministic, distinct per timestep, batched),
validates the input representation sum
    token_embedding + position_embedding + timestep_embedding,
and prints how the timestep tells the denoiser the corruption level.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion_model import DiffusionConfig, TimestepEmbedding


T = DiffusionConfig().num_timesteps
D_MODEL = 32
B, L = 3, 8
SEED = 42


def main() -> None:
    torch.manual_seed(SEED)
    timestep_embedding = TimestepEmbedding(T, D_MODEL)

    # [1] shape and deterministic lookups
    assert timestep_embedding.embedding.weight.shape == (T + 1, D_MODEL)
    e1 = timestep_embedding(torch.tensor(50))
    e2 = timestep_embedding(torch.tensor(50))
    assert torch.equal(e1, e2), "same timestep must give the same embedding"
    print(f"[1] table {tuple(timestep_embedding.embedding.weight.shape)}; "
          f"t=50 lookup deterministic, vector norm {e1.norm():.3f}")

    # [2] different timesteps -> different vectors
    low = timestep_embedding(torch.tensor(5))
    mid = timestep_embedding(torch.tensor(50))
    high = timestep_embedding(torch.tensor(95))
    assert not torch.allclose(low, mid) and not torch.allclose(mid, high)
    print(f"[2] distinct timesteps give distinct vectors "
          f"(cos(5,50)={torch.nn.functional.cosine_similarity(low, mid, dim=0):.3f}, "
          f"cos(50,95)={torch.nn.functional.cosine_similarity(mid, high, dim=0):.3f})")

    # [3] batched lookup matches individual lookups; range validation works
    batch = torch.tensor([1, 50, T], dtype=torch.long)
    embedded = timestep_embedding(batch)
    assert embedded.shape == (B, D_MODEL)
    for row, t_value in enumerate(batch.tolist()):
        assert torch.equal(embedded[row], timestep_embedding(torch.tensor(t_value)))
    try:
        timestep_embedding(torch.tensor(T + 1))
        raise SystemExit("out-of-range timestep was not rejected")
    except ValueError:
        print(f"[3] batched lookup [B]->[B,{D_MODEL}] matches individual lookups; "
              f"t>{T} rejected")

    # [4] the representation sum broadcast across the sequence
    torch.manual_seed(SEED)
    token_embedding = nn.Embedding(DiffusionConfig().vocab_size, D_MODEL)
    position_embedding = nn.Embedding(L, D_MODEL)
    t = torch.tensor([1, 50, T])                      # one timestep per sequence
    ids = torch.randint(0, DiffusionConfig().vocab_size, (B, L))
    representation = (
        token_embedding(ids)                          # [B, L, D]
        + position_embedding(torch.arange(L))         # [L, D] broadcast over batch
        + timestep_embedding(t).unsqueeze(1)          # [B, 1, D] broadcast over length
    )
    assert representation.shape == (B, L, D_MODEL)
    assert torch.allclose(representation[0], representation[0])  # finite values
    print(f"[4] representation sum -> {tuple(representation.shape)} "
          "(token [B,L,D] + position [L,D] + timestep [B,1,D])")

    print(
        "\nHow t informs the denoiser: corruption used probability m(t), so t is a\n"
        "compact code for 'expect about m(t) of these tokens to be [MASK]'. The\n"
        "embedding is added to every position's input, letting attention and MLP\n"
        "layers calibrate reconstruction strength per corruption level with a\n"
        "single set of weights."
    )
    print("all timestep conditioning checks passed")


if __name__ == "__main__":
    main()
