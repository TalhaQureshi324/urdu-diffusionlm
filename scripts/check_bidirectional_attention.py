"""Requirement 3.1: bidirectional attention checks and demonstration.

Run from the repository root:

    python scripts/check_bidirectional_attention.py

1. Prints the five-token attention matrix of BidirectionalSelfAttention and
   contrasts it with the causal Assignment 3 matrix (zeros above the
   diagonal there, nonzero everywhere here).
2. Demonstrates direction of influence: changing a LATER visible token
   changes the output at an EARLIER (masked) position in evaluation mode --
   and shows the causal model does not have this property.
3. Verifies the padding mask: padded key columns get exactly zero weight
   and every row still sums to 1.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attention import BidirectionalSelfAttention, CausalSelfAttention


D_MODEL = 32
N_HEADS = 4
CONTEXT = 128
SEED = 42


def make_model(cls: type) -> torch.nn.Module:
    torch.manual_seed(SEED)
    model = cls(D_MODEL, N_HEADS, CONTEXT, dropout=0.1)
    return model.eval()  # evaluation mode: dropout off, deterministic


def attention_matrix(model, sequence_length: int = 5) -> torch.Tensor:
    torch.manual_seed(SEED)
    x = torch.randn(1, sequence_length, D_MODEL)
    _, weights = model(x, return_attn=True)
    return weights[0].mean(dim=0)  # average over heads -> [T, T]


def print_matrix(name: str, matrix: torch.Tensor) -> None:
    print(f"\n{name} attention matrix (heads averaged, rows = queries):")
    header = "      " + "".join(f"{c:>6}" for c in range(matrix.size(0)))
    print(header)
    for row in range(matrix.size(0)):
        cells = "".join(f"{matrix[row, col].item():>6.2f}" for col in range(matrix.size(0)))
        print(f"q{row:<4}{cells}")


def check_bidirectional_matrix(bidi: torch.Tensor, causal: torch.Tensor) -> None:
    assert bidi.shape == (5, 5)
    assert torch.all(bidi > 0), "bidirectional attention must have no zero entries"
    assert torch.allclose(bidi.sum(dim=-1), torch.ones(5), atol=1e-5), "rows must sum to 1"
    assert torch.all(causal.triu(diagonal=1) == 0), "causal matrix must be zero above diagonal"
    print("\n[1] bidirectional matrix is fully nonzero; causal matrix is triangular")


def check_later_token_affects_earlier() -> None:
    """Change the token at position 4; observe the output at masked position 2."""
    torch.manual_seed(SEED)
    base = torch.randn(1, 5, D_MODEL)
    changed = base.clone()
    changed[0, 4] = torch.randn(D_MODEL)  # a different visible token later in the sequence

    for name, cls in (("bidirectional", BidirectionalSelfAttention),
                      ("causal      ", CausalSelfAttention)):
        model = make_model(cls)
        with torch.no_grad():
            out_base = model(base)[0, 2]      # output at the earlier masked position
            out_changed = model(changed)[0, 2]
        delta = (out_base - out_changed).abs().max().item()
        affected = delta > 1e-6
        print(f"[2] {name}: max |Δoutput| at position 2 after changing position 4 "
              f"= {delta:.4f} -> {'affected' if affected else 'unaffected (future hidden)'}")
        if name.startswith("bidirectional"):
            assert affected, "a later visible token must affect an earlier masked position"
        else:
            assert not affected, "causal attention must not let later tokens affect earlier ones"


def check_padding_mask() -> None:
    model = make_model(BidirectionalSelfAttention)
    torch.manual_seed(SEED)
    x = torch.randn(2, 5, D_MODEL)
    padding = torch.zeros(2, 5, dtype=torch.bool)
    padding[0, 3:] = True   # sequence 0: positions 3, 4 are padding
    padding[1, 4:] = True   # sequence 1: position 4 is padding
    _, weights = model(x, return_attn=True, attn_padding_mask=padding)
    hidden = padding[:, None, None, :].expand_as(weights)
    assert torch.all(weights[hidden] == 0), "padded key positions must get zero weight"
    assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights[..., 0]), atol=1e-5), \
        "rows must still be a probability distribution"
    print("[3] padding mask: padded key columns get exactly 0, rows still sum to 1")


def main() -> None:
    bidi_model = make_model(BidirectionalSelfAttention)
    causal_model = make_model(CausalSelfAttention)
    bidi_matrix = attention_matrix(bidi_model)
    causal_matrix = attention_matrix(causal_model)
    print_matrix("Bidirectional", bidi_matrix)
    print_matrix("Causal (A3 baseline)", causal_matrix)
    check_bidirectional_matrix(bidi_matrix, causal_matrix)
    check_later_token_affects_earlier()
    check_padding_mask()
    print("\nall bidirectional attention checks passed")


if __name__ == "__main__":
    main()
