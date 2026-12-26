"""Requirement 2.2: plot the linear and cosine masking schedules.

Run from the repository root:

    python scripts/plot_masking_schedules.py

Writes results/masking_schedules.png and results/masking_schedule_values.csv,
and prints the schedule values at the evaluation points plus the explanation
of one-shot scheduled corruption vs repeatedly applying masking.
"""

import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from schedules import mask_prob


T = 100
RESULTS_DIR = Path("results")
REPEATED_STEP = 0.02  # per-application probability for the repeated-masking reference


def repeated_masking(t: torch.Tensor, step: float = REPEATED_STEP) -> torch.Tensor:
    """Masked fraction after applying a fixed-step mask t times: 1-(1-p)^t."""
    return 1.0 - (1.0 - step) ** t


def main() -> None:
    t = torch.arange(0, T + 1, dtype=torch.float64)
    linear = mask_prob("linear", t, T)
    cosine = mask_prob("cosine", t, T)
    repeated = repeated_masking(t)

    RESULTS_DIR.mkdir(exist_ok=True)
    with (RESULTS_DIR / "masking_schedule_values.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "linear", "cosine", f"repeated_step_{REPEATED_STEP}"])
        writer.writerows(
            [int(tv), f"{lv:.6f}", f"{cv:.6f}", f"{rv:.6f}"]
            for tv, lv, cv, rv in zip(t.tolist(), linear.tolist(), cosine.tolist(), repeated.tolist())
        )

    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.plot(t, linear, label="linear  m(t) = t/T", linewidth=2)
    axis.plot(t, cosine, label="cosine  m(t) = 1 - cos²(πt/2T)", linewidth=2)
    axis.plot(t, repeated, "--", color="grey", alpha=0.8,
              label=f"repeated masking p={REPEATED_STEP} applied t times")
    for level in (25, 50, 75):
        axis.axvline(level, color="black", linewidth=0.5, alpha=0.25)
    axis.set_xlabel("timestep t")
    axis.set_ylabel("corruption probability m(t)")
    axis.set_title(f"Masking schedules (T = {T})")
    axis.set_xlim(0, T)
    axis.set_ylim(-0.02, 1.02)
    axis.grid(alpha=0.3)
    axis.legend(loc="upper left", fontsize=9)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "masking_schedules.png", dpi=150)

    print(f"wrote {RESULTS_DIR / 'masking_schedules.png'} and masking_schedule_values.csv")
    print("\n   t | linear | cosine")
    for level in (0, 25, 50, 75, 100):
        print(f"{level:>4} | {linear[level]:.3f}  | {cosine[level]:.3f}")

    print(
        "\nOne-shot vs repeated masking:\n"
        "Our forward process samples one timestep t and corrupts every eligible\n"
        "token exactly once with probability m(t), so the corruption level is\n"
        "known and exact for each training example. Repeatedly applying a small\n"
        "per-step mask p composes to 1-(1-p)^t: a sigmoid-shaped curve that\n"
        "cannot hit arbitrary target levels directly, needs t sequential steps\n"
        "to reach the same spread, and re-draws masks over already masked\n"
        "positions (masking is idempotent - a token stays [MASK] once hidden),\n"
        "so the effective schedule is an emergent compound rather than a chosen\n"
        "function of t."
    )


if __name__ == "__main__":
    main()
