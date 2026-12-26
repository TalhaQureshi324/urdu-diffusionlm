"""Masking schedules mapping a timestep t to a corruption probability m(t)
(requirement 2.2).

The forward diffusion of this assignment is one-shot: for a sampled t,
every eligible token is masked independently with probability m(t) in a
single step. Two schedules are implemented:

    linear   m(t) = t / T
    cosine   m(t) = 1 - cos^2(pi * t / (2T))

Both satisfy m(0) = 0 (clean sequence) and m(T) = 1 (fully masked). The
cosine curve rises faster in the low-t region and flattens near T, which
concentrates training signal on the moderate corruption levels where
reconstruction quality matters most for generation.
"""

import math

import torch


def linear_schedule(t, T):
    """m(t) = t / T."""
    t = _validated_t(t, T)
    return t / T


def cosine_schedule(t, T):
    """m(t) = 1 - cos^2(pi * t / (2T))."""
    t = _validated_t(t, T)
    return 1.0 - torch.cos(math.pi * t / (2 * T)) ** 2


SCHEDULES = {"linear": linear_schedule, "cosine": cosine_schedule}


def _validated_t(t, T):
    tensor = torch.as_tensor(t, dtype=torch.float64)
    if torch.any((tensor < 0) | (tensor > T)):
        raise ValueError(f"timesteps must lie in [0, {T}], got {t}")
    return tensor


def mask_prob(name: str, t, T):
    """Corruption probability m(t) under the named schedule.

    ``t`` may be a scalar or a tensor (e.g. one timestep per sequence); the
    result has the same shape.
    """
    try:
        schedule = SCHEDULES[name]
    except KeyError:
        raise ValueError(f"unknown schedule {name!r}; expected one of {sorted(SCHEDULES)}")
    m = schedule(t, T)
    if torch.any((m < 0) | (m > 1)):
        raise ValueError(f"schedule {name!r} produced probabilities outside [0, 1]")
    return m
