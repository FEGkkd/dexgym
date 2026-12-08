"""Reference-bound training-only orientation schedule for the Round 3 pilot."""

import math

import numpy as np
import torch


def load_orientation_schedule(path, reference, device):
    with np.load(path, allow_pickle=False) as archive:
        mask = archive["infeasible_mask"]
        if str(archive["reference_sha256"]) != reference.sha256:
            raise ValueError("Round 3 audit mask belongs to a different reference")
    if mask.shape != (reference.num_states,) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected a nonempty per-reference-state boolean mask")
    active = mask.copy()
    for offset in range(1, 21):
        active[offset:] |= mask[:-offset]
    return torch.as_tensor(active, device=device)


def orientation_limits(active, cursor, normal_radians, normal_steps):
    relaxed = active[cursor]
    return (
        torch.where(relaxed, math.radians(150.), normal_radians),
        torch.where(relaxed, 20, normal_steps),
    )
