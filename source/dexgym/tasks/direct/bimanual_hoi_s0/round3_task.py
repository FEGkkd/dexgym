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


def load_contact_schedule(path, reference, device):
    with np.load(path, allow_pickle=False) as archive:
        mask = archive["infeasible_mask"]
        regions = archive["human_near_regions"]
        if str(archive["reference_sha256"]) != reference.sha256:
            raise ValueError("Round 3 contact schedule belongs to a different reference")
    if regions.shape != (reference.num_states, 2, 6) or regions.dtype != np.bool_:
        raise ValueError("Expected boolean human contact intent per hand region")
    return torch.as_tensor(mask, device=device), torch.as_tensor(regions & mask[:, None, None], device=device)


def guidance(geometry, state, cursor, contact_schedule):
    mask, human = contact_schedule
    selected = human[cursor]
    # Signed visual distances are used symmetrically around the surface.
    points = torch.cat((state.hand_points[..., 4::4, :], state.hand_points[..., :1, :]), dim=-2)
    distance = geometry.landmark_distances(points, state.object_pose)
    attraction = (torch.exp(-distance.abs() / .005) * selected).sum((-2, -1))
    attraction = .1 * attraction / selected.sum((-2, -1)).clamp_min(1)
    return mask[cursor], attraction


def orientation_limits(active, cursor, normal_radians, normal_steps):
    relaxed = active[cursor]
    return (
        torch.where(relaxed, math.radians(150.), normal_radians),
        torch.where(relaxed, 20, normal_steps),
    )
