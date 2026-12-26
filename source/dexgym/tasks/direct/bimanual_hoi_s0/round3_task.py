"""Reference-bound training-only orientation schedule for the Round 3 pilot."""

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class OrientationCurriculum:
    """Relax the orientation stop on audited infeasible frames early, then return to the normal rule.

    Before ``anneal_start`` the limit is ``start_degrees`` for ``start_persistence`` controls. It moves
    linearly to ``end_degrees``/``end_persistence`` (the normal 90 degrees for 10 controls) by
    ``anneal_end``, after which audited frames are judged exactly like every other frame.
    """

    start_degrees: float = 120.
    start_persistence: int = 15
    end_degrees: float = 90.
    end_persistence: int = 10
    anneal_start: int = 500
    anneal_end: int = 4000

    def __post_init__(self):
        if not (0 <= self.anneal_start < self.anneal_end and self.start_degrees >= self.end_degrees > 0
                and self.start_persistence >= self.end_persistence >= 1):
            raise ValueError("The orientation curriculum must anneal from a looser to the normal rule")

    def at(self, iteration):
        progress = min(max((iteration - self.anneal_start) / (self.anneal_end - self.anneal_start), 0.), 1.)
        degrees = self.start_degrees + (self.end_degrees - self.start_degrees) * progress
        persistence = round(self.start_persistence + (self.end_persistence - self.start_persistence) * progress)
        return degrees, persistence


class OrientationRelaxation:
    """Device-resident relaxed limits for audited frames; updated in place so captured graphs see them."""

    def __init__(self, active, curriculum=None):
        self.active = active
        self.curriculum = curriculum
        degrees, persistence = (150., 20) if curriculum is None else curriculum.at(0)
        self.radians = torch.tensor(math.radians(degrees), dtype=torch.float32, device=active.device)
        self.persistence = torch.tensor(persistence, dtype=torch.long, device=active.device)

    def set_iteration(self, iteration):
        if self.curriculum is None:
            return
        degrees, persistence = self.curriculum.at(iteration)
        self.radians.fill_(math.radians(degrees))
        self.persistence.fill_(persistence)

    def limits(self):
        return round(math.degrees(float(self.radians)), 3), int(self.persistence)


def _check_collision_model(archive, reference):
    """Masks audited before the hard-shell variant carry no asset id and belong to the 165-part scene."""
    from .assets import REMOTE_CONTROL_ASSET_ID, load_remote_control_asset

    if reference.object_asset_id != REMOTE_CONTROL_ASSET_ID:
        return
    audited = str(archive["asset_id"]) if "asset_id" in archive else REMOTE_CONTROL_ASSET_ID
    if audited != load_remote_control_asset().asset_id:
        raise ValueError("Round 3 audit mask was measured on another Remote Controller collision model")


def load_orientation_schedule(path, reference, device, curriculum=None):
    with np.load(path, allow_pickle=False) as archive:
        mask = archive["infeasible_mask"]
        if str(archive["reference_sha256"]) != reference.sha256:
            raise ValueError("Round 3 audit mask belongs to a different reference")
        _check_collision_model(archive, reference)
    if mask.shape != (reference.num_states,) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected a nonempty per-reference-state boolean mask")
    active = mask.copy()
    for offset in range(1, 21):
        active[offset:] |= mask[:-offset]
    return OrientationRelaxation(torch.as_tensor(active, device=device), curriculum)


def load_contact_schedule(path, reference, device):
    with np.load(path, allow_pickle=False) as archive:
        mask = archive["infeasible_mask"]
        regions = archive["human_near_regions"]
        if str(archive["reference_sha256"]) != reference.sha256:
            raise ValueError("Round 3 contact schedule belongs to a different reference")
        _check_collision_model(archive, reference)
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


def orientation_limits(relaxation, cursor, normal_radians, normal_steps):
    if hasattr(relaxation, "limits_at"):  # per-phase tolerance (supermimic/competence.py)
        return relaxation.limits_at(cursor, normal_radians, normal_steps)
    if not isinstance(relaxation, OrientationRelaxation):
        relaxation = OrientationRelaxation(relaxation)
    relaxed = relaxation.active[cursor]
    return (
        torch.where(relaxed, relaxation.radians, normal_radians),
        torch.where(relaxed, relaxation.persistence, normal_steps),
    )
