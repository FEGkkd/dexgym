"""Differentiable "at least N fingers per hand on the object" bonus for Cube1 tracking.

A finger counts as touching when its closest landmark (joint anchors and fingertip site) is within
``threshold_m`` of the object surface, softened by a sigmoid so imagination can differentiate it.
Landmarks sit inside the finger, so a touching finger reads roughly its own radius. At 10 mm the count
recovers 81% of reference touches (robot gap <= 2 mm) at 93% precision, and 79% of solver contacts.
"""

from dataclasses import asdict, dataclass

import torch

from .extremes import smallest


@dataclass(frozen=True)
class FingerContactConfig:
    weight: float = .1
    min_fingers: float = 2.
    threshold_m: float = .010
    softness_m: float = .002

    def to_dict(self):
        return asdict(self)


def soft_finger_count(geometry, hand_points, object_pose, config):
    distance = geometry.landmark_distances(hand_points, object_pose)  # (..., 2, 21)
    nearest = smallest(distance[..., 1:].unflatten(-1, (5, 4)))
    return torch.sigmoid((config.threshold_m - nearest) / config.softness_m).sum(-1)  # (..., 2)


class FingerContactBonus:
    def __init__(self, geometry, reference, device, config=FingerContactConfig()):
        self.geometry, self.config = geometry, config
        points = torch.as_tensor(reference.hand_points_ref, dtype=torch.float32, device=device)
        pose = torch.as_tensor(reference.object_pose_ref, dtype=torch.float32, device=device)
        with torch.no_grad():
            reference_count = soft_finger_count(geometry, points, pose, config)
        # Never ask for more fingers than the reference itself places on the block.
        self.target = reference_count.clamp_max(config.min_fingers).clamp_min(.5)
        # Optional extra per-frame, per-hand weight (frames x 2), e.g. left-hand support during a regrasp.
        self.boost = None
        self.engagement = None  # HandEngagement: a free hand is asked to stay off the object instead

    def set_boost(self, first, last, hand, weight):
        boost = torch.zeros_like(self.target)
        boost[first:last + 1, hand] = weight
        self.boost = boost

    def __call__(self, state, cursor):
        count = soft_finger_count(self.geometry, state.hand_points, state.object_pose, self.config)
        per_hand = (count / self.target[cursor]).clamp_max(1.)
        if self.engagement is not None:
            engaged = self.engagement.at(cursor)
            per_hand = engaged * per_hand + (1. - engaged) * (1. - count.clamp_max(1.))
        bonus = self.config.weight * per_hand.mean(-1)
        if self.boost is not None:
            bonus = bonus + (self.boost[cursor] * per_hand).sum(-1)
        phase = torch.zeros_like(bonus, dtype=torch.bool)
        return phase, bonus
