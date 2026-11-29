"""Direct human-motion target and common signed-FK realization for S0-5."""

from collections import namedtuple
from typing import NamedTuple

import torch

from ...hand2_cube_supermimic.rotations import mv
from ..v1.rmb.human_motion_features import robot_motion_features, robot_proxy_wrist
from ..v1.task.env import ResidualTask
from ..v1.task.geometry import ResidualKinematics, pose9
from ..v1.task.intent_candidate import (
    IndependentGoalMask, IndependentIntentReward, IntentObservationBuilder, RelativeIntent, valid_pair,
)
from ..v1.task.observation import CausalHistory, TargetFrame, _masked, _triple
from ..v1.task.reward import Reward, distance, similarity


# Shape, number of coordinates per item, scale in Actor input, reward bands in
# the stored feature's units. These fields use explicit whole-item masks.
DETAIL = {
    "local_landmark_normalized_xyz": ((2, 5, 4), 3, 1., (.15, .04, .015)),
    "tip_pair_xyz": ((2, 10), 3, .1, (.02, .005, .002)),
    "pinch_aperture": ((2, 4), 1, 1., (.15, .04, .015)),
    "pinch_normalized_xyz": ((2, 4), 3, 1., (.15, .04, .015)),
    "finger_direction": ((2, 5, 3), 3, 1., (.35, .12, .04)),
    "joint_bend": ((2, 5, 2), 1, 1., (.35, .12, .04)),
    "aperture": ((2, 10), 1, 1., (.15, .04, .015)),
    "wrist_separation": ((), 1, .1, (.02, .005, .002)),
    "cross_normalized_xyz": ((5, 5), 3, 1., (.1, .03, .01)),
    "cross_aperture": ((5, 5), 1, 1., (.1, .03, .01)),
}
MotionDetail = namedtuple("MotionDetail", DETAIL)
CandidateTarget = namedtuple("CandidateTarget", (*TargetFrame._fields, "nominal_geometry"))


class MotionGeometry(NamedTuple):
    wrist: torch.Tensor
    rotation: torch.Tensor
    local: torch.Tensor
    tips: torch.Tensor
    pinch: torch.Tensor
    cross: torch.Tensor
    relative: RelativeIntent
    geometry_mask: IndependentGoalMask
    detail: MotionDetail
    detail_mask: MotionDetail


def feature_geometry(fields):
    """Freeze the features consumed by both Actor and reward, including validity."""
    core = ("wrist_xyz", "wrist_rotation", "local_landmark_xyz", "world_tip_xyz", "pinch_xyz", "cross_xyz")
    values = [fields[name] for name in core]
    masks = [fields[f"{name}_mask"] for name in core]
    wrist, rotation, local, tips, pinch, cross = masks
    relative = RelativeIntent(fields["relative_wrist_xyz"], fields["relative_wrist_rotation"])
    geometry_mask = IndependentGoalMask(wrist, rotation, tips, local, pinch, cross,
                                        fields["relative_wrist_xyz_mask"], fields["relative_wrist_rotation_mask"])
    detail = MotionDetail(*(fields[name] for name in DETAIL))
    detail_mask = MotionDetail(*(fields[f"{name}_mask"] for name in DETAIL))
    return MotionGeometry(*values, relative, geometry_mask, detail, detail_mask)


class DirectKinematics(ResidualKinematics):
    """Apply the same feature extractor to measured and nominal signed FK."""

    def __init__(self, robot, calibration):
        super().__init__(robot)
        for name in ("proxy_from_model_palm", "model_palm_from_hand", "hand_scale_m", "pair_scale_m"):
            self.register_buffer(name, torch.as_tensor(calibration[name], dtype=torch.float32))

    def forward(self, q):
        tree = self.tree
        positions, rotations = tree.body_frames(q)
        sites = positions[:, tree.site_bodies] + mv(rotations[:, tree.site_bodies], tree.site_offset)
        tips = sites[:, 2:].reshape(-1, 2, 5, 3)
        anchors = positions[:, tree.anchor_bodies] + mv(rotations[:, tree.anchor_bodies], tree.anchor_offsets)
        points = torch.cat((anchors.reshape(-1, 2, 5, 3, 3), tips.unsqueeze(-2)), dim=-2)
        palm = positions[:, tree.wrist_bodies]
        palm_rotation = rotations[:, tree.wrist_bodies]
        local = mv(palm_rotation[:, :, None, None].transpose(-1, -2), points - palm[:, :, None, None])
        proxy, proxy_rotation = robot_proxy_wrist(palm, palm_rotation, self.proxy_from_model_palm)
        return feature_geometry(robot_motion_features(
            proxy, proxy_rotation, local, tips, model_palm_from_hand=self.model_palm_from_hand,
            hand_scale_m=self.hand_scale_m, pair_scale_m=self.pair_scale_m,
        ))


def _frame_fields(geometry):
    """Actor-visible nominal geometry in the same order and units as feedback."""
    mask = geometry.geometry_mask
    wrist = pose9(geometry.wrist / .1, geometry.rotation)
    relative = pose9(geometry.relative.position / .1, geometry.relative.rotation)
    return (
        _masked(wrist[..., :3], mask.wrist_position), _masked(wrist[..., 3:], mask.wrist_orientation),
        _masked(geometry.tips / .1, mask.tips), _masked(geometry.local / .1, mask.local),
        _masked(geometry.pinch / .1, mask.pinch), _masked(geometry.cross / .1, mask.cross),
        _masked(relative[..., :3], mask.relative_position), _masked(relative[..., 3:], mask.relative_orientation),
        *mask,
    )


class DirectObservationBuilder(IntentObservationBuilder):
    """Current target/nominal/FK plus at most four same-generation valid past frames."""

    def __init__(self):
        super().__init__()
        nominal_coordinates = 18 + 30 + 120 + 24 + 75 + 9
        nominal_masks = 2 + 2 + 10 + 40 + 8 + 25 + 1 + 1
        self.frame_dim += nominal_coordinates + nominal_masks
        for shape, coordinates, _, _ in DETAIL.values():
            item_count = torch.Size(shape).numel()
            self.frame_dim += item_count * (6 * coordinates + 3)

    def forward(self, feedback, target, memory):
        base = super().forward(feedback, target, memory)
        actual, goal, nominal = feedback.geometry, target.geometry, target.nominal_geometry
        allowed = feedback.age_known & target.permitted & target.nominal_valid[:, 0] & memory.servo_valid
        features = list(_frame_fields(nominal))
        for name, (_, _, scale, _) in DETAIL.items():
            a, t, n = (getattr(item.detail, name) for item in (actual, goal, nominal))
            am, tm, nm = (getattr(item.detail_mask, name) for item in (actual, goal, nominal))
            am = am & allowed.reshape((-1,) + (1,) * (am.ndim - 1))
            features.extend((*_triple(a, t, am, tm, scale), _masked(n / scale, nm),
                             _masked((t - n) / scale, tm & nm), _masked((n - a) / scale, nm & am), am, tm, nm))
        packed = torch.cat((base[:, :-1], *(value.flatten(1) if value.ndim > 1 else value[:, None]
                                            for value in features), base[:, -1:]), dim=-1)
        if packed.shape[-1] != self.frame_dim:
            raise RuntimeError(f"Direct-motion Actor frame expected {self.frame_dim}, got {packed.shape[-1]}")
        return torch.where(allowed[:, None], packed, 0.)


class DirectMotionReward(IndependentIntentReward):
    """Retain physical direct-intent terms and score scale-normalized shape."""

    def __call__(self, evaluated, velocity, actual, actual_v, target, residual, previous, earlier, scale,
                 previous_valid, earlier_valid, projected, clearance, valid, *, soft=False):
        base = super().__call__(evaluated, velocity, actual, actual_v, target, residual, previous, earlier, scale,
                                previous_valid, earlier_valid, projected, clearance, valid, soft=soft)
        utility = torch.zeros_like(base.value)
        available = torch.zeros_like(base.value)
        scores = {}
        for name, (_, width, _, bands) in DETAIL.items():
            a = getattr(evaluated.detail, name)
            b = getattr(target.geometry.detail, name)
            mask = getattr(evaluated.detail_mask, name) & getattr(target.geometry.detail_mask, name)
            if name in ("pinch_aperture", "pinch_normalized_xyz"):
                mask &= target.pinch_active
            if width == 1:
                a, b = a.unsqueeze(-1), b.unsqueeze(-1)
            a, b, mask = valid_pair(a, b, mask)
            score = similarity(distance(a - b, soft), bands)
            count = mask.reshape(len(mask), -1).sum(-1)
            mean = torch.where(mask, score, 0.).reshape(len(mask), -1).sum(-1) / count.clamp_min(1)
            utility += mean
            available += count.gt(0)
            scores[f"direct_{name}"] = mean
        shape = utility / available.clamp_min(1)
        magnitude = (residual / scale).square().clamp_max(1.).mean(-1)
        value = torch.where(available > 0, .8 * base.value + .2 * shape, base.value) - .025 * magnitude
        return Reward(torch.where(valid & torch.isfinite(value), value.clamp(0, 1), 0.),
                      {**base.terms, **scores}, {**base.penalties, "residual_magnitude": magnitude})


class DirectResidualTask(ResidualTask):
    """Reuse the existing B0/B14/B54 action, physical, independent guard and reset."""

    reward_model = DirectMotionReward
    observation_type = DirectObservationBuilder

    def __init__(self, robot, backend, guard, *, calibration, mode="B54", compact=False):
        if compact:
            raise ValueError("The direct-motion candidate has one observation layout")
        super().__init__(robot, backend, guard, mode="B54" if mode == "B40" else mode)
        if mode == "B40":
            self.open_axes[:14] = False
        self.geometry = DirectKinematics(robot, calibration).to(self.device)
        self.builder = self.observation_type().to(self.device)
        self.history = CausalHistory(self.num_envs, self.builder.frame_dim, self.device)
        self.prior_geometry = self.geometry(self.previous_issued)
        self.observed_q = self.previous_issued.clone()
        self.predecessor_q = self.observed_q.clone()

    def observe(self, target):
        previous = self.observed_q
        observation = super().observe(target)
        self.observed_q = self.pending.feedback.q.clone()
        self.predecessor_q = torch.where(self.pending.continuous[:, None], previous, self.observed_q)
        return observation
