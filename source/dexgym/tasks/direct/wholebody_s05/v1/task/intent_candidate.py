"""Independent-intent scoring and observation candidate for simulation diagnostics."""

from typing import NamedTuple

import torch
from torch import Tensor

from ....hand2_cube_supermimic.rotations import mm, so3_log
from .env import ResidualTask
from .observation import ObservationBuilder
from .reward import Reward, distance, similarity


class RelativeIntent(NamedTuple):
    position: Tensor
    rotation: Tensor


class IndependentGoalGeometry(NamedTuple):
    """Robot-compatible intent expressed in the signed wrist/local frames."""

    wrist: Tensor
    rotation: Tensor
    local: Tensor
    tips: Tensor
    pinch: Tensor
    cross: Tensor
    relative: RelativeIntent


class IndependentGoalMask(NamedTuple):
    wrist_position: Tensor
    wrist_orientation: Tensor
    tips: Tensor
    local: Tensor
    pinch: Tensor
    cross: Tensor
    relative_position: Tensor
    relative_orientation: Tensor

    @property
    def wrist(self):
        return self.wrist_position & self.wrist_orientation

    @property
    def relative(self):
        return self.relative_position & self.relative_orientation


def pose_masks(masks):
    if isinstance(masks, IndependentGoalMask):
        return masks.wrist_position, masks.wrist_orientation, masks.relative_position, masks.relative_orientation
    return masks.wrist, masks.wrist, masks.relative, masks.relative


class IntentObservationBuilder(ObservationBuilder):
    execution_fields = (
        "measured_position_valid", "measured_velocity_valid", "feedback_available",
        "nominal_position_valid", "intent_permission", "previous_step_valid",
        "servo_valid", "execution_input_permitted",
    )

    def __init__(self, *, compact=False):
        super().__init__(compact=compact)
        self.frame_dim += len(self.execution_fields) + 6 + 8

    target_pose_masks = staticmethod(pose_masks)

    def forward(self, feedback, target, memory):
        frame = super().forward(feedback, target, memory)
        q_valid, qd_valid = feedback.valid.unbind(-1)
        nominal_valid = target.nominal_valid[:, 0]
        execution_permitted = feedback.age_known & target.permitted & nominal_valid & memory.servo_valid
        status = torch.stack((q_valid, qd_valid, feedback.age_known, nominal_valid, target.permitted,
                              memory.previous_valid, memory.servo_valid, execution_permitted), dim=-1)
        wrist_p, wrist_r, relative_p, relative_r = self.target_pose_masks(target.geometry_mask)
        active_pinch = (target.pinch_active & target.geometry_mask.pinch).flatten(1)
        return torch.cat((frame[:, :-1], status.to(frame.dtype), wrist_p, wrist_r,
                          relative_p[:, None], relative_r[:, None], active_pinch, frame[:, -1:]), dim=-1)


def valid_pair(actual, target, valid):
    """Gate each whole vector or rotation, including its gradient path."""
    valid = valid & torch.isfinite(actual).flatten(valid.ndim).all(-1) & torch.isfinite(target).flatten(valid.ndim).all(-1)
    mask = valid.reshape(*valid.shape, *([1] * (actual.ndim - valid.ndim)))
    return torch.where(mask, actual, 0.), torch.where(mask, target, 0.), valid


def component(value, valid):
    samples = value.unsqueeze(-1).flatten(1)
    mask = valid.unsqueeze(-1).flatten(1)
    count = mask.sum(-1)
    return torch.where(mask, samples, 0.).sum(-1) / count.clamp_min(1), count


class IndependentIntentReward:
    """Score measured wrist and hand geometry against independently supplied intent."""

    weights = {"wrist_position": 1., "wrist_orientation": 1., "world_tip": 3., "local_hand": 2.,
               "pinch": 2., "cross_hand": 1., "relative_wrist_position": .5, "relative_wrist_orientation": .5,
               "wrist_linear_velocity": .5, "wrist_angular_velocity": .5, "tip_velocity": 1.}

    def __init__(self, *, clearance, margin_band=.0045):
        self.clearance = clearance
        self.margin_band = margin_band

    def __call__(self, evaluated, velocity, actual, actual_v, target, residual, previous, earlier, scale,
                 previous_valid, earlier_valid, projected, clearance, valid, *, soft=False):
        goal = target.geometry
        g_mask, v_mask = target.geometry_mask, target.velocity_mask
        scores = {}
        counts = {}

        def add(name, value, mask):
            scores[name], counts[name] = component(value, mask)

        def compare(name, a, b, mask, *, angular=False, dynamic=False):
            a, b, mask = valid_pair(a, b, mask)
            if angular:
                if not dynamic:
                    eye = torch.eye(3, dtype=a.dtype, device=a.device)
                    inactive = ~mask[..., None, None]
                    a = torch.where(inactive, eye, a)
                    b = torch.where(inactive, eye, b)
                    error = so3_log(mm(a.transpose(-1, -2), b))
                else:
                    error = a - b
                scales = (60., 20., 5.) if dynamic else (20., 5., 2.)
                magnitude = torch.rad2deg(distance(error, soft))
            else:
                scales = (150., 50., 15.) if dynamic else (20., 5., 2.)
                magnitude = 1000 * distance(a - b, soft)
            add(name, similarity(magnitude, scales), mask)

        wrist_p, wrist_r, relative_p, relative_r = pose_masks(g_mask)
        compare("wrist_position", evaluated.wrist, goal.wrist, actual.wrist & wrist_p)
        compare("wrist_orientation", evaluated.rotation, goal.rotation, actual.wrist & wrist_r, angular=True)
        compare("world_tip", evaluated.tips, goal.tips, actual.tips & g_mask.tips)
        compare("local_hand", evaluated.local, goal.local, actual.local & g_mask.local)
        compare("pinch", evaluated.pinch, goal.pinch, actual.pinch & g_mask.pinch & target.pinch_active)
        compare("cross_hand", evaluated.cross, goal.cross, actual.cross & g_mask.cross)
        ap, ar = evaluated.relative
        gp, gr = goal.relative
        compare("relative_wrist_position", ap, gp, actual.relative & relative_p)
        compare("relative_wrist_orientation", ar, gr, actual.relative & relative_r, angular=True)
        wrist_v_mask = actual_v.wrist & v_mask.wrist
        compare("wrist_linear_velocity", velocity.wrist_linear, target.velocity.wrist_linear, wrist_v_mask,
                dynamic=True)
        compare("wrist_angular_velocity", velocity.wrist_angular, target.velocity.wrist_angular, wrist_v_mask,
                angular=True, dynamic=True)
        compare("tip_velocity", velocity.tips, target.velocity.tips, actual_v.tips & v_mask.tips, dynamic=True)

        weighted = sum(w * scores[name] for name, w in self.weights.items())
        available = sum(w * (counts[name] > 0) for name, w in self.weights.items())
        has_goal = sum(counts[name] for name in ("wrist_position", "wrist_orientation", "world_tip", "local_hand",
                                                  "pinch", "cross_hand", "relative_wrist_position",
                                                  "relative_wrist_orientation")) > 0
        # Residual changes are in per-axis residual scale units, so intentional
        # measured task-space motion can still be rewarded by the velocity terms.
        jump = ((residual - previous) / scale).square().mean(-1).clamp(max=1.)
        jerk = ((residual - 2 * previous + earlier) / scale).square().mean(-1).clamp(max=1.)
        continuity = torch.where(previous_valid, jump, 0.)
        stability = torch.where(previous_valid & earlier_valid, jerk, 0.)
        clear = ((clearance - self.clearance) / self.margin_band).clamp(0, 1)
        legal = .5 * (1 - projected.clamp(0, 1) + clear)
        utility = .95 * weighted / available.clamp_min(1.) + .05 * legal - .025 * (continuity + stability)
        value = torch.where(valid & has_goal & torch.isfinite(utility), utility.clamp(0, 1), 0.)
        scores.update(legal_execution=valid.to(value.dtype) * legal,
                      **{f"{name}_count": count.to(value.dtype) for name, count in counts.items()})
        return Reward(value, scores, {"continuity": continuity, "stability": stability})


class IntentResidualTask(ResidualTask):
    observation_builder = IntentObservationBuilder
    reward_model = IndependentIntentReward
