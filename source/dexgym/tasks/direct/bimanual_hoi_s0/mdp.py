"""Batched V1-D task math shared by the CPU oracle and GPU training environment."""

from dataclasses import dataclass
from math import isclose, isfinite, pi, radians
import os
from typing import ClassVar

import torch
from torch import Tensor

CONTROL_DT = 0.02
# Camera-only object sensing (DEXGYM_CAMERA_OBS=1): the actor sees no object velocity; it sees the last
# CAMERA_HISTORY delivered object pose measurements relative to each wrist instead.
CAMERA_OBS = os.environ.get("DEXGYM_CAMERA_OBS") == "1"
CAMERA_HISTORY = 4
# Ground-truth observation (DEXGYM_GT_OBS=1, on top of the camera layout): every observed quantity is the
# simulator's own state. The object twist columns carry the true twist, the pose history is the true object pose
# at the last CAMERA_HISTORY controls, and proprioception has no noise, bias or latency. Actuation models (arm lag,
# finger lag, J1 limits) and physics randomization are not observations and stay unchanged.
GT_OBS = os.environ.get("DEXGYM_GT_OBS") == "1"
if GT_OBS and not CAMERA_OBS:
    raise ValueError("DEXGYM_GT_OBS=1 keeps the 817-column camera layout and requires DEXGYM_CAMERA_OBS=1")
# Privileged Teacher observation (DEXGYM_TEACHER_OBS=1): the full layout keeps the hand-to-object surface distances
# and appends the commanded reference rate (one signed column) and the per-episode physics randomization factors
# (friction, mass, finger kp, finger damping). Both are inputs: the world model never predicts them.
TEACHER_OBS = os.environ.get("DEXGYM_TEACHER_OBS") == "1"
# Start hold (DEXGYM_START_HOLD=N): the first N controls of every episode keep the goal at the start frame, at rest,
# so the policy first closes its grasp on the cube, then tracks. Counted on progress.steps, so the simulator and the
# world-model imagination hold alike. DEXGYM_OBJECT_TWIST_ESTIMATE=1 (camera layout, not ground truth): the object
# velocity columns carry the perception model's filtered estimate from the delayed measured poses instead of zeros.
START_HOLD = int(os.environ.get("DEXGYM_START_HOLD", "0"))
# Goal preview (DEXGYM_GOAL_PREVIEW=P, P >= 2): besides the next goal, the actor sees the reference P-1 controls
# further ahead (goal frames +2..+P), each as the finger, wrist and object error from the observed state, laid out
# like the tracking-error columns. The future stays inside the reference segment and at the start frame while held.
GOAL_PREVIEW = int(os.environ.get("DEXGYM_GOAL_PREVIEW", "0"))
if GOAL_PREVIEW == 1 or GOAL_PREVIEW < 0:
    raise ValueError("DEXGYM_GOAL_PREVIEW counts the goal frames seen, the next one included: 0 (off) or at least 2")
PREVIEW_FRAME_WIDTH = 58
PREVIEW_WIDTH = max(GOAL_PREVIEW - 1, 0) * PREVIEW_FRAME_WIDTH
OBJECT_TWIST_ESTIMATE = os.environ.get("DEXGYM_OBJECT_TWIST_ESTIMATE") == "1"
# Hand branches (DEXGYM_HAND_BRANCHES=1): the observation ends with each hand's role, i.e. how much the reference
# engages it with the object at the goal frame and this many controls later, and the actor has one branch per hand.
# Works with the original layout and with the wrist-frame layout (WRIST_OBS), where each branch sees its own hand's block.
HAND_BRANCHES = os.environ.get("DEXGYM_HAND_BRANCHES") == "1"
HAND_ROLE_AHEAD = (0, 10, 25)
# Role credit (DEXGYM_ROLE_CREDIT=1): only hands that work on the object, or are about to or just did, are taught by the
# object's result; a free hand is taught by its own motion and penalties alone.
ROLE_CREDIT = os.environ.get("DEXGYM_ROLE_CREDIT") == "1"
HAND_ROLE_WIDTH = 2 * len(HAND_ROLE_AHEAD) if HAND_BRANCHES else 0
# Wrist-frame observation (DEXGYM_WRIST_OBS=1, replaces the whole 817-column layout by 1199 columns): each hand sees the
# world from its own wrist, both hands with the same 595 columns, plus the right wrist in the left wrist's frame.
# Nothing depends on where the scene stands or how it is turned about the vertical. The reference is seen 1, 5, ... 37
# controls ahead; every measured cube pose is taken relative to the wrist of the same control, also when it arrives late.
WRIST_OBS = os.environ.get("DEXGYM_WRIST_OBS") == "1"
WRIST_FUTURE = (1, 38, 4)  # range of controls ahead: 10 frames, 0.02 to 0.74 s
WRIST_FUTURE_FRAMES = len(range(*WRIST_FUTURE))
WRIST_OLDER_ACTIONS = 3  # besides the last two actions, which every layout keeps
if WRIST_OBS and (not CAMERA_OBS or GT_OBS or TEACHER_OBS or GOAL_PREVIEW or OBJECT_TWIST_ESTIMATE):
    raise ValueError("DEXGYM_WRIST_OBS=1 needs DEXGYM_CAMERA_OBS=1 and no other observation switch than DEXGYM_HAND_BRANCHES")
DOMAIN_FACTORS = 4
REFERENCE_STATES = 1233
ACTION_DIM = 52
CONTACT_MAX_DISTANCE_M = 0.0005
CONTACT_MIN_REGION_LOAD_N = 0.05


@dataclass(frozen=True)
class TrackingState:
    """Physical state with world XYZW poses, world twists and world hand points."""

    finger_q: Tensor
    finger_qd: Tensor
    wrist_pose: Tensor
    wrist_twist: Tensor
    object_pose: Tensor
    object_twist: Tensor
    hand_points: Tensor
    surface_distance: Tensor | None = None
    object_history: Tensor | None = None  # (worlds, CAMERA_HISTORY, 7) delivered measurements, newest first
    # (worlds, CAMERA_HISTORY, 2, 7) measured object in each wrist of the same control, newest first (WRIST_OBS)
    object_in_wrist: Tensor | None = None


@dataclass(frozen=True)
class TrackingGoal:
    """The frozen target for the one control interval about to execute."""

    finger_q: Tensor
    wrist_pose: Tensor
    object_pose: Tensor
    object_twist: Tensor
    hand_points: Tensor
    # Signed reference rate (source frames per control) that produced this goal; None means the source rate 1.
    rate: Tensor | None = None
    # Goal preview: (finger_q (W, P-1, 40), wrist_pose (W, P-1, 2, 7), object_pose (W, P-1, 7)) for frames +2..+P.
    # With WRIST_OBS: the same fields at the WRIST_FUTURE controls ahead.
    preview: tuple[Tensor, Tensor, Tensor] | None = None
    # Finger command offset of the verified grip; the policy's residual acts around finger_q + finger_squeeze.
    finger_squeeze: Tensor | None = None
    # (W, horizons, 2): engagement of each hand with the object at the goal frame and HAND_ROLE_AHEAD later.
    hand_role: Tensor | None = None

    @property
    def finger_command(self):
        return self.finger_q if self.finger_squeeze is None else self.finger_q + self.finger_squeeze


@dataclass(frozen=True)
class Command:
    finger_q: Tensor
    wrist_pose: Tensor


@dataclass(frozen=True)
class ActionHistory:
    previous_command: Command
    previous_wrist_twist: Tensor
    previous_action: Tensor
    previous_previous_action: Tensor
    older_actions: Tensor | None = None  # (worlds, WRIST_OLDER_ACTIONS * 52), newest first (WRIST_OBS)


@dataclass(frozen=True)
class ActionScales:
    """Rates are m/s, rad/s, m/s² and rad/s², in world coordinates."""

    finger_rad: float = 0.25
    translation_m: float = 0.02
    rotation_rad: float = pi / 18
    linear_speed: float = 0.75
    angular_speed: float = 8.0
    linear_acceleration: float = 40.0
    angular_acceleration: float = 260.0
    reference_fallback: ClassVar[bool] = False
    first_frame_wrist_ramp: ClassVar[int] = 0


@dataclass(frozen=True)
class ReferenceFallbackActionScales(ActionScales):
    """Use a second rate-limited trajectory toward the reference as a backup."""

    reference_fallback: bool = True
    first_frame_wrist_ramp: int = 0

    def __post_init__(self):
        if self.first_frame_wrist_ramp < 0:
            raise ValueError("The wrist residual ramp must be nonnegative")


@dataclass(frozen=True)
class FilteredActionScales(ReferenceFallbackActionScales):
    """Exponential smoothing of the bounded residual action, identical in training, imagination and deployment.

    filtered = alpha * new + (1 - alpha) * previous filtered (the history's previous action); the reference
    trajectory itself is not filtered. The policy observes the filtered previous actions it already observed.
    """

    action_ema_alpha: float = 1.0
    # Optional separate weight for the 12 wrist dimensions; None uses action_ema_alpha.
    wrist_ema_alpha: float | None = None

    def __post_init__(self):
        super().__post_init__()
        for alpha in (self.action_ema_alpha, self.wrist_ema_alpha):
            if alpha is not None and (not isfinite(alpha) or not 0 < alpha <= 1):
                raise ValueError("The action smoothing weight must lie in (0, 1]")


def action_scales_from_dict(fields: dict) -> ActionScales:
    if "action_ema_alpha" in fields or "wrist_ema_alpha" in fields:
        return FilteredActionScales(**fields)
    config = ReferenceFallbackActionScales if "reference_fallback" in fields else ActionScales
    return config(**fields)


@dataclass(frozen=True)
class DecodedAction:
    """A rejected world carries an in-envelope placeholder, not an executable command."""

    raw_action: Tensor
    bounded_action: Tensor
    requested: Command
    issued: Command
    issued_wrist_twist: Tensor
    command_infeasible: Tensor
    scales: ActionScales = ActionScales()


@dataclass(frozen=True)
class ContactSummary:
    """Actual solve observations, with six independent regions per hand."""

    fraction: Tensor
    peak_normal_force: Tensor
    object_penetration: Tensor
    self_penetration: Tensor
    cross_penetration: Tensor
    solver_failure: Tensor
    overflow: Tensor


@dataclass(frozen=True)
class RewardConfig:
    position_m: float = 0.03
    rotation_rad: float = pi / 9
    linear_velocity_m_s: float = 0.20
    angular_velocity_rad_s: float = 3.0
    finger_rad: float = 0.30
    keypoint_m: float = 0.025
    wrist_position_m: float = 0.045
    wrist_rotation_rad: float = pi / 6
    relative_position_m: float = 0.035
    relative_rotation_rad: float = pi / 6
    object_weight: float = 0.65
    hand_weight: float = 0.35
    action_rate_weight: float = 0.012
    action_acceleration_weight: float = 0.004
    wrist_residual_weight: float = 0.012
    boundary_weight: float = 0.008
    object_term_weights: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        weights = self.object_term_weights
        if weights is not None and (len(weights) != 4 or any(not isfinite(w) or w < 0 for w in weights)
                                    or not isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9)):
            raise ValueError("Object reward term weights must be four nonnegative values that sum to one")


@dataclass(frozen=True)
class V1GRewardConfig(RewardConfig):
    """Cube1 tracking, physical-scale residual costs and graded penetration."""

    linear_velocity_m_s: float = .35
    angular_velocity_rad_s: float = 5.
    relative_position_m: float = .025
    object_term_weights: tuple[float, float, float, float] | None = (.35, .45, .10, .10)
    penetration_persistent_penalty: float = .03
    penetration_immediate_penalty: float = .15

    def __post_init__(self):
        super().__post_init__()
        if (not isfinite(self.penetration_immediate_penalty)
                or not 0 <= self.penetration_persistent_penalty <= self.penetration_immediate_penalty):
            raise ValueError("Graded penetration penalties must be finite, nonnegative and ordered")

    @property
    def penalizes_penetration(self) -> bool:
        return self.penetration_immediate_penalty > 0.


def reward_config_from_dict(fields: dict) -> RewardConfig:
    values = dict(fields)
    if isinstance(values.get("object_term_weights"), list):
        values["object_term_weights"] = tuple(values["object_term_weights"])
    cls = (V1GRewardConfig if "penetration_persistent_penalty" in values or "penetration_immediate_penalty" in values
           else RewardConfig)
    return cls(**values)


@dataclass(frozen=True)
class RewardBreakdown:
    total: Tensor
    object_tracking: Tensor
    hand_tracking: Tensor
    regularization: Tensor
    regularizers: dict[str, Tensor]


@dataclass(frozen=True)
class TaskProgress:
    cursor: Tensor
    steps: Tensor
    position_failure_steps: Tensor
    rotation_failure_steps: Tensor


@dataclass(frozen=True)
class GradedPenetrationProgress(TaskProgress):
    hand_object_penetration_steps: Tensor


@dataclass(frozen=True)
class TerminationConfig:
    position_m: float = 0.10
    rotation_rad: float = pi / 2
    persistence_steps: int = 10
    terminate_on_penetration: ClassVar[bool] = True
    abnormal_collision_m: float = 0.025
    hand_object_penetration_m: ClassVar[float | None] = None


@dataclass(frozen=True)
class HandObjectTerminationConfig(TerminationConfig):
    """Opt-in hand-object limit with the same serialized legacy contract."""

    hand_object_penetration_m: float = .003

    def __post_init__(self):
        if not isfinite(self.hand_object_penetration_m) or self.hand_object_penetration_m <= 0:
            raise ValueError("Hand-object penetration limit must be a positive finite distance in metres")


@dataclass(frozen=True)
class GradedPenetrationTerminationConfig(TerminationConfig):
    """Limits use the maximum hand-object depth across a control interval."""

    warning_m: float = .002
    persistent_m: float = .003
    immediate_m: float = .005
    penetration_persistence_steps: int = 3

    def __post_init__(self):
        if (not isfinite(self.immediate_m)
                or not 0 < self.warning_m < self.persistent_m < self.immediate_m
                or type(self.penetration_persistence_steps) is not int
                or self.penetration_persistence_steps < 1):
            raise ValueError("Graded penetration limits must be finite, positive and increasing")


@dataclass(frozen=True)
class MonitoredPenetrationConfig(GradedPenetrationTerminationConfig):
    """Grade penetration for reward and diagnostics while continuing the episode."""

    terminate_on_penetration: bool = False


def termination_from_dict(fields: dict) -> TerminationConfig:
    if "terminate_on_penetration" in fields:
        return MonitoredPenetrationConfig(**fields)
    if "penetration_persistence_steps" in fields:
        return GradedPenetrationTerminationConfig(**fields)
    config = HandObjectTerminationConfig if "hand_object_penetration_m" in fields else TerminationConfig
    return config(**fields)


def _graded_penetration_failure(depth: Tensor, config: GradedPenetrationTerminationConfig,
                                progress: TaskProgress | None) -> Tensor:
    if not config.terminate_on_penetration:
        return torch.zeros_like(depth, dtype=torch.bool)
    immediate = depth > config.immediate_m
    if not isinstance(progress, GradedPenetrationProgress):
        return immediate
    return immediate | (progress.hand_object_penetration_steps >= config.penetration_persistence_steps)


def hand_object_penetration_failure(contacts: ContactSummary, config: TerminationConfig, *,
                                    progress: TaskProgress | None = None) -> Tensor:
    if isinstance(config, GradedPenetrationTerminationConfig):
        return _graded_penetration_failure(contacts.object_penetration, config, progress)
    limit = config.hand_object_penetration_m
    if limit is None:
        return torch.zeros_like(contacts.overflow)
    return contacts.object_penetration > limit


def contact_termination_mask(contacts: ContactSummary, config: TerminationConfig, *,
                             progress: TaskProgress | None = None) -> Tensor:
    if not config.terminate_on_penetration:
        return torch.zeros_like(contacts.overflow)
    abnormal_depth = torch.maximum(torch.maximum(contacts.self_penetration, contacts.cross_penetration),
                                   contacts.object_penetration)
    return ((abnormal_depth > config.abnormal_collision_m)
            | hand_object_penetration_failure(contacts, config, progress=progress))


@dataclass(frozen=True)
class Transition:
    progress: TaskProgress
    failure: Tensor
    reference_end: Tensor
    truncated: Tensor
    numerical_failure: Tensor

    @property
    def terminated(self) -> Tensor:
        return self.failure | self.reference_end

    @property
    def done(self) -> Tensor:
        return self.terminated | self.truncated

    @property
    def bootstrap(self) -> Tensor:
        """Timeouts retain final-observation value; true task ends do not."""
        return ~self.terminated

    @property
    def continue_advantage(self) -> Tensor:
        return ~self.done


@dataclass(frozen=True)
class CurriculumStage:
    horizon: int
    gravity_multiplier: float = 1.0
    start_at_first: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.horizon < REFERENCE_STATES or not 0 < self.gravity_multiplier <= 1:
            raise ValueError("Expected a positive horizon and gravity multiplier in (0, 1]")
        if self.start_at_first and self.horizon != REFERENCE_STATES - 1:
            raise ValueError("First-frame formal stage must cover every control interval")


NORMAL_GRAVITY_STAGES = (
    CurriculumStage(50), CurriculumStage(150), CurriculumStage(400), CurriculumStage(1232, start_at_first=True),
)


def promote(stages: tuple[CurriculumStage, ...], index: int, *, completed: int, evaluated: int,
            improved_over_zero: bool, numerically_valid: bool, physical_and_bounded: bool,
            required_fraction: float = 0.8) -> int:
    """Advance only after independent evaluation of the current stage."""
    if not 0 <= index < len(stages) or not 0 <= completed <= evaluated or not 0.0 < required_fraction <= 1.0:
        raise ValueError("Invalid curriculum index, evaluation counts or completion threshold")
    qualifies = evaluated > 0 and completed / evaluated >= required_fraction
    return min(index + int(qualifies and improved_over_zero and numerically_valid and physical_and_bounded),
               len(stages) - 1)


def validate_reference_binding(reference_joint_names, model_joint_names, hand_order) -> None:
    """Validate the offline boundary before the device-resident mapping is used."""
    model_names = tuple(model_joint_names)
    if len(model_names) != 40 or len(set(model_names)) != 40 or tuple(reference_joint_names) != model_names:
        raise ValueError("Reference joint order must match all 40 named model actuators")
    if tuple(hand_order) != ("left", "right"):
        raise ValueError("Reference hand order must be left, right")


def _norm(value: Tensor) -> Tensor:
    return torch.linalg.vector_norm(value, dim=-1)


def _cap(value: Tensor, maximum: float) -> Tensor:
    ratio = maximum / _norm(value).clamp_min(torch.finfo(value.dtype).eps)
    return value * ratio.clamp(max=1.0).unsqueeze(-1)


def _unit(q: Tensor) -> Tensor:
    return q / _norm(q).clamp_min(torch.finfo(q.dtype).eps).unsqueeze(-1)


def conjugate(q: Tensor) -> Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quaternion_product(a: Tensor, b: Tensor) -> Tensor:
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    vector = aw * bv + bw * av + torch.linalg.cross(av, bv, dim=-1)
    scalar = aw * bw - (av * bv).sum(dim=-1, keepdim=True)
    return torch.cat((vector, scalar), dim=-1)


def rotate(q: Tensor, vector: Tensor) -> Tensor:
    axis, vector = torch.broadcast_tensors(q[..., :3], vector)
    cross = 2 * torch.linalg.cross(axis, vector, dim=-1)
    return vector + q[..., 3:] * cross + torch.linalg.cross(axis, cross, dim=-1)


def exp_so3(rotation_vector: Tensor) -> Tensor:
    zero = rotation_vector.eq(0).all(dim=-1, keepdim=True)
    # Preserve the nonzero path and use the analytic second-order limit at identity.
    half = _norm(torch.where(zero, 1., rotation_vector)).unsqueeze(-1) * .5
    scale = torch.where(zero, .5, .5 * torch.sinc(half / pi))
    scalar = torch.where(zero, 1 - rotation_vector.square().sum(dim=-1, keepdim=True) / 8, half.cos())
    return torch.cat((rotation_vector * scale, scalar), dim=-1)


def log_so3(q: Tensor) -> Tensor:
    q = _unit(q)
    q = torch.where(q[..., 3:] < 0, -q, q)
    vector = q[..., :3]
    zero = vector.eq(0).all(dim=-1, keepdim=True)
    norm = _norm(torch.where(zero, 1., vector)).unsqueeze(-1)
    eps = torch.finfo(q.dtype).eps
    return vector * torch.where(~zero & (norm > eps), 2 * torch.atan2(norm, q[..., 3:]) / norm.clamp_min(eps), 2.0)


def orientation_error(actual: Tensor, target: Tensor) -> Tensor:
    """Shortest actual-to-target rotation in world coordinates."""
    return log_so3(quaternion_product(target, conjugate(actual)))


def _rotation6(q: Tensor) -> Tensor:
    identity = torch.eye(3, device=q.device, dtype=q.dtype)[:2]
    return rotate(q.unsqueeze(-2), identity).flatten(start_dim=-2)


def _pose6(pose: Tensor) -> Tensor:
    return torch.cat((pose[..., :3], _rotation6(pose[..., 3:])), dim=-1)


def _relative(origin: Tensor, pose: Tensor) -> Tensor:
    inverse = conjugate(origin[..., 3:])
    p = rotate(inverse, pose[..., :3] - origin[..., :3])
    return torch.cat((p, _unit(quaternion_product(inverse, pose[..., 3:]))), dim=-1)


def _local_points(wrists: Tensor, points: Tensor) -> Tensor:
    q = conjugate(wrists[..., 3:]).unsqueeze(-2)
    return rotate(q, points - wrists[..., :3].unsqueeze(-2))


def trajectory_twist(previous: Tensor, following: Tensor) -> Tensor:
    p = (following[..., :3] - previous[..., :3]) / CONTROL_DT
    r = orientation_error(previous[..., 3:], following[..., 3:]) / CONTROL_DT
    return torch.cat((p, r), dim=-1)


def _rate_limit(request: Tensor, prior: Tensor, speed: float, acceleration: float) -> Tensor:
    # Projection onto the speed ball cannot increase distance to a feasible prior.
    prior = _cap(prior, speed)
    return _cap(prior + _cap(request - prior, acceleration * CONTROL_DT), speed)


def _first_feasible(candidates: Tensor, velocity: Tensor, reference_error: Tensor, prior: Tensor,
                    residual_limit: float, speed: float, acceleration: float) -> tuple[Tensor, Tensor]:
    """Choose the first verified candidate for each wrist without a host reduction."""
    eps = torch.finfo(candidates.dtype).eps * 16
    acceleration_step = acceleration * CONTROL_DT
    allowed = _norm(reference_error) <= residual_limit + eps * (1 + residual_limit)
    allowed &= _norm(velocity) <= speed + eps * (1 + speed)
    allowed &= _norm(velocity - prior.unsqueeze(-2)) <= acceleration_step + eps * (1 + acceleration_step)
    index = allowed.to(torch.int32).argmax(dim=-1, keepdim=True)
    candidate = candidates.gather(-2, index.unsqueeze(-1).expand(*index.shape, candidates.shape[-1])).squeeze(-2)
    return candidate, allowed.any(dim=-1)


def _checked_wrist_command(requested: Tensor, reference: Tensor, prior: Tensor, prior_twist: Tensor,
                           scales: ActionScales) -> tuple[Tensor, Tensor]:
    twist = trajectory_twist(prior, requested)
    linear = _rate_limit(twist[..., :3], prior_twist[..., :3], scales.linear_speed, scales.linear_acceleration)
    angular = _rate_limit(twist[..., 3:], prior_twist[..., 3:], scales.angular_speed, scales.angular_acceleration)
    prior_p, prior_r = prior[..., :3], prior[..., 3:]
    ref_p, ref_r = reference[..., :3], reference[..., 3:]

    p_issue = prior_p + CONTROL_DT * linear
    p_projected = ref_p + _cap(p_issue - ref_p, scales.translation_m)
    positions = (p_issue, p_projected, ref_p, prior_p)

    r_issue = _unit(quaternion_product(exp_so3(CONTROL_DT * angular), prior_r))
    geodesic = _cap(orientation_error(ref_r, r_issue), scales.rotation_rad)
    r_projected = _unit(quaternion_product(exp_so3(geodesic), ref_r))
    rotations = (r_issue, r_projected, ref_r, prior_r)
    if scales.reference_fallback:
        reference_twist = trajectory_twist(prior, reference)
        # The final feasibility check uses the original limits. Reserve room for
        # FP32 pose integration and SO(3) logarithm near a rate boundary.
        fallback_linear = _rate_limit(reference_twist[..., :3], prior_twist[..., :3],
                                      .999 * scales.linear_speed, .998 * scales.linear_acceleration)
        fallback_angular = _rate_limit(reference_twist[..., 3:], prior_twist[..., 3:],
                                       .999 * scales.angular_speed, .998 * scales.angular_acceleration)
        positions += (prior_p + CONTROL_DT * fallback_linear,)
        rotations += (_unit(quaternion_product(exp_so3(CONTROL_DT * fallback_angular), prior_r)),)
    ps = torch.stack(positions, dim=-2)
    p, linear_ok = _first_feasible(
        ps, (ps - prior_p.unsqueeze(-2)) / CONTROL_DT, ps - ref_p.unsqueeze(-2), prior_twist[..., :3],
        scales.translation_m, scales.linear_speed, scales.linear_acceleration,
    )
    rs = torch.stack(rotations, dim=-2)
    r, angular_ok = _first_feasible(
        rs, orientation_error(prior_r.unsqueeze(-2), rs) / CONTROL_DT,
        orientation_error(ref_r.unsqueeze(-2), rs), prior_twist[..., 3:],
        scales.rotation_rad, scales.angular_speed, scales.angular_acceleration,
    )
    infeasible = ~(linear_ok & angular_ok).all(dim=-1)
    safe_pose = torch.where(infeasible[:, None, None], reference, torch.cat((p, r), dim=-1))
    return safe_pose, infeasible


# Room of the finger commands around the human's retargeted angles (DEXGYM_FINGER_ROOM, default 1 = 0.25 rad): the bending joints may go
# ROOM times as far, the sideways joints keep 1.  On 2026-12-25 the policy of new 1 had at least one finger joint at this limit 90 % of the
# time; while the block's end lifted on the robot, three left fingers wanted to close further and could not.  A normalized action keeps its
# size (1 = 0.25 rad), so networks trained without the extra room go on unchanged.
FINGER_ROOM = float(os.environ.get("DEXGYM_FINGER_ROOM", "1"))
if not 1. <= FINGER_ROOM <= 4.:
    raise ValueError("DEXGYM_FINGER_ROOM must be 1 to 4")


# Training-only cost on abrupt turns of the commanded wrists, per step (0 = off): the real arm joints accelerate by at most about 800 deg/s2,
# and a wrist command that keeps changing direction leaves them more than 5 deg behind (robot stops of 2026-12-25).
WRIST_TURN_COST = float(os.environ.get("DEXGYM_WRIST_TURN_COST", "0"))
WRIST_TURN_ACCELERATION = 800. * pi / 180.  # rad/s2
if not 0. <= WRIST_TURN_COST <= 1.:
    raise ValueError("DEXGYM_WRIST_TURN_COST must be 0 to 1")


def wrist_turn_cost(issued_twist: Tensor, previous_twist: Tensor) -> Tensor:
    """Angular acceleration of the wrist commands against what the arms can do: x^2 / (1 + x^2 / 4), mean of both hands."""
    x2 = ((issued_twist[..., 3:] - previous_twist[..., 3:]) / (CONTROL_DT * WRIST_TURN_ACCELERATION)).square().sum(dim=-1)
    return (x2 / (1. + x2 / 4.)).mean(dim=-1)


def bound_action(raw: Tensor) -> Tensor:
    """The allowed range of the normalized action."""
    if FINGER_ROOM == 1.:
        return raw.clamp(-1.0, 1.0)
    fingers = raw[..., :40].unflatten(-1, (10, 4))
    wide = [fingers[..., :1].clamp(-FINGER_ROOM, FINGER_ROOM), fingers[..., 1:2].clamp(-1.0, 1.0),
            fingers[..., 2:].clamp(-FINGER_ROOM, FINGER_ROOM)]
    return torch.cat((torch.cat(wide, dim=-1).flatten(-2), raw[..., 40:].clamp(-1.0, 1.0)), dim=-1)


def decode_action(raw: Tensor, goal: TrackingGoal, history: ActionHistory, lower: Tensor, upper: Tensor,
                  scales: ActionScales = ActionScales(), *, progress: TaskProgress | None = None) -> DecodedAction:
    """Decode raw Gaussian samples; PPO stores raw samples for its log probability."""
    if raw.ndim != 2 or raw.shape[1] != ACTION_DIM:
        raise ValueError("Expected one 52D action per environment")
    finite_raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    bounded = bound_action(finite_raw)
    alpha = getattr(scales, "action_ema_alpha", 1.0)
    wrist_alpha = getattr(scales, "wrist_ema_alpha", None)
    if wrist_alpha is not None and wrist_alpha != alpha:
        previous = history.previous_action  # Python-float weights keep this capturable in CUDA graphs.
        bounded = torch.cat((alpha * bounded[:, :40] + (1.0 - alpha) * previous[:, :40],
                             wrist_alpha * bounded[:, 40:] + (1.0 - wrist_alpha) * previous[:, 40:]), dim=-1)
    elif alpha < 1.0:
        bounded = alpha * bounded + (1.0 - alpha) * history.previous_action
    translation = _cap(bounded[:, 40:46].reshape(-1, 2, 3), 1.0)
    rotation = _cap(bounded[:, 46:52].reshape(-1, 2, 3), 1.0)
    if scales.first_frame_wrist_ramp:
        if progress is None:
            raise ValueError("The first-frame wrist ramp requires episode progress")
        factor = torch.where(progress.cursor == progress.steps,
                             (progress.steps / scales.first_frame_wrist_ramp).clamp(max=1.0), 1.0)
        translation = translation * factor[:, None, None]
        rotation = rotation * factor[:, None, None]
    bounded = torch.cat((bounded[:, :40], translation.flatten(1), rotation.flatten(1)), dim=-1)
    q = goal.finger_command + scales.finger_rad * bounded[:, :40]
    ref_q = goal.wrist_pose[..., 3:]
    p = goal.wrist_pose[..., :3] + rotate(ref_q, scales.translation_m * translation)
    r = _unit(quaternion_product(ref_q, exp_so3(scales.rotation_rad * rotation)))
    requested = Command(q, torch.cat((p, r), dim=-1))
    prior_pose = history.previous_command.wrist_pose
    wrist_pose, infeasible = _checked_wrist_command(
        requested.wrist_pose, goal.wrist_pose, prior_pose, history.previous_wrist_twist, scales,
    )
    issued = Command(q.clamp(min=lower, max=upper), wrist_pose)
    return DecodedAction(raw, bounded, requested, issued, trajectory_twist(prior_pose, wrist_pose), infeasible, scales)


def _masked(mask: Tensor, a: Tensor, b: Tensor) -> Tensor:
    return torch.where(mask.reshape(mask.shape[0], *([1] * (a.ndim - 1))), a, b)


def reset_history(
    state: TrackingState, prior: ActionHistory | None = None, mask: Tensor | None = None,
) -> ActionHistory:
    zeros = state.finger_q.new_zeros((state.finger_q.shape[0], ACTION_DIM))
    older = zeros.repeat(1, WRIST_OLDER_ACTIONS) if WRIST_OBS else None
    if prior is None and mask is None:
        return ActionHistory(Command(state.finger_q, state.wrist_pose), state.wrist_twist, zeros, zeros.clone(), older)
    if prior is None or mask is None:
        raise ValueError("Partial history reset requires prior history and a world mask")
    return ActionHistory(
        Command(_masked(mask, state.finger_q, prior.previous_command.finger_q),
                _masked(mask, state.wrist_pose, prior.previous_command.wrist_pose)),
        _masked(mask, state.wrist_twist, prior.previous_wrist_twist),
        _masked(mask, zeros, prior.previous_action),
        _masked(mask, zeros, prior.previous_previous_action),
        None if older is None else _masked(mask, older, prior.older_actions),
    )


def commit_history(history: ActionHistory, decoded: DecodedAction, applied: Command | None = None) -> ActionHistory:
    """Use actual applied controller targets when the simulator exposes them."""
    command = decoded.issued if applied is None else applied
    twist = decoded.issued_wrist_twist if applied is None else trajectory_twist(history.previous_command.wrist_pose,
                                                                               applied.wrist_pose)
    older = None if history.older_actions is None else torch.cat(
        (history.previous_previous_action, history.older_actions[..., :-ACTION_DIM]), dim=-1)
    return ActionHistory(command, twist, decoded.bounded_action, history.previous_action, older)


def _vectors(*values: Tensor) -> Tensor:
    return torch.cat(tuple(value.reshape(len(value), -1) for value in values), dim=-1)


OBSERVATION_GROUPS = (
    ("proprioception", 80), ("wrist_state", 30), ("object_state", 15), ("relative_geometry", 27),
    ("surface_geometry", 12), ("reference_goal", 226), ("tracking_error", 190), ("previous_control", 174),
    ("gravity", 3),
) + ((("object_history", CAMERA_HISTORY * 18),) if CAMERA_OBS else ()) + (
    (("goal_preview", PREVIEW_WIDTH),) if PREVIEW_WIDTH else ()) + (
    (("command_rate", 1), ("privileged_domain", DOMAIN_FACTORS)) if TEACHER_OBS else ()) + (
    (("hand_role", HAND_ROLE_WIDTH),) if HAND_BRANCHES else ())
# One hand of the wrist-frame observation; the left hand comes first, then the right hand, then the wrist pair.
WRIST_HAND_GROUPS = (
    ("future_wrist", 9 * WRIST_FUTURE_FRAMES), ("future_finger", 20 * WRIST_FUTURE_FRAMES),
    ("future_object", 9 * WRIST_FUTURE_FRAMES), ("object_history", 9 * CAMERA_HISTORY), ("finger_state", 40),
    ("wrist_twist", 6), ("gravity", 3), ("actions", 26 * (2 + WRIST_OLDER_ACTIONS)),
)
if WRIST_OBS:  # the surface group stays, empty, so that dropping it is the identity
    OBSERVATION_GROUPS = tuple((f"{hand}_{name}", size) for hand in ("left", "right") for name, size in WRIST_HAND_GROUPS) + (
        ("right_wrist_in_left", 9), ("surface_geometry", 0)) + ((("hand_role", HAND_ROLE_WIDTH),) if HAND_BRANCHES else ())
OBSERVATION_DIM = sum(size for _, size in OBSERVATION_GROUPS)
_surface_group = tuple(name for name, _ in OBSERVATION_GROUPS).index("surface_geometry")
_surface_start = sum(size for _, size in OBSERVATION_GROUPS[:_surface_group])
_surface_width = OBSERVATION_GROUPS[_surface_group][1]
SURFACE_GEOMETRY_SLICE = slice(_surface_start, _surface_start + _surface_width)
OBSERVATION_DIM_WITHOUT_SURFACE = OBSERVATION_DIM - _surface_width


def preview_features(state: TrackingState, preview: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    """Per future goal frame: finger, wrist position, wrist orientation, object position and orientation error."""
    finger, wrist, cube = preview
    n, frames = finger.shape[:2]
    own_wrist = state.wrist_pose[:, None].expand_as(wrist)
    own_cube = state.object_pose[:, None].expand_as(cube)
    parts = (finger - state.finger_q[:, None], wrist[..., :3] - own_wrist[..., :3],
             orientation_error(own_wrist[..., 3:], wrist[..., 3:]), cube[..., :3] - own_cube[..., :3],
             orientation_error(own_cube[..., 3:], cube[..., 3:]))
    return torch.cat(tuple(part.reshape(n, frames, -1) for part in parts), dim=-1).reshape(n, -1)


def without_surface_geometry(features: Tensor) -> Tensor:
    """Remove the signed-distance columns from the full observation layout."""
    if features.shape[-1] != OBSERVATION_DIM:
        raise ValueError(f"Expected {OBSERVATION_DIM} observation columns")
    section = SURFACE_GEOMETRY_SLICE
    return torch.cat((features[..., :section.start], features[..., section.stop:]), dim=-1)


def wrist_observation(state: TrackingState, goal: TrackingGoal, history: ActionHistory, gravity: Tensor) -> Tensor:
    """The WRIST_OBS layout: everything each hand needs, expressed in its own current wrist frame."""
    if goal.preview is None or history.older_actions is None:
        raise ValueError("The wrist-frame observation needs the goals ahead and the last five actions")
    n, wrist = len(state.finger_q), state.wrist_pose
    finger_ahead, wrist_ahead, object_ahead = goal.preview
    measured = state.object_in_wrist
    if measured is None:  # no sensing model: the cube now, seen CAMERA_HISTORY times
        measured = _relative(wrist, state.object_pose[:, None])[:, None].expand(n, CAMERA_HISTORY, 2, 7)
    future_wrist = _pose6(_relative(wrist[:, None], wrist_ahead))
    future_object = _pose6(_relative(wrist[:, None], object_ahead[:, :, None]))
    object_history = _pose6(measured)
    inverse = conjugate(wrist[..., 3:])
    twist = torch.cat((rotate(inverse, state.wrist_twist[..., :3]), rotate(inverse, state.wrist_twist[..., 3:])), dim=-1)
    down = rotate(inverse, _unit(gravity)[:, None])
    actions = torch.cat((history.previous_action, history.previous_previous_action, history.older_actions),
                        dim=-1).unflatten(-1, (2 + WRIST_OLDER_ACTIONS, ACTION_DIM))
    hands = []
    for h in range(2):
        fingers = slice(20 * h, 20 * h + 20)
        hands += [future_wrist[:, :, h], finger_ahead[..., fingers], future_object[:, :, h], object_history[:, :, h],
                  state.finger_q[:, fingers], state.finger_qd[:, fingers], twist[:, h], down[:, h],
                  torch.cat((actions[..., fingers], actions[..., 40 + 3 * h:43 + 3 * h],
                             actions[..., 46 + 3 * h:49 + 3 * h]), dim=-1)]
    features = _vectors(*hands, _pose6(_relative(wrist[:, 0], wrist[:, 1])))
    if HAND_BRANCHES:
        if goal.hand_role is None:
            raise ValueError("DEXGYM_HAND_BRANCHES requires goals with the hand roles")
        features = torch.cat((features, goal.hand_role.reshape(n, -1).to(features.dtype)), dim=-1)
    return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def observation(state: TrackingState, goal: TrackingGoal, history: ActionHistory, gravity: Tensor,
                *, include_surface_geometry: bool = True, domain: Tensor | None = None) -> Tensor:
    if gravity.ndim == 1:
        gravity = gravity.expand(len(state.finger_q), 3)
    if WRIST_OBS:
        return wrist_observation(state, goal, history, gravity)
    rel_object = _relative(state.wrist_pose, state.object_pose[:, None])
    rel_wrists = _relative(state.wrist_pose[:, 0], state.wrist_pose[:, 1])
    goal_rel_object = _relative(goal.wrist_pose, goal.object_pose[:, None])
    goal_rel_wrists = _relative(goal.wrist_pose[:, 0], goal.wrist_pose[:, 1])
    goal_points = _local_points(goal.wrist_pose, goal.hand_points)
    points = _local_points(state.wrist_pose, state.hand_points)
    past = history.previous_command
    object_twist = state.object_twist
    extra = ()
    if CAMERA_OBS:
        if not GT_OBS and not OBJECT_TWIST_ESTIMATE:
            # The object twist columns stay in the layout as zeros; pose history replaces velocity.
            object_twist = torch.zeros_like(object_twist)
        measured = state.object_history
        if measured is None:
            measured = state.object_pose[:, None].expand(len(state.object_pose), CAMERA_HISTORY, 7)
        extra = (_pose6(_relative(state.wrist_pose[:, None], measured[:, :, None])),)
    surface = ()
    if include_surface_geometry:
        if state.surface_distance is None:
            raise ValueError("The full observation requires hand-to-object surface distances")
        surface = (state.surface_distance,)
    features = _vectors(
        state.finger_q, state.finger_qd,
        _pose6(state.wrist_pose), state.wrist_twist,
        _pose6(state.object_pose), object_twist,
        _pose6(rel_object), _pose6(rel_wrists), *surface,
        goal.finger_q, _pose6(goal.wrist_pose), _pose6(goal.object_pose), goal.object_twist, goal_points,
        _pose6(goal_rel_object), _pose6(goal_rel_wrists),
        goal.finger_q - state.finger_q, goal.wrist_pose[..., :3] - state.wrist_pose[..., :3],
        orientation_error(state.wrist_pose[..., 3:], goal.wrist_pose[..., 3:]),
        goal.object_pose[:, :3] - state.object_pose[:, :3],
        orientation_error(state.object_pose[:, 3:], goal.object_pose[:, 3:]), goal.object_twist - object_twist,
        goal_points - points,
        past.finger_q, _pose6(past.wrist_pose), history.previous_wrist_twist, history.previous_action,
        history.previous_action - history.previous_previous_action, gravity, *extra,
    )
    if PREVIEW_WIDTH:
        if goal.preview is None:
            raise ValueError("DEXGYM_GOAL_PREVIEW requires goals with their preview frames")
        features = torch.cat((features, preview_features(state, goal.preview)), dim=-1)
    if TEACHER_OBS:
        n = len(state.finger_q)
        rate = goal.rate if goal.rate is not None else features.new_ones(n)
        factors = features.new_ones((n, DOMAIN_FACTORS)) if domain is None else domain.expand(n, DOMAIN_FACTORS)
        features = torch.cat((features, rate.reshape(n, 1).to(features.dtype), factors.to(features.dtype)), dim=-1)
    if HAND_BRANCHES:
        if goal.hand_role is None:
            raise ValueError("DEXGYM_HAND_BRANCHES requires goals with the hand roles")
        features = torch.cat((features, goal.hand_role.reshape(len(features), -1).to(features.dtype)), dim=-1)
    return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def aggregate_contact_substeps(
    region_ids: Tensor, distance: Tensor, normal_force: Tensor, *,
    max_distance_m: float = CONTACT_MAX_DISTANCE_M, min_normal_force_n: float = CONTACT_MIN_REGION_LOAD_N,
) -> tuple[Tensor, Tensor]:
    """One active vote per region from its total load, plus the separate point-force peak."""
    if region_ids.ndim != 3 or distance.shape != region_ids.shape or normal_force.shape != region_ids.shape:
        raise ValueError("Contact inputs must have matching (world, substep, pair) axes")
    ids = region_ids.clamp(0, 11).to(torch.int64)
    valid = (region_ids >= 0) & (region_ids < 12) & (distance <= max_distance_m)
    valid &= torch.isfinite(distance) & torch.isfinite(normal_force)
    force = torch.where(valid, normal_force.clamp_min(0.0), 0.0)
    by_region = normal_force.new_zeros((*normal_force.shape[:2], 12))
    by_region.scatter_reduce_(-1, ids, force, reduce="amax")
    load = torch.zeros_like(by_region).scatter_add_(-1, ids, force)
    fraction = (load > min_normal_force_n).to(normal_force.dtype).mean(dim=1).reshape(-1, 2, 6)
    return fraction, by_region.amax(dim=1).reshape(-1, 2, 6)


def object_errors(state: TrackingState, goal: TrackingGoal) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        _norm(state.object_pose[..., :3] - goal.object_pose[..., :3]),
        _norm(orientation_error(state.object_pose[..., 3:], goal.object_pose[..., 3:])),
        _norm(state.object_twist[..., :3] - goal.object_twist[..., :3]),
        _norm(state.object_twist[..., 3:] - goal.object_twist[..., 3:]),
    )


def _pose_errors(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    return _norm(a[..., :3] - b[..., :3]), _norm(orientation_error(a[..., 3:], b[..., 3:]))


def _finite_state(state: TrackingState) -> Tensor:
    fields = (state.finger_q, state.finger_qd, state.wrist_pose, state.wrist_twist, state.object_pose,
              state.object_twist, state.hand_points)
    if state.surface_distance is not None:
        fields += (state.surface_distance,)
    return torch.isfinite(_vectors(*fields)).all(dim=-1)


def _finite_contacts(contacts: ContactSummary) -> Tensor:
    fields = (contacts.fraction, contacts.peak_normal_force, contacts.object_penetration[:, None],
              contacts.self_penetration[:, None], contacts.cross_penetration[:, None])
    return torch.isfinite(_vectors(*fields)).all(dim=-1)


def _legacy_scaled_action(action: Tensor, scales: ActionScales) -> Tensor:
    """Express each projected residual as a fraction of its original physical limit."""
    nominal = ActionScales()
    finger, translation, rotation = action.split((40, 6, 6), dim=-1)
    return torch.cat((finger * (scales.finger_rad / nominal.finger_rad),
                      translation * (scales.translation_m / nominal.translation_m),
                      rotation * (scales.rotation_rad / nominal.rotation_rad)), dim=-1)


def graded_penetration_cost(depth: Tensor, limits: GradedPenetrationTerminationConfig,
                            config: V1GRewardConfig) -> Tensor:
    """Interpolate the warning and persistent intervals and cap at the hard-stop cost."""
    warning = ((depth - limits.warning_m) / (limits.persistent_m - limits.warning_m)).clamp(0., 1.)
    persistent = ((depth - limits.persistent_m) / (limits.immediate_m - limits.persistent_m)).clamp(0., 1.)
    return (config.penetration_persistent_penalty * warning
            + (config.penetration_immediate_penalty - config.penetration_persistent_penalty) * persistent)


def reward(state: TrackingState, goal: TrackingGoal, contacts: ContactSummary | None, decoded: DecodedAction,
           history: ActionHistory, config: RewardConfig = RewardConfig(), *,
           termination_config: TerminationConfig | None = None,
           modeled_object_penetration: Tensor | None = None,
           contact_guidance: tuple[Tensor, Tensor] | None = None,
           hand_engagement: tuple[Tensor, float] | None = None) -> RewardBreakdown:
    p, r, v, w = object_errors(state, goal)
    errors = (p / config.position_m, r / config.rotation_rad,
              v / config.linear_velocity_m_s, w / config.angular_velocity_rad_s)
    if config.object_term_weights is None:
        object_score = torch.exp(-errors[0] - errors[1] - errors[2] - errors[3])
    else:
        object_score = sum(weight * torch.exp(-error)
                           for weight, error in zip(config.object_term_weights, errors, strict=True))
    contact_bonus = 0.
    if contact_guidance is not None:
        phase, contact_bonus = contact_guidance
        if config.object_term_weights is None or config.object_term_weights[-1] != .1:
            raise ValueError("Round 3 contact guidance requires the weighted R0 object reward")
        spin = torch.exp(-errors[-1])
        base = object_score - .1 * spin
        object_score = torch.where(phase, (8. / 9.) * base + .2 * spin, object_score)
    q_error = (state.finger_q - goal.finger_q).reshape(-1, 2, 20).abs().mean(dim=-1)
    key_error = _norm(_local_points(state.wrist_pose, state.hand_points)
                      - _local_points(goal.wrist_pose, goal.hand_points)).mean(dim=-1)
    wp, wr = _pose_errors(state.wrist_pose, goal.wrist_pose)
    op, ort = _pose_errors(_relative(state.wrist_pose, state.object_pose[:, None]),
                           _relative(goal.wrist_pose, goal.object_pose[:, None]))
    wrist_score = torch.exp(-wp / config.wrist_position_m - wr / config.wrist_rotation_rad)
    relative_score = torch.exp(-op / config.relative_position_m - ort / config.relative_rotation_rad)
    if hand_engagement is not None:  # a free hand follows its own reference, not the object
        engaged, free_share = hand_engagement
        relative_score = engaged * relative_score + (1. - engaged) * wrist_score
    hand_per_side = (.25 * torch.exp(-q_error / config.finger_rad)
                     + .40 * torch.exp(-key_error / config.keypoint_m)
                     + .20 * wrist_score
                     + .15 * relative_score)
    if hand_engagement is None:
        hand_score = hand_per_side.mean(dim=-1)
    else:
        from .hand_engagement import hand_shares

        hand_score = (hand_shares(engaged, free_share) * hand_per_side).sum(dim=-1)
    action = decoded.bounded_action
    first = action - history.previous_action
    second = first - (history.previous_action - history.previous_previous_action)
    if isinstance(config, V1GRewardConfig):
        # History stores radially projected requested residuals at the run's action scales.
        action = _legacy_scaled_action(action, decoded.scales)
        first = _legacy_scaled_action(first, decoded.scales)
        second = _legacy_scaled_action(second, decoded.scales)
    requested = decoded.requested
    regularizers = {
        "action_rate": config.action_rate_weight * first.square().mean(dim=-1),
        "action_acceleration": config.action_acceleration_weight * second.square().mean(dim=-1),
        "wrist_residual": config.wrist_residual_weight * action[:, 40:].square().mean(dim=-1),
        "finger_boundary": config.boundary_weight * (requested.finger_q - decoded.issued.finger_q).abs().mean(dim=-1),
    }
    if WRIST_TURN_COST:
        regularizers["wrist_turn"] = WRIST_TURN_COST * wrist_turn_cost(decoded.issued_wrist_twist, history.previous_wrist_twist)
    penalizes_penetration = isinstance(config, V1GRewardConfig) and config.penalizes_penetration
    if penalizes_penetration:
        if not isinstance(termination_config, GradedPenetrationTerminationConfig):
            raise ValueError("V1-G reward requires the graded penetration limits")
        depth = contacts.object_penetration if contacts is not None else modeled_object_penetration
        if depth is None or depth.shape != p.shape:
            raise ValueError("V1-G reward requires measured or modeled hand-object depth per world")
        regularizers["hand_object_penetration"] = graded_penetration_cost(depth, termination_config, config)
    regularization = sum(regularizers.values())
    total = config.object_weight * object_score + config.hand_weight * hand_score - regularization + contact_bonus
    finite = (_finite_state(state) & torch.isfinite(total)
              & torch.isfinite(decoded.raw_action).all(dim=-1) & ~decoded.command_infeasible)
    if penalizes_penetration:
        finite &= torch.isfinite(depth)
    if contacts is not None:
        finite &= _finite_contacts(contacts) & ~(contacts.solver_failure | contacts.overflow)

    def safe(value):
        return torch.where(finite, value, 0.0)

    return RewardBreakdown(safe(total), safe(object_score), safe(hand_score), safe(regularization),
                           {name: safe(value) for name, value in regularizers.items()})


def reset_progress(start_frame: Tensor, prior: TaskProgress | None = None, mask: Tensor | None = None, *,
                   graded_penetration: bool = False) -> TaskProgress:
    zeros = torch.zeros_like(start_frame)
    if prior is None and mask is None:
        counters = (start_frame.clone(), zeros, zeros.clone(), zeros.clone())
    elif prior is None or mask is None:
        raise ValueError("Partial progress reset requires prior progress and a world mask")
    else:
        counters = (torch.where(mask, start_frame, prior.cursor), torch.where(mask, zeros, prior.steps),
                    torch.where(mask, zeros, prior.position_failure_steps),
                    torch.where(mask, zeros, prior.rotation_failure_steps))
    if isinstance(prior, GradedPenetrationProgress):
        return GradedPenetrationProgress(*counters, torch.where(mask, zeros, prior.hand_object_penetration_steps))
    if graded_penetration:
        return GradedPenetrationProgress(*counters, zeros.clone())
    return TaskProgress(*counters)


def held(progress: TaskProgress) -> Tensor | None:
    """Worlds inside the start hold (their goal stays at the start frame, at rest); None without a hold."""
    return progress.steps < START_HOLD if START_HOLD > 0 else None


def goals_ahead(progress: TaskProgress, num_states: int | Tensor) -> Tensor:
    """(worlds, WRIST_FUTURE_FRAMES) reference frames the coming controls aim at: the first is next_goal_index, the
    remaining start hold counts as standing still, and the last frame repeats after the end."""
    ahead = torch.arange(*WRIST_FUTURE, device=progress.cursor.device)
    waiting = (START_HOLD - progress.steps).clamp_min(0)
    frames = progress.cursor[:, None] + (ahead - waiting[:, None]).clamp_min(0)
    if isinstance(num_states, int):
        return frames.clamp(max=num_states - 1)
    return torch.minimum(frames, num_states[:, None] - 1)


def next_goal_index(progress: TaskProgress, num_states: int = REFERENCE_STATES) -> Tensor:
    following = (progress.cursor + 1).clamp(max=num_states - 1)
    hold = held(progress)
    return following if hold is None else torch.where(hold, progress.cursor, following)


# Finger stop of the robot (DEXGYM_FINGER_STOP="STOP,SOFT,WEIGHT[,BAND]", degrees and reward): the robot limits every finger
# command to BAND from the reading (default 17.2 deg, the session's 0.30 rad; since 2026-12-24 the policy's own runtime: 11.46) and stops the run when a finger is still more than 20 deg from it, e.g. pushed
# aside by the block. An attempt then fails at STOP; beyond SOFT each joint costs WEIGHT * x^2 / (1 + x), x = 1 at STOP.
# The simulator and the imagined rollouts use the same rule.
FINGER_STOP = tuple(float(x) for x in os.environ["DEXGYM_FINGER_STOP"].split(",")) if os.environ.get("DEXGYM_FINGER_STOP") else None
if FINGER_STOP is not None and not (len(FINGER_STOP) in (3, 4) and 0 < FINGER_STOP[1] < FINGER_STOP[0] and FINGER_STOP[2] >= 0):
    raise ValueError('DEXGYM_FINGER_STOP="STOP,SOFT,WEIGHT[,BAND]" needs 0 < SOFT < STOP and WEIGHT >= 0')


def finger_stop(issued: Tensor, finger_q: Tensor, previous_q: Tensor | None, zero: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """(stopped, cost) per world from the issued finger command and the true angles after and before the control; zero = true minus read."""
    stop, soft, weight = radians(FINGER_STOP[0]), radians(FINGER_STOP[1]), FINGER_STOP[2]
    band = radians(FINGER_STOP[3]) if len(FINGER_STOP) == 4 else .30
    read = finger_q if zero is None else finger_q - zero
    over = ((issued - read).abs() - soft).clamp_min(0.) / (stop - soft)
    sent = issued
    if previous_q is not None:
        before = previous_q if zero is None else previous_q - zero
        sent = torch.maximum(torch.minimum(issued, before + band), before - band)
    return (sent - read).abs().amax(-1) > stop, weight * (over.square() / (1. + over)).sum(-1)


def advance(progress: TaskProgress, state: TrackingState, goal: TrackingGoal, contacts: ContactSummary | None,
            horizon: int | Tensor, *, dropped: Tensor | None = None, raw_action: Tensor | None = None,
            command_infeasible: Tensor | None = None,
            modeled_object_penetration: Tensor | None = None,
            orientation_relaxation: Tensor | None = None,
            num_states: int = REFERENCE_STATES,
            config: TerminationConfig = TerminationConfig()) -> Transition:
    """Finalize one solved control interval, then advance the reference cursor."""
    moving = progress.cursor < num_states - 1
    cursor = next_goal_index(progress, num_states)
    steps = progress.steps + moving.to(progress.steps.dtype)
    p, r, _, _ = object_errors(state, goal)
    p_run = torch.where(p > config.position_m, progress.position_failure_steps + 1, 0)
    rotation_limit, rotation_steps = config.rotation_rad, config.persistence_steps
    if orientation_relaxation is not None:
        from .round3_task import orientation_limits

        rotation_limit, rotation_steps = orientation_limits(orientation_relaxation, cursor, rotation_limit, rotation_steps)
    r_run = torch.where(r > rotation_limit, progress.rotation_failure_steps + 1, 0)
    numerical = ~_finite_state(state)
    if contacts is not None:
        numerical |= ~_finite_contacts(contacts) | contacts.solver_failure | contacts.overflow
    if raw_action is not None:
        numerical |= ~torch.isfinite(raw_action).all(dim=-1)
    counters = (cursor, steps, p_run, r_run)
    if isinstance(config, GradedPenetrationTerminationConfig):
        depth = contacts.object_penetration if contacts is not None else modeled_object_penetration
        previous = (progress.hand_object_penetration_steps if isinstance(progress, GradedPenetrationProgress)
                    else torch.zeros_like(steps))
        penetration_run = previous
        if depth is None:
            if config.terminate_on_penetration:
                raise ValueError("Graded termination requires measured or modeled hand-object depth per world")
        else:
            if depth.shape != steps.shape:
                raise ValueError("Hand-object depth must be recorded per world")
            numerical |= ~torch.isfinite(depth)
            penetration_run = torch.where(moving, torch.where(depth > config.persistent_m, previous + 1, 0), previous)
        updated = GradedPenetrationProgress(*counters, penetration_run)
    else:
        updated = TaskProgress(*counters)
    failure = numerical | (p_run >= config.persistence_steps) | (r_run >= rotation_steps)
    if contacts is not None:
        failure |= contact_termination_mask(contacts, config, progress=updated)
    elif isinstance(config, GradedPenetrationTerminationConfig) and config.terminate_on_penetration:
        failure |= _graded_penetration_failure(depth, config, updated)
    if dropped is not None:
        failure = failure | dropped
    if command_infeasible is not None:
        failure = failure | command_infeasible
    failure &= moving
    end = moving & ~failure & (cursor == num_states - 1)
    timeout = moving & ~failure & ~end & (steps >= horizon)
    return Transition(updated, failure, end, timeout, moving & numerical)
