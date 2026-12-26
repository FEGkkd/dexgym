"""Training-only sensing model for the deployed S0 policy: noisy, delayed, low-rate observations.

The actor keeps its observation layout. This module only changes the values that feed the existing
columns, so that physical collection, imagination and Native evaluation all see what the real system
measures:
* object pose from a pose estimator plus filter: bias, white noise, latency, low-rate refresh with hold,
  occlusion dropouts, and an object twist estimated from the measured poses;
* finger encoders: bias and white noise; arm forward kinematics for the wrists: noise and latency;
* finger commands that may reach the hand one control late.

With DEXGYM_WRIST_OBS=1 the sensing is simpler: at every control the cube is measured (calibration error and white noise)
against both measured wrists of that same control, and the policy sees the last CAMERA_HISTORY of these relative poses,
DEXGYM_GT_OBJECT_DELAY controls late. Joint angles, rates and wrists get small noise. There are no dropouts.
DEXGYM_VISION_CUBE=1 (wrist layout only) replaces this by the live camera tracker the policy will run on: new poses come at
the camera rate and are held in between, with calibration error, slow drift, frame noise, rare bad frames and short losses.

All random draws are counter-based hashes of (episode seed, episode step, channel). The perceived
observation is therefore a pure function of the true state and a small running state stored in the task
memory, which makes it identical in physical collection, imagination, checkpoints and replays.
"""

from dataclasses import dataclass, asdict, field
import os
from math import radians, sqrt

import torch

from .domain import gap_level
from .mdp import (CAMERA_HISTORY, CAMERA_OBS, CONTROL_DT, GT_OBS, TEACHER_OBS, WRIST_OBS, TrackingState, conjugate, log_so3,
                  quaternion_product, rotate, _relative, _unit)


def _abd_limits():
    """DEXGYM_ABD_LIMITS="FREE_RAD,CLOSING_RAD": real-hand finger abduction (J1) range and neighbor blocking."""
    value = os.environ.get("DEXGYM_ABD_LIMITS")
    return None if not value else tuple(float(v) for v in value.split(","))


# Abduction joint (J1) of index, middle, ring, pinky per hand; +J1 turns every finger toward the pinky side.
ABD_JOINTS = (slice(5, 18, 4), slice(25, 38, 4))


def abd_violation(finger_q, limits):
    """Radians by which J1 commands leave the free range or close on a neighbor beyond the blocking angle."""
    free, closing = limits
    total = finger_q.new_zeros(finger_q.shape[:-1])
    for joints in ABD_JOINTS:
        abd = finger_q[..., joints]
        total = total + (abd.abs() - free).clamp_min(0.).sum(-1)
        total = total + (abd[..., :-1] - abd[..., 1:] - closing).clamp_min(0.).sum(-1)
    return total


def project_abd(finger_q, limits):
    """What the real hand reaches: J1 clipped to the free range and neighbors stopped where they touch."""
    free, closing = limits
    hands = []
    for h, joints in enumerate(ABD_JOINTS):
        hand = finger_q[..., 20 * h:20 * h + 20]
        abd = hand[..., joints.start - 20 * h:joints.stop - 20 * h:joints.step].clamp(-free, free)
        for _ in range(4):
            half = .5 * (abd[..., :-1] - abd[..., 1:] - closing).clamp_min(0.)
            zero = half[..., :1] * 0.
            abd = abd - torch.cat((half, zero), dim=-1) + torch.cat((zero, half), dim=-1)
        # Rebuild the hand out of place (the projection sits on the actor gradient path).
        columns = list(hand.unbind(-1))
        for k, value in enumerate(abd.unbind(-1)):
            columns[joints.start - 20 * h + 4 * k] = value
        hands.append(torch.stack(columns, dim=-1))
    return torch.cat(hands, dim=-1)


def _arm_limit(index, default):
    value = os.environ.get("DEXGYM_ARM_LIMITS")
    return default if not value else float(value.split(",")[index])


def _range(name):
    value = os.environ.get(name)
    return tuple(float(x) for x in value.split(",")) if value else None


# DEXGYM_SENSING_NOISE=F scales every noise and calibration error of the sensing below (not its delays); default 1.
_NOISE = float(os.environ.get("DEXGYM_SENSING_NOISE", 1.))
_WRIST_NOISE = tuple(float(x) for x in os.environ.get("DEXGYM_WRIST_NOISE", "1,0.5").split(","))
_VISION = os.environ.get("DEXGYM_VISION_CUBE") == "1"
if _VISION and not WRIST_OBS:
    raise ValueError("DEXGYM_VISION_CUBE=1 needs DEXGYM_WRIST_OBS=1")


# DEXGYM_VISION_RANGES="PERIOD_LO,PERIOD_HI,LOSS_PROB,JITTER_MM,JITTER_DEG" (training only): controls between camera frames, chance of a short
# loss per second and frame noise. Measured on the robot (2026-12-24): 59.5 Hz, one loss in 17 runs, 0.6 mm and 0.9 deg.
_VISION_RANGES = tuple(float(x) for x in os.environ.get("DEXGYM_VISION_RANGES", "1.67,2.5,.12,2,2").split(","))


_ARM_DEAD = _range("DEXGYM_ARM_DEAD")
if _ARM_DEAD is not None and not (WRIST_OBS and 0 <= _ARM_DEAD[0] <= _ARM_DEAD[1] and all(x == int(x) for x in _ARM_DEAD)):
    raise ValueError("DEXGYM_ARM_DEAD needs DEXGYM_WRIST_OBS=1 and two whole numbers LO,HI")
_ARM_PAST = 0 if _ARM_DEAD is None else int(_ARM_DEAD[1])  # issued wrist commands remembered


@dataclass(frozen=True)
class VisionConfig:
    """Live 6D tracking of the cube. Measured (realtime6d_20261210, one D435, 10 takes, 32500 samples at 50 Hz): position error
    3.6 / 7.8 / 11 / 35 mm and rotation error 4.4 / 8.9 / 11 / 23 deg at the 50 / 90 / 95 / 99th percentile, 30 Hz; the
    error keeps a correlation of 0.45 after 3 controls and 0.12 after 20.  This model: 6.4 / 10.2 / 13.9 mm (50 / 90 / 99) and
    5.0 / 8.0 / 11.3 deg, so everyday errors are covered and the worst 1 % is lighter than measured."""

    period_steps: tuple = _VISION_RANGES[:2]  # controls between camera frames, one value per episode: 30 to 20 Hz
    drift_steps: int = 20              # knot spacing of the slow error
    drift_position_m: float = _NOISE * .0015
    drift_rotation_rad: float = _NOISE * radians(2.)
    # DEXGYM_BAD_FRAMES overrides the probability (0: only the everyday errors; chris, 2026-12-24)
    bad_frame_probability: float = float(os.environ.get("DEXGYM_BAD_FRAMES", .01))  # such a frame has bad_frame_factor times the frame noise
    bad_frame_factor: float = 4.
    loss_window_steps: int = 50        # in each window the tracker loses the cube once with this probability,
    loss_probability: float = _VISION_RANGES[2]  # for loss_steps controls; the last pose is held
    loss_steps: tuple = (5, 15)
    # Errors about the block's long axis (DEXGYM_SPIN_ERROR="PROB,JUMP_DEG,SLOW_DEG", training only). On the robot (2026-12-23) single
    # poses were off by 6-21 deg about it in 4 % of the pictures, where the hands cover most of the second long face.
    spin_error: tuple = tuple(float(x) for x in os.environ.get("DEXGYM_SPIN_ERROR", "0,0,0").split(","))


@dataclass(frozen=True)
class PerceptionConfig:
    """Full-scale perturbations; a curriculum scale in [0, 1] multiplies amplitudes and probabilities."""

    # Camera-only sensing (DEXGYM_CAMERA_OBS=1) uses the wider estimated camera model: 60-160 ms latency,
    # 12.5-25 Hz, 0.5-1 s hand occlusions, larger noise and extrinsic bias.
    object_position_sigma_m: float = _NOISE * (_VISION_RANGES[3] * 1e-3 if _VISION else .003 if CAMERA_OBS else .002)
    object_position_bias_m: float = _NOISE * (.005 if CAMERA_OBS else .003)
    object_rotation_sigma_rad: float = _NOISE * radians(_VISION_RANGES[4] if _VISION else 2. if CAMERA_OBS else 1.5)
    object_rotation_bias_rad: float = _NOISE * radians(4. if _VISION else 3. if CAMERA_OBS else 2.)
    object_latency_steps: tuple = (3, 8) if CAMERA_OBS else (1, 3)
    object_refresh_steps: tuple = (2, 4) if CAMERA_OBS else (2, 3)
    dropout_probability: float = .005 if CAMERA_OBS else .02
    dropout_steps: tuple = (25, 50) if CAMERA_OBS else (2, 10)
    object_twist_alpha: float = .3
    # DEXGYM_FINGER_NOISE_DEG, DEXGYM_WRIST_NOISE="MM,DEG": noise of one reading.  The robot's (2026-12-25, second differences of five
    # runs): fingers 0.07 deg, hand positions at most 0.3 mm.  The defaults are 8 and 3 times that, and the finger speed, a difference
    # of two readings, gets 0.7 rad/s of noise instead of 0.15.
    finger_sigma_rad: float = _NOISE * (radians(float(os.environ["DEXGYM_FINGER_NOISE_DEG"])) if os.environ.get("DEXGYM_FINGER_NOISE_DEG") else .01)
    finger_bias_rad: float = _NOISE * .02
    finger_velocity_sigma: float = _NOISE * .05
    wrist_position_sigma_m: float = _NOISE * _WRIST_NOISE[0] * 1e-3
    wrist_rotation_sigma_rad: float = _NOISE * radians(_WRIST_NOISE[1])
    wrist_linear_velocity_sigma: float = _NOISE * .01
    wrist_angular_velocity_sigma: float = _NOISE * .05
    wrist_latency_probability: float = .5
    finger_command_delay_probability: float = 0. if CAMERA_OBS else .5
    # Real finger actuators: per-episode first-order lag in seconds and a command deadband (camera mode).
    # DEXGYM_FINGER_LAG="lo,hi" widens the per-episode range (training only, teacher robustness).
    finger_lag_s: tuple | None = (tuple(float(x) for x in os.environ["DEXGYM_FINGER_LAG"].split(","))
                                  if os.environ.get("DEXGYM_FINGER_LAG") else {
        "legacy": (.025, .06), "nov12": (0., 0.), "r17": (.01, .01),
    }[os.environ.get("DEXGYM_CUBE1_RESPONSE", "legacy")]) if CAMERA_OBS else None
    finger_deadband_rad: float = (
        .02 if CAMERA_OBS and os.environ.get("DEXGYM_CUBE1_RESPONSE") != "nov12" else 0.
    )
    # Standing error of every finger joint: the hand settles this far from its command (uniform per joint and episode; training only).
    # Measured on the robot (2026-12-23): 0.017 rad rms, 0.039 rad largest, much the same in every run.
    finger_offset_rad: float = float(os.environ.get("DEXGYM_FINGER_OFFSET", 0.))
    # "LO,HI" deg: how much further every finger really is bent than its encoders say, uniform per finger and episode, the same for its
    # three bending joints. Commands and readings shift together, so the policy cannot see it (training only). Not measured on the robot:
    # six robot runs replayed in the lab stick like the robot at +1 to +3 deg and do not at 0 (2026-12-23).
    finger_zero_deg: tuple | None = _range("DEXGYM_FINGER_ZERO")
    # DEXGYM_SIDE_ZERO=DEG: the same error of the ten sideways joints, each on its own within +- DEG (the two-arm exam's hands: 95 % within 3.0, at most 3.8).
    side_zero_deg: float = float(os.environ.get("DEXGYM_SIDE_ZERO") or 0.)
    # DEXGYM_HAND_REACH="LO,HI" (deg): middle, ring and little finger of one hand together stand this much more closed than they read, on top of their own zero error
    # (six robot runs of 2026-12-25: the right ones reach the block late or not at all, about 4 deg short).
    # A third number INNER (0 to 1): the share of hands in which it is index, middle and ring finger instead (take6, 2026-12-25: with these three 6 deg short the
    # left hand alone loses the block in 24 of 24 two-arm tries, the right hand with its outer three short in 4 of 24).
    hand_reach_deg: tuple | None = _range("DEXGYM_HAND_REACH")
    # Random action masking (DEXGYM_ACTION_MASK="PROB,JOINTS,STEPS", training only; chris, 2026-12-24): at every control without a running
    # mask, with PROB, JOINTS random finger joints of both hands together keep the last command that reached them for 1..STEPS controls
    # (the upper end grows from 1 with DEXGYM_GAP_RAMP). Late, unequal and lost motor commands; the policy is not told. Wrists go on.
    action_mask: tuple | None = _range("DEXGYM_ACTION_MASK")
    abd_limits: tuple | None = field(default_factory=_abd_limits)
    # Deployment structure (camera mode). The wrists come from arm forward kinematics in each arm's base and the
    # object from the cameras, so a per-arm calibration error offsets each hand against the object: the arm
    # reaches its command in its own frame, and the perceived wrist agrees with the command, while the true hand
    # sits off by the error. Per episode and arm, uniform per axis.
    # Off by default: the localisation system calibrates the arm bases (chris, 2026-12-12).
    # DEXGYM_HAND_OFFSET="MM,DEG" (training only) turns it on: on the robot 2-3 mm per hand remain after the installed
    # correction (contacts of eight runs, 2026-12-24), and such an offset helps to let the block's free end sink.
    wrist_bias_position_m: float = 1e-3 * (_range("DEXGYM_HAND_OFFSET") or (0., 0.))[0]
    wrist_bias_rotation_rad: float = radians((_range("DEXGYM_HAND_OFFSET") or (0., 0.))[1])
    # Finger velocities as the deployed controller builds them: the 50 Hz difference of the measured positions.
    finger_velocity_from_position: bool = CAMERA_OBS
    # Finger state age at the control tick (camera mode): the hand publishes at 120 Hz, so the newest sample is
    # 0-8.3 ms old, plus ~1 ms transport; drawn every control step, applied by interpolating the true angles.
    finger_latency_ms: tuple | None = (1., 9.3) if CAMERA_OBS else None
    # Hand landmarks from forward kinematics of the measured finger angles and wrists (needs `landmarks`).
    landmarks_from_measured: bool = CAMERA_OBS
    # Real arm under the wrist (applies at arm scale 1): first-order lag toward the commanded wrist pose,
    # with wrist speed caps; per-episode factors in [1 - spread, 1 + spread].
    # DEXGYM_ARM_LIMITS="LINEAR_M_S,ANGULAR_RAD_S,LAG_S" overrides the arm for training and evaluation alike.
    arm_linear_speed_m_s: float = field(default_factory=lambda: _arm_limit(0, .2))
    arm_angular_speed_rad_s: float = field(default_factory=lambda: _arm_limit(1, .8))
    arm_lag_s: float = field(default_factory=lambda: _arm_limit(2, .1))
    arm_spread: float = float(os.environ.get("DEXGYM_ARM_SPREAD", .2))  # per-episode lag and speed-cap spread
    # DEXGYM_ARM_DEAD="LO,HI" (whole controls, one value per episode): the arm starts to follow a wrist command only after this dead time,
    # then with the lag above. 21 robot runs (2026-12-25): 80 ms dead time and 40 ms lag fit best (1.6 mm, 1.5 deg), a lag alone gives 2.0 mm, 2.4 deg.
    arm_dead_steps: tuple | None = _ARM_DEAD
    # Privileged Teacher: the object pose and twist are the simulator's (the Student will not observe them), while
    # proprioception, finger command delay and the arm model keep their perturbations.
    object_ground_truth: bool = TEACHER_OBS
    # Ground-truth observation (DEXGYM_GT_OBS=1): the perceived state is the true state; the pose history is the
    # true object pose at t, t-1, ..., t-3. Only the actuation side (sent_finger, sent_wrist) stays modeled.
    ground_truth_observation: bool = GT_OBS
    # Ground-truth object delay (DEXGYM_GT_OBJECT_DELAY="LO,HI,PROB", training only): with probability PROB an
    # episode observes the true object pose history LO..HI controls late (uniform per episode) and an object twist
    # differenced from that late history; otherwise it is observed without delay.
    gt_object_delay: tuple | None = (tuple(float(x) for x in os.environ["DEXGYM_GT_OBJECT_DELAY"].split(","))
                                     if os.environ.get("DEXGYM_GT_OBJECT_DELAY") else None)
    # Measurement errors on top of the ground-truth observation (DEXGYM_GT_OBS_NOISE=1, needs a delay setting): every
    # cube pose of the history carries the episode's calibration error and its own white noise, finger angles their
    # bias and noise. The twist is the true late one with noise, as from the real pose filter.
    gt_noise: bool = os.environ.get("DEXGYM_GT_OBS_NOISE") == "1"
    gt_twist_sigma: tuple = (.02, .10)  # m/s, rad/s

    vision: VisionConfig | None = field(default_factory=lambda: VisionConfig() if _VISION else None)

    def to_dict(self):
        values = asdict(self)
        if self.vision is None:  # as before this option existed
            del values["vision"]
        elif not any(self.vision.spin_error):
            del values["vision"]["spin_error"]
        if not self.finger_offset_rad:
            del values["finger_offset_rad"]
        if self.finger_zero_deg is None:
            del values["finger_zero_deg"]
        if not self.side_zero_deg:
            del values["side_zero_deg"]
        if self.hand_reach_deg is None:
            del values["hand_reach_deg"]
        if self.action_mask is None:
            del values["action_mask"]
        if self.arm_dead_steps is None:
            del values["arm_dead_steps"]
        return values


# Running state columns (per world).
_SEED, _SCALE, _AGE, _DROP = 0, 1, 2, 3
EASY_LAG_S = .06  # upper end of the finger lag where DEXGYM_GAP_RAMP starts: what new1_g was trained with
_GT_DELAY_MAX = int(os.environ["DEXGYM_GT_OBJECT_DELAY"].split(",")[1]) if os.environ.get("DEXGYM_GT_OBJECT_DELAY") else 0
_RING_POSES = max(9 if CAMERA_OBS else 4, _GT_DELAY_MAX + CAMERA_HISTORY + 1 if _GT_DELAY_MAX else 0)
_R = 4 + 7 * _RING_POSES
_RING = slice(4, _R)          # true object pose at t, t-1, ...
_HELD = slice(_R, _R + 7)     # last delivered object pose measurement
_TWIST = slice(_R + 7, _R + 13)  # estimated object twist (linear, angular)
_WRIST = slice(_R + 13, _R + 27)  # true wrist poses at t
_WRIST_PREVIOUS = slice(_R + 27, _R + 41)
_PENDING = slice(_R + 41, _R + 81)  # last finger command (lag mode: the command the hand is tracking)
_ARM_SCALE = _R + 81          # arm curriculum value of this episode (0 = the wrist follows commands exactly)
_HISTORY = slice(_R + 82, _R + 82 + 7 * CAMERA_HISTORY)  # delivered measurements, newest first (camera mode)
_E = _R + 82 + (7 * CAMERA_HISTORY if CAMERA_OBS else 0)
_FINGER = slice(_E, _E + 40)               # true finger angles at t (camera mode)
_FINGER_PREVIOUS = slice(_E + 40, _E + 80)  # true finger angles at t-1 (camera mode)
_FINGER_EARLIER = slice(_E + 80, _E + 120)  # true finger angles at t-2 (camera mode)
PERCEPTION_WIDTH = _E + (120 if CAMERA_OBS else 0)
if WRIST_OBS:  # own compact layout; the columns above, except the first four, do not exist
    _RELATIVE_POSES = _GT_DELAY_MAX + CAMERA_HISTORY
    _RELATIVE = slice(4, 4 + 14 * _RELATIVE_POSES)  # measured cube in the left and right wrist at t, t-1, ...
    _PENDING = slice(_RELATIVE.stop, _RELATIVE.stop + 40)
    _ARM_SCALE = _PENDING.stop
    _MASK_START, _MASK_LEFT = _AGE, _DROP  # free columns of this layout: the running action mask
    _ARM_COMMANDS = slice(_ARM_SCALE + 1, _ARM_SCALE + 1 + 14 * _ARM_PAST)  # wrist commands issued at t-1, t-2, ... (DEXGYM_ARM_DEAD)
    PERCEPTION_WIDTH = _ARM_COMMANDS.stop

_MASK32 = 0xFFFFFFFF


def _mix(x):
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & _MASK32
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & _MASK32
    return x ^ (x >> 16)


_CHANNEL_KEYS = {}  # per device: channel id times its constant, already reduced to 32 bits


def _channel_keys(device):
    """The compiler folds arange * constant into its 32-bit loop index, where this constant does not fit; a table has the same values."""
    if device not in _CHANNEL_KEYS:
        _CHANNEL_KEYS[device] = (torch.arange(1024, dtype=torch.int64, device=device) * 0xC2B2AE3D) & _MASK32
    return _CHANNEL_KEYS[device]


def hash_uniform(seed, step, channels):
    """Counter-based uniforms in (0, 1): (worlds,) seeds and steps, (C,) channel ids -> (worlds, C)."""
    seed = seed.to(torch.int64)[:, None]
    step = step.to(torch.int64)[:, None]
    channels = channels.to(device=seed.device, dtype=torch.int64)[None]
    x = _mix((seed * 0x9E3779B1) & _MASK32)
    x = _mix((x + (step + 7) * 0x85EBCA77) & _MASK32)
    x = _mix((x + (_channel_keys(x.device)[channels[0]][None] if torch.compiler.is_compiling() else channels * 0xC2B2AE3D)) & _MASK32)
    return ((x >> 8).to(torch.float32) + .5) / float(1 << 24)


def hash_normal(seed, step, first_channel, count):
    channels = torch.arange(first_channel, first_channel + 2 * count, device=seed.device)
    u = hash_uniform(seed, step, channels)
    return torch.sqrt(-2. * torch.log(u[:, 0::2])) * torch.cos(2. * torch.pi * u[:, 1::2])


def _axis_angle_quat(vector):
    half = .5 * torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return torch.cat((.5 * torch.sinc(half / torch.pi) * vector, half.cos()), dim=-1)


def _rotated(vector, quat):
    """Apply a small world rotation; a zero rotation returns the quaternion unchanged."""
    moved = _unit(quaternion_product(_axis_angle_quat(vector), quat))
    return torch.where((vector != 0).any(-1, keepdim=True), moved, quat)


_EPISODE = -1  # step index used for per-episode draws


class Perception:
    """Pure functions over the running state; `scale` is the curriculum value used for new episodes."""

    def __init__(self, config=PerceptionConfig()):
        if config.finger_zero_deg is not None and not WRIST_OBS:
            raise ValueError("DEXGYM_FINGER_ZERO needs DEXGYM_WRIST_OBS=1")
        if config.hand_reach_deg is not None and config.finger_zero_deg is None:
            raise ValueError("DEXGYM_HAND_REACH needs DEXGYM_FINGER_ZERO")
        if config.side_zero_deg and (config.finger_zero_deg is None or not 0. < config.side_zero_deg <= 10.):
            raise ValueError("DEXGYM_SIDE_ZERO needs DEXGYM_FINGER_ZERO and at most 10 deg")
        if config.hand_reach_deg is not None and not (len(config.hand_reach_deg) in (2, 3) and config.hand_reach_deg[0] <= config.hand_reach_deg[1]
                                                      and (len(config.hand_reach_deg) == 2 or 0. <= config.hand_reach_deg[2] <= 1.)):
            raise ValueError('DEXGYM_HAND_REACH="LO,HI[,INNER]" needs LO <= HI and INNER from 0 to 1')
        if config.action_mask is not None and (not WRIST_OBS or config.finger_lag_s is None):
            raise ValueError("DEXGYM_ACTION_MASK needs DEXGYM_WRIST_OBS=1 and the finger lag, which remembers the last command")
        self.config = config
        self.scale = 1.
        self.contact_transfer = None
        self.arm_scale = 0.
        self.gap = 1.  # level of the finger zero, the longer finger lag and the longest action mask; see set_gap
        # (finger_q, wrist_pose) -> hand landmarks; attached by the environment.
        self.landmarks = None

    # Per-episode parameters derived from the seed.
    def episode(self, state):
        c = self.config
        seed, scale = state[:, _SEED].round(), state[:, _SCALE]
        n = len(state)
        constant = torch.full((n,), _EPISODE, dtype=torch.int64, device=state.device)
        u = hash_uniform(seed, constant, torch.arange(0, 6, device=state.device))
        active = u[:, 0] < scale
        lo, hi = c.object_latency_steps
        latency = torch.where(active, lo + (u[:, 1] * (hi - lo + 1)).floor().clamp_max(hi - lo), 0.).long()
        lo, hi = c.object_refresh_steps
        refresh = torch.where(active, lo + (u[:, 2] * (hi - lo + 1)).floor().clamp_max(hi - lo), 1.)
        wrist_late = active & (u[:, 3] < c.wrist_latency_probability)
        delayed = active & (u[:, 4] < c.finger_command_delay_probability)
        bias = 2. * hash_uniform(seed, constant, torch.arange(10, 56, device=state.device)) - 1.
        s = scale[:, None]
        position_bias = s * c.object_position_bias_m * bias[:, :3]
        rotation_bias = s * c.object_rotation_bias_rad / sqrt(3.) * bias[:, 3:6]
        finger_bias = s * c.finger_bias_rad * bias[:, 6:46]
        arm = 2. * hash_uniform(seed, constant, torch.arange(70, 82, device=state.device)) - 1.
        wrist_position_bias = (s * c.wrist_bias_position_m * arm[:, :6]).view(n, 2, 3)
        wrist_rotation_bias = (s * c.wrist_bias_rotation_rad / sqrt(3.) * arm[:, 6:]).view(n, 2, 3)
        gt_delay = torch.zeros(n, dtype=torch.int64, device=state.device)
        if c.gt_object_delay is not None:
            lo, hi, probability = c.gt_object_delay
            g = hash_uniform(seed, constant, torch.arange(90, 92, device=state.device))
            draw = lo + (g[:, 1] * (hi - lo + 1)).floor().clamp_max(hi - lo)
            if os.environ.get("DEXGYM_DISTURBANCE_RAMP", "0") == "1":  # follows the episode's curriculum scale
                probability = probability * scale
            gt_delay = torch.where(g[:, 0] < probability, draw, 0.).long()
        return dict(active=active, latency=latency, refresh=refresh, wrist_late=wrist_late, delayed=delayed,
                    gt_delay=gt_delay, position_bias=position_bias, rotation_bias=rotation_bias, finger_bias=finger_bias,
                    wrist_position_bias=wrist_position_bias, wrist_rotation_bias=wrist_rotation_bias)

    def _measure(self, pose, state, step, params):
        c = self.config
        s = state[:, _SCALE, None]
        seed = state[:, _SEED].round()
        noise = hash_normal(seed, step, 100, 6)
        if c.vision is not None:
            v = c.vision
            bad = hash_uniform(seed, step, torch.arange(500, 501, device=state.device)) < v.bad_frame_probability
            noise = torch.where(bad, v.bad_frame_factor * noise, noise)
            # slow error: unit-variance interpolation between independent draws every drift_steps controls
            knot = torch.div(step, v.drift_steps, rounding_mode="floor")
            f = (step - knot * v.drift_steps).to(noise.dtype)[:, None] / v.drift_steps
            drift = ((1. - f) * hash_normal(seed, knot, 510, 6) + f * hash_normal(seed, knot + 1, 510, 6)) / torch.sqrt(
                (1. - f).square() + f.square())
            if any(v.spin_error):
                probability, jump, slow = v.spin_error
                hit = hash_uniform(seed, step, torch.arange(501, 502, device=state.device)) < probability
                turn = torch.where(hit, radians(jump) * hash_normal(seed, step, 560, 1), 0.) + radians(slow) * (
                    (1. - f) * hash_normal(seed, knot, 570, 1) + f * hash_normal(seed, knot + 1, 570, 1)) / torch.sqrt(
                    (1. - f).square() + f.square())
                half = .5 * s * turn  # about the block's own long axis (z)
                pose = torch.cat((pose[:, :3], quaternion_product(pose[:, 3:], torch.cat((
                    torch.zeros_like(half), torch.zeros_like(half), torch.sin(half), torch.cos(half)), dim=-1))), dim=-1)
            pose = torch.cat((pose[:, :3] + s * v.drift_position_m * drift[:, :3],
                              _rotated(s * v.drift_rotation_rad * drift[:, 3:], pose[:, 3:])), dim=-1)
        position = pose[:, :3] + params["position_bias"] + s * c.object_position_sigma_m * noise[:, :3]
        rotation = params["rotation_bias"] + s * c.object_rotation_sigma_rad * noise[:, 3:]
        return torch.cat((position, _rotated(rotation, pose[:, 3:])), dim=-1)

    def _measured_wrist(self, wrist_pose, state, step):
        """Forward-kinematics wrists of one control: the same draw for the state and for the cube seen from them."""
        c, s = self.config, state[:, _SCALE, None, None]
        noise = hash_normal(state[:, _SEED].round(), step, 400, 12).view(-1, 2, 6)
        if c.wrist_bias_position_m or c.wrist_bias_rotation_rad:  # the arm believes its hand is here
            params = self.episode(state)
            wrist_pose = torch.cat((wrist_pose[..., :3] + params["wrist_position_bias"],
                                    _rotated(params["wrist_rotation_bias"], wrist_pose[..., 3:])), dim=-1)
        position = wrist_pose[..., :3] + s * c.wrist_position_sigma_m * noise[..., :3]
        return torch.cat((position, _rotated(s * c.wrist_rotation_sigma_rad * noise[..., 3:], wrist_pose[..., 3:])), dim=-1)

    def _cube_in_wrists(self, true_state, state, step, params):
        """The measured cube in both measured wrists of the same control, (worlds, 14)."""
        cube = self._measure(true_state.object_pose, state, step, params)
        return _relative(self._measured_wrist(true_state.wrist_pose, state, step), cube[:, None]).flatten(1)

    def new_frame(self, state, step, params):
        """Vision mode: whether a camera frame of this control gives a new cube pose (otherwise the last one is held)."""
        v, seed, step = self.config.vision, state[:, _SEED].round(), step.to(torch.int64)
        channels = lambda first, count: torch.arange(first, first + count, device=state.device)
        u = hash_uniform(seed, torch.full_like(step, _EPISODE), channels(530, 2))
        lo, hi = v.period_steps
        frame = lambda k: torch.floor(k.to(u.dtype) / (lo + (hi - lo) * u[:, 0]) + u[:, 1])
        arrived, lost = frame(step) > frame(step - 1), torch.zeros_like(step, dtype=torch.bool)
        window = torch.div(step, v.loss_window_steps, rounding_mode="floor")
        for w in (window, window - 1):
            g = hash_uniform(seed, w, channels(540, 3))
            since = step - w * v.loss_window_steps - (g[:, 1] * v.loss_window_steps).floor().to(torch.int64)
            length = v.loss_steps[0] + (g[:, 2] * (v.loss_steps[1] - v.loss_steps[0] + 1)).floor()
            lost = lost | ((w >= 0) & (g[:, 0] < v.loss_probability) & (since >= 0) & (since < length))
        return (arrived & ~lost) | ~params["active"]

    def _perceive_from_wrists(self, true_state, state, step):
        c, params = self.config, self.episode(state)
        n, s = len(state), state[:, _SCALE, None]
        noise = hash_normal(state[:, _SEED].round(), step, 200, 92)
        twist_noise = noise[:, 80:].view(n, 2, 6)
        sigma = torch.cat((twist_noise.new_full((3,), c.wrist_linear_velocity_sigma),
                           twist_noise.new_full((3,), c.wrist_angular_velocity_sigma)))
        index = params["gt_delay"][:, None] + torch.arange(CAMERA_HISTORY, device=state.device)
        seen = state[:, _RELATIVE].unflatten(-1, (_RELATIVE_POSES, 14)).gather(1, index[..., None].expand(-1, -1, 14))
        zero = self.finger_zero(state)
        return TrackingState(
            (true_state.finger_q if zero is None else true_state.finger_q - zero) + params["finger_bias"] + s * c.finger_sigma_rad * noise[:, :40],
            true_state.finger_qd + s * c.finger_velocity_sigma * noise[:, 40:80],
            self._measured_wrist(true_state.wrist_pose, state, step),
            true_state.wrist_twist + s[..., None] * sigma * twist_noise, true_state.object_pose, true_state.object_twist,
            true_state.hand_points, true_state.surface_distance, object_in_wrist=seen.unflatten(-1, (2, 7)))

    def reset(self, state, mask, seeds, true_state, current=None):
        """Start new episodes for masked worlds at their true initial state."""
        n = len(mask)
        fresh = true_state.object_pose.new_zeros((n, PERCEPTION_WIDTH))
        fresh[:, _SEED] = seeds.to(fresh.dtype)
        fresh[:, _SCALE] = self.scale  # a number, or one level per world
        fresh[:, _ARM_SCALE] = self.arm_scale
        if WRIST_OBS:
            first = torch.zeros(n, dtype=torch.int64, device=fresh.device)
            fresh[:, _RELATIVE] = self._cube_in_wrists(true_state, fresh, first, self.episode(fresh)).repeat(1, _RELATIVE_POSES)
            zero = self.finger_zero(fresh)
            fresh[:, _PENDING] = true_state.finger_q if zero is None else true_state.finger_q - zero
            if _ARM_PAST:
                fresh[:, _ARM_COMMANDS] = self._believed_wrist(true_state.wrist_pose, fresh).flatten(1).repeat(1, _ARM_PAST)
            if self.config.action_mask is not None:
                fresh[:, _MASK_START:_MASK_LEFT + 1] = self._next_mask(fresh, first)
            return fresh if current is None else torch.where(mask[:, None], fresh, current)
        fresh[:, _RING] = true_state.object_pose.repeat(1, _RING_POSES)
        step = torch.zeros(n, dtype=torch.int64, device=fresh.device)
        fresh[:, _HELD] = self._measure(true_state.object_pose, fresh, step, self.episode(fresh))
        fresh[:, _TWIST] = true_state.object_twist
        fresh[:, _WRIST] = true_state.wrist_pose.flatten(1)
        fresh[:, _WRIST_PREVIOUS] = true_state.wrist_pose.flatten(1)
        fresh[:, _PENDING] = true_state.finger_q
        if CAMERA_OBS:
            fresh[:, _HISTORY] = fresh[:, _HELD].repeat(1, CAMERA_HISTORY)
            fresh[:, _FINGER] = true_state.finger_q
            fresh[:, _FINGER_PREVIOUS] = true_state.finger_q
            fresh[:, _FINGER_EARLIER] = true_state.finger_q
        if current is None:
            return fresh
        return torch.where(mask[:, None], fresh, current)

    def set_gap(self, iteration, device):
        """Follow DEXGYM_GAP_RAMP. The level lives on the device: the captured imagination graph would keep a Python number for good."""
        level = gap_level(iteration)
        if isinstance(self.gap, torch.Tensor):
            self.gap.fill_(level)
        elif level != self.gap or os.environ.get("DEXGYM_GAP_RAMP"):
            self.gap = torch.full((), level, device=device)

    def finger_zero(self, state):
        """True minus read finger angles of this episode, (worlds, 40) rad; None without this error."""
        if self.config.finger_zero_deg is None:
            return None
        lo, hi = (radians(x) for x in self.config.finger_zero_deg)
        constant = torch.full((len(state),), _EPISODE, dtype=torch.int64, device=state.device)
        u = hash_uniform(state[:, _SEED].round(), constant, torch.arange(650, 660, device=state.device))
        bending = torch.arange(40, device=state.device) % 4 != 1  # not the sideways joint
        zero = lo + (hi - lo) * u
        if self.config.hand_reach_deg is not None:
            lo, hi = (radians(x) for x in self.config.hand_reach_deg[:2])
            hand = hash_uniform(state[:, _SEED].round(), constant, torch.arange(660, 662, device=state.device))
            finger = torch.arange(10, device=state.device) % 5
            which = finger >= 2  # middle, ring, little
            if len(self.config.hand_reach_deg) == 3 and self.config.hand_reach_deg[2] > 0.:
                inner = hash_uniform(state[:, _SEED].round(), constant, torch.arange(662, 664, device=state.device)) < self.config.hand_reach_deg[2]
                which = torch.where(inner.repeat_interleave(5, dim=-1), (finger >= 1) & (finger <= 3), which)
            zero = zero + (lo + (hi - lo) * hand).repeat_interleave(5, dim=-1) * which
        zero = zero.repeat_interleave(4, dim=-1) * bending
        if self.config.side_zero_deg:
            side = hash_uniform(state[:, _SEED].round(), constant, torch.arange(670, 680, device=state.device))
            zero = zero + (radians(self.config.side_zero_deg) * (2. * side - 1.)).repeat_interleave(4, dim=-1) * ~bending
        return self.gap * state[:, _ARM_SCALE:_ARM_SCALE + 1] * zero

    def sent_finger(self, state, issued_finger):
        """The finger command that actually reaches the hand this control."""
        c = self.config
        if c.finger_lag_s is not None:
            seed = state[:, _SEED].round()
            constant = torch.full((len(state),), _EPISODE, dtype=torch.int64, device=state.device)
            lo, hi = c.finger_lag_s
            if hi > EASY_LAG_S:
                hi = EASY_LAG_S + self.gap * (hi - EASY_LAG_S)
            lag = lo + (hi - lo) * hash_uniform(seed, constant, torch.arange(64, 66, device=state.device))
            # Per-hand lag (the two hands are tuned differently).
            # The actuator model follows the arm curriculum: arm scale 0 sends commands exactly.
            a = state[:, _ARM_SCALE:_ARM_SCALE + 1]
            alpha = 1. - a * (lag / (lag + CONTROL_DT))
            alpha = alpha.repeat_interleave(20, dim=-1)
            previous = state[:, _PENDING]
            change = issued_finger - previous
            change = torch.where(change.abs() < a * c.finger_deadband_rad, 0., change)
            sent = previous + alpha * change
        else:
            delayed = self.episode(state)["delayed"]
            sent = torch.where(delayed[:, None], state[:, _PENDING], issued_finger)
        sent = sent if c.abd_limits is None else project_abd(sent, c.abd_limits)
        frozen = self.frozen_joints(state)
        return sent if frozen is None else torch.where(frozen, state[:, _PENDING], sent)

    def frozen_joints(self, state):
        """The finger joints that ignore this control's command, (worlds, 40); None without action masking."""
        if self.config.action_mask is None:
            return None
        u = hash_uniform(state[:, _SEED].round(), state[:, _MASK_START], torch.arange(710, 750, device=state.device))
        rank = (u[:, None, :] < u[:, :, None]).sum(-1)
        return (state[:, _MASK_LEFT:_MASK_LEFT + 1] > 0) & (rank < int(self.config.action_mask[1]))

    def _next_mask(self, state, step):
        """(start step, controls left) of the mask in force at this step: the running one, or perhaps a new one."""
        probability, _, longest = self.config.action_mask
        left = (state[:, _MASK_LEFT] - 1.).clamp_min(0.)
        u = hash_uniform(state[:, _SEED].round(), step, torch.arange(700, 702, device=state.device))
        length = 1. + (u[:, 1] * (1. + self.gap * (longest - 1.))).floor().clamp_max(longest - 1.)
        begins = (left == 0) & (u[:, 0] < probability)
        return torch.stack((torch.where(begins, step.to(left.dtype), state[:, _MASK_START]), torch.where(begins, length, left)), dim=-1)

    def hand_command(self, state, issued_finger):
        """What the simulated hand is driven with: the command that reaches it plus the joints' standing error."""
        sent, size = self.sent_finger(state, issued_finger), self.config.finger_offset_rad
        zero = self.finger_zero(state)
        if zero is not None:
            sent = sent + zero
        if not size:
            return sent
        constant = torch.full((len(state),), _EPISODE, dtype=torch.int64, device=state.device)
        u = hash_uniform(state[:, _SEED].round(), constant, torch.arange(600, 640, device=state.device))
        return sent + state[:, _ARM_SCALE:_ARM_SCALE + 1] * size * (2. * u - 1.)

    def _believed_wrist(self, wrist_pose, state):
        """Where the arm believes a true wrist pose to be: the frame of the commands."""
        if not (self.config.wrist_bias_position_m or self.config.wrist_bias_rotation_rad):
            return wrist_pose
        params = self.episode(state)
        return torch.cat((wrist_pose[..., :3] + params["wrist_position_bias"],
                          _rotated(params["wrist_rotation_bias"], wrist_pose[..., 3:])), dim=-1)

    def _late_wrist_command(self, state, issued_wrist):
        """The wrist command the arm follows this control: the one issued one dead time ago; without dead time (arm scale 0) the newest."""
        lo, hi = self.config.arm_dead_steps
        constant = torch.full((len(state),), _EPISODE, dtype=torch.int64, device=state.device)
        u = hash_uniform(state[:, _SEED].round(), constant, torch.arange(95, 96, device=state.device))[:, 0]
        steps = lo + (u * (hi - lo + 1)).floor().clamp_max(hi - lo)
        steps = (steps * state[:, _ARM_SCALE]).round().long()
        commands = torch.cat((issued_wrist[:, None], state[:, _ARM_COMMANDS].unflatten(-1, (_ARM_PAST, 2, 7))), dim=1)
        return commands.gather(1, steps.view(-1, 1, 1, 1).expand(-1, 1, 2, 7))[:, 0]

    def sent_wrist(self, state, wrist_pose, issued_wrist, *, tracking=None):
        """The wrist pose the arm reaches by the end of this control: lagged and speed-capped toward the command.

        At arm scale a the lag is a times the episode lag and the speed caps are the episode caps divided by a,
        so the curriculum starts from a nearly instantaneous arm and ends at the real one.
        """
        c = self.config
        if _ARM_PAST:
            issued_wrist = self._late_wrist_command(state, issued_wrist)
        if c.wrist_bias_position_m or c.wrist_bias_rotation_rad:
            params = self.episode(state)
            issued_wrist = torch.cat((issued_wrist[..., :3] - params["wrist_position_bias"],
                                      _rotated(-params["wrist_rotation_bias"], issued_wrist[..., 3:])), dim=-1)
        a = state[:, _ARM_SCALE]
        seed = state[:, _SEED].round()
        constant = torch.full((len(state),), _EPISODE, dtype=torch.int64, device=state.device)
        f = 1. + c.arm_spread * (2. * hash_uniform(seed, constant, torch.arange(60, 63, device=state.device)) - 1.)
        if self.contact_transfer is not None:
            transfer, geometry = self.contact_transfer
            if tracking is None:
                raise ValueError("Cube1 contact transfer requires current state")
            distance = geometry.landmark_distances(tracking.hand_points, tracking.object_pose)
            u = hash_uniform(seed, constant, torch.arange(82, 83, device=state.device))[:, 0]
            issued_wrist = transfer.spread(issued_wrist, wrist_pose, distance, u * a)
        on = (a > 0)[:, None]
        safe = a.clamp_min(1e-3)[:, None]
        fraction = (CONTROL_DT / (safe * c.arm_lag_s * f[:, :1])).clamp_max(1.)[..., None]
        linear_cap = (CONTROL_DT * c.arm_linear_speed_m_s * f[:, 1:2] / safe)[..., None]
        angular_cap = (CONTROL_DT * c.arm_angular_speed_rad_s * f[:, 2:3] / safe)[..., None]
        offset = fraction * (issued_wrist[..., :3] - wrist_pose[..., :3])
        offset = offset * (linear_cap / torch.linalg.vector_norm(offset, dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
        turn = fraction * log_so3(quaternion_product(issued_wrist[..., 3:], conjugate(wrist_pose[..., 3:])))
        turn = turn * (angular_cap / torch.linalg.vector_norm(turn, dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
        moved = torch.cat((wrist_pose[..., :3] + offset, _rotated(turn, wrist_pose[..., 3:])), dim=-1)
        return torch.where(on[..., None], moved, issued_wrist)

    def advance(self, state, true_next, step_next, issued_finger, issued_wrist=None):
        """Running state after one control, given the true next state and its episode step."""
        c = self.config
        params = self.episode(state)
        if WRIST_OBS:
            newest = self._cube_in_wrists(true_next, state, step_next, params)
            if c.vision is not None:
                newest = torch.where(self.new_frame(state, step_next, params)[:, None], newest, state[:, _RELATIVE][:, :14])
            kept = state[:, :4] if c.action_mask is None else torch.cat((state[:, :2], self._next_mask(state, step_next)), dim=-1)
            return torch.cat((
                kept, newest,
                state[:, _RELATIVE][:, :14 * (_RELATIVE_POSES - 1)],
                issued_finger if c.finger_lag_s is None else self.sent_finger(state, issued_finger),
                state[:, _ARM_SCALE:_ARM_SCALE + 1],
                *(() if not _ARM_PAST else (issued_wrist.flatten(1), state[:, _ARM_COMMANDS][:, :14 * (_ARM_PAST - 1)]))), dim=-1)
        seed = state[:, _SEED].round()
        n = len(state)
        ring = torch.cat((true_next.object_pose, state[:, _RING][:, :7 * (_RING_POSES - 1)]), dim=-1)
        delayed_pose = ring.unflatten(-1, (_RING_POSES, 7)).gather(1, params["latency"].view(n, 1, 1).expand(n, 1, 7))[:, 0]
        age = state[:, _AGE] + 1.
        dropping = state[:, _DROP] > 0
        u = hash_uniform(seed, step_next, torch.arange(106, 108, device=state.device))
        start_drop = params["active"] & ~dropping & (u[:, 0] < c.dropout_probability)
        lo, hi = c.dropout_steps
        length = lo + (u[:, 1] * (hi - lo + 1)).floor().clamp_max(hi - lo)
        drop = torch.where(dropping, state[:, _DROP] - 1., torch.where(start_drop, length - 1., 0.))
        refresh = ~dropping & ~start_drop & (age >= params["refresh"])
        measured = self._measure(delayed_pose, state, step_next, params)
        held = state[:, _HELD]
        elapsed = (age * CONTROL_DT)[:, None]
        raw = torch.cat(((measured[:, :3] - held[:, :3]) / elapsed,
                         log_so3(quaternion_product(measured[:, 3:], conjugate(held[:, 3:]))) / elapsed), dim=-1)
        estimated = c.object_twist_alpha * raw + (1. - c.object_twist_alpha) * state[:, _TWIST]
        twist = torch.where(refresh[:, None], estimated, state[:, _TWIST])
        twist = torch.where(params["active"][:, None], twist, true_next.object_twist)
        following = torch.cat((
            state[:, :2],
            torch.where(refresh, 0., age)[:, None], drop[:, None], ring,
            torch.where(refresh[:, None], measured, held), twist,
            true_next.wrist_pose.flatten(1), state[:, _WRIST],
            issued_finger if c.finger_lag_s is None else self.sent_finger(state, issued_finger),
            state[:, _ARM_SCALE:_ARM_SCALE + 1],
        ), dim=-1)
        if CAMERA_OBS:
            history = state[:, _HISTORY]
            shifted = torch.cat((measured, history[:, :7 * (CAMERA_HISTORY - 1)]), dim=-1)
            following = torch.cat((following, torch.where(refresh[:, None], shifted, history),
                                   true_next.finger_q, state[:, _FINGER], state[:, _FINGER_PREVIOUS]), dim=-1)
        return following

    def _noisy_ground_truth(self, true_state, state, step, late, twist, delay):
        """Ground-truth layout with measurement errors; a pose keeps its noise while it moves through the history."""
        c, params = self.config, self.episode(state)
        seed, s = state[:, _SEED].round(), state[:, _SCALE, None]
        taken = lambda k: (step.to(torch.int64) - delay - k).clamp_min(0)
        history = torch.stack([self._measure(late[:, k], state, taken(k), params) for k in range(CAMERA_HISTORY)], 1)
        noise = hash_normal(seed, step, 200, 80)
        finger_q = true_state.finger_q + params["finger_bias"] + s * c.finger_sigma_rad * noise[:, :40]
        finger_qd = true_state.finger_qd + s * c.finger_velocity_sigma * noise[:, 40:]
        jitter = hash_normal(seed, step, 500, 6)  # scalars only: this runs inside a captured CUDA graph
        twist = twist + s * torch.cat((c.gt_twist_sigma[0] * jitter[:, :3], c.gt_twist_sigma[1] * jitter[:, 3:]), dim=-1)
        points = true_state.hand_points if self.landmarks is None else self.landmarks(finger_q, true_state.wrist_pose)
        return TrackingState(finger_q, finger_qd, true_state.wrist_pose, true_state.wrist_twist, history[:, 0], twist,
                             points, true_state.surface_distance, history)

    def perceive(self, true_state, state, step):
        """The state the deployed sensors would report; feeds the unchanged observation function."""
        c = self.config
        if WRIST_OBS:
            return self._perceive_from_wrists(true_state, state, step)
        if c.ground_truth_observation:
            ring = state[:, _RING].unflatten(-1, (_RING_POSES, 7))
            if c.gt_object_delay is None:
                return TrackingState(true_state.finger_q, true_state.finger_qd, true_state.wrist_pose,
                                     true_state.wrist_twist, true_state.object_pose, true_state.object_twist,
                                     true_state.hand_points, true_state.surface_distance, ring[:, :CAMERA_HISTORY])
            delay = self.episode(state)["gt_delay"]
            index = (delay[:, None] + torch.arange(CAMERA_HISTORY + 1, device=state.device)).clamp_max(_RING_POSES - 1)
            late = ring.gather(1, index[..., None].expand(-1, -1, 7))
            pose, before = late[:, 0], late[:, 1]
            twist = torch.cat(((pose[:, :3] - before[:, :3]) / CONTROL_DT,
                               log_so3(quaternion_product(pose[:, 3:], conjugate(before[:, 3:]))) / CONTROL_DT), dim=-1)
            on = (delay > 0)[:, None]
            if c.gt_noise:
                return self._noisy_ground_truth(true_state, state, step, late, torch.where(on, twist, true_state.object_twist), delay)
            return TrackingState(true_state.finger_q, true_state.finger_qd, true_state.wrist_pose,
                                 true_state.wrist_twist, torch.where(on, pose, true_state.object_pose),
                                 torch.where(on, twist, true_state.object_twist),
                                 true_state.hand_points, true_state.surface_distance,
                                 torch.where(on[..., None], late[:, :CAMERA_HISTORY], ring[:, :CAMERA_HISTORY]))
        params = self.episode(state)
        seed = state[:, _SEED].round()
        s = state[:, _SCALE, None]
        n = len(state)
        noise = hash_normal(seed, step, 200, 40 + 40 + 6 + 6 + 12)
        current_q, previous_true = true_state.finger_q, None
        if CAMERA_OBS and c.finger_latency_ms is not None:
            # Sample age as a fraction of the control interval, linear between the stored true angles.
            lo, hi = c.finger_latency_ms
            age = lambda k: s * (lo + (hi - lo) * hash_uniform(seed, k, torch.arange(300, 301, device=state.device))) \
                * 1e-3 / CONTROL_DT
            earlier = (step.to(torch.int64) - 1).clamp_min(0)
            current_q = current_q - age(step.to(torch.int64)) * (current_q - state[:, _FINGER_PREVIOUS])
            previous_true = state[:, _FINGER_PREVIOUS] - age(earlier) * (
                state[:, _FINGER_PREVIOUS] - state[:, _FINGER_EARLIER])
        finger_q = current_q + params["finger_bias"] + s * c.finger_sigma_rad * noise[:, :40]
        if c.finger_velocity_from_position:
            # The previous measurement: the previous true angles with the same bias and the previous draw. At the
            # first step both equal the current ones, so the difference starts at zero as on the robot.
            earlier = (step.to(torch.int64) - 1).clamp_min(0)
            previous_q = ((state[:, _FINGER_PREVIOUS] if previous_true is None else previous_true) + params["finger_bias"]
                          + s * c.finger_sigma_rad * hash_normal(seed, earlier, 200, 40))
            finger_qd = (finger_q - previous_q) / CONTROL_DT
        else:
            finger_qd = true_state.finger_qd + s * c.finger_velocity_sigma * noise[:, 40:80]
        previous = state[:, _WRIST_PREVIOUS].unflatten(-1, (2, 7))
        base = torch.where(params["wrist_late"][:, None, None], previous, true_state.wrist_pose)
        if c.wrist_bias_position_m or c.wrist_bias_rotation_rad:
            base = torch.cat((base[..., :3] + params["wrist_position_bias"],
                              _rotated(params["wrist_rotation_bias"], base[..., 3:])), dim=-1)
        position = base[..., :3] + s[:, :, None] * c.wrist_position_sigma_m * noise[:, 80:86].view(n, 2, 3)
        tilt = s[:, :, None] * c.wrist_rotation_sigma_rad * noise[:, 86:92].view(n, 2, 3)
        wrist = torch.cat((position, _rotated(tilt, base[..., 3:])), dim=-1)
        twist_noise = noise[:, 92:104].view(n, 2, 6)
        twist_sigma = torch.cat((twist_noise.new_full((3,), c.wrist_linear_velocity_sigma),
                                 twist_noise.new_full((3,), c.wrist_angular_velocity_sigma)))
        wrist_twist = true_state.wrist_twist + s[:, :, None] * twist_sigma * twist_noise
        if c.landmarks_from_measured and self.landmarks is not None:
            # As on the robot: forward kinematics of the measured finger angles from the measured wrists.
            points = self.landmarks(finger_q, wrist)
        else:
            # Landmarks follow forward kinematics from the measured wrists.
            true_wrist = true_state.wrist_pose[:, :, None]
            local = rotate(conjugate(true_wrist[..., 3:]), true_state.hand_points - true_wrist[..., :3])
            points = rotate(wrist[:, :, None, 3:], local) + wrist[:, :, None, :3]
        history = state[:, _HISTORY].unflatten(-1, (CAMERA_HISTORY, 7)) if CAMERA_OBS else None
        if c.object_ground_truth:
            return TrackingState(finger_q, finger_qd, wrist, wrist_twist, true_state.object_pose,
                                 true_state.object_twist, points, true_state.surface_distance, history)
        return TrackingState(finger_q, finger_qd, wrist, wrist_twist, state[:, _HELD], state[:, _TWIST], points,
                             true_state.surface_distance, history)
