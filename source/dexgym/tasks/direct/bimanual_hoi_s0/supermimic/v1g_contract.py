"""Frozen V1-G controls, reward, penetration limits and exploration."""

from dataclasses import asdict, replace
from itertools import combinations
from math import radians

from torch import Tensor

from ..mdp import ActionScales, GradedPenetrationTerminationConfig, MonitoredPenetrationConfig, ReferenceFallbackActionScales, V1GRewardConfig


TASK_VERSION = "Task-V1-G"
HISTORICAL_ACTION_SCALES = ReferenceFallbackActionScales(finger_rad=.25, translation_m=.06, rotation_rad=1.)
ACTION_SCALES = replace(HISTORICAL_ACTION_SCALES, translation_m=.025, rotation_rad=radians(15.))
REWARD_CONFIG = V1GRewardConfig()
R018_REWARD_CONFIG = replace(REWARD_CONFIG, wrist_residual_weight=.018)
CAMPAIGN_CHANGES = {
    "relative_position": {"relative_position_m": .020},
    "wrist_position": {"wrist_position_m": .035},
    "rotation": {"rotation_rad": radians(16.)},
    "position": {"position_m": .024},
    "angular_velocity": {"angular_velocity_rad_s": 4.},
    "penetration": {"penetration_immediate_penalty": .19},
    "action_smoothness": {"action_rate_weight": .016},
}
CAMPAIGN_REWARDS = {"R0": REWARD_CONFIG}
for count in range(1, len(CAMPAIGN_CHANGES) + 1):
    for names in combinations(sorted(CAMPAIGN_CHANGES), count):
        changes = {key: value for name in names for key, value in CAMPAIGN_CHANGES[name].items()}
        CAMPAIGN_REWARDS["+".join(names)] = replace(REWARD_CONFIG, **changes)
HISTORICAL_TERMINATION_CONFIG = GradedPenetrationTerminationConfig()
TERMINATION_CONFIG = MonitoredPenetrationConfig()

EXPLORATION_ACTION_NOISE = .1
_LEGACY_SCALES = ActionScales()
_PHYSICAL_STD = (
    EXPLORATION_ACTION_NOISE * _LEGACY_SCALES.finger_rad,
    EXPLORATION_ACTION_NOISE * _LEGACY_SCALES.translation_m,
    EXPLORATION_ACTION_NOISE * _LEGACY_SCALES.rotation_rad,
)
EXPLORATION_CONTRACT = {
    "nominal_normalized_std": EXPLORATION_ACTION_NOISE,
    "finger_std_rad": _PHYSICAL_STD[0],
    "wrist_translation_std_m_per_axis": _PHYSICAL_STD[1],
    "wrist_rotation_std_rad_per_axis": _PHYSICAL_STD[2],
    "independent_gaussian_clip_standard_deviations": 2.,
}


def action_scales_for_saved_contract(saved):
    """Bind a checkpoint to the exact V1-G action range used to train it."""
    for scales in (ACTION_SCALES, HISTORICAL_ACTION_SCALES):
        if saved == asdict(scales):
            return scales
    raise ValueError("Checkpoint uses an unregistered V1-G action contract")


def exploration_std(action: Tensor, legacy_std: float = EXPLORATION_ACTION_NOISE, *,
                    scales: ActionScales = ACTION_SCALES) -> Tensor:
    """Normalized per-axis noise that preserves the V1-F requested physical amplitude."""
    factor = legacy_std / EXPLORATION_ACTION_NOISE
    finger, translation, rotation = _PHYSICAL_STD
    return action.new_tensor(
        [factor * finger / scales.finger_rad] * 40
        + [factor * translation / scales.translation_m] * 6
        + [factor * rotation / scales.rotation_rad] * 6
    )
