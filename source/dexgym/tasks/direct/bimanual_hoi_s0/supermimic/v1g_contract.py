"""Frozen V1-G controls, reward, penetration limits and exploration."""

from dataclasses import replace

from torch import Tensor

from ..mdp import ActionScales, GradedPenetrationTerminationConfig, ReferenceFallbackActionScales, V1GRewardConfig


TASK_VERSION = "Task-V1-G"
ACTION_SCALES = ReferenceFallbackActionScales(finger_rad=.25, translation_m=.06, rotation_rad=1.)
REWARD_CONFIG = V1GRewardConfig()
R018_REWARD_CONFIG = replace(REWARD_CONFIG, wrist_residual_weight=.018)
TERMINATION_CONFIG = GradedPenetrationTerminationConfig()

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


def exploration_std(action: Tensor, legacy_std: float = EXPLORATION_ACTION_NOISE) -> Tensor:
    """Normalized per-axis noise that preserves the V1-F requested physical amplitude."""
    factor = legacy_std / EXPLORATION_ACTION_NOISE
    finger, translation, rotation = _PHYSICAL_STD
    return action.new_tensor(
        [factor * finger / ACTION_SCALES.finger_rad] * 40
        + [factor * translation / ACTION_SCALES.translation_m] * 6
        + [factor * rotation / ACTION_SCALES.rotation_rad] * 6
    )
