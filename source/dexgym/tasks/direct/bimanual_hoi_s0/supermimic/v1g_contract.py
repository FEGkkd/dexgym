"""Frozen V1-G controls, reward, penetration limits and exploration."""

from dataclasses import asdict, replace
from itertools import combinations
from math import radians

from torch import Tensor

from ..mdp import ActionScales, GradedPenetrationTerminationConfig, MonitoredPenetrationConfig, ReferenceFallbackActionScales, V1GRewardConfig


TASK_VERSION = "Task-V1-G"
STUDY_VARIANTS = ("e1", "e2a", "e2b", "e2c", "e3a", "e3b", "e3c", "e3d")
STUDY_TASKS = {name: f"Task-V1-H-{name.upper()}" for name in ("e2a", "e2b", "e2c")}
ROUND3_VARIANTS = ("e3a", "e3b", "e3c", "e3d")
ASSISTED_VARIANTS = ("e3c", "e3d")
STUDY_TASKS.update({name: f"Task-V1-I-{name.upper()}" for name in ROUND3_VARIANTS})
HISTORICAL_ACTION_SCALES = ReferenceFallbackActionScales(finger_rad=.25, translation_m=.06, rotation_rad=1.)
ACTION_SCALES = replace(HISTORICAL_ACTION_SCALES, translation_m=.025, rotation_rad=radians(15.))
E3D_ACTION_SCALES = replace(ACTION_SCALES, finger_rad=.4, translation_m=.04, rotation_rad=radians(25.))
# Wider wrist residual with the standard finger range: on held-out clips the 25 mm limit saturates (DEXGYM_WIDE_WRIST=1).
WIDE_WRIST_ACTION_SCALES = replace(ACTION_SCALES, translation_m=.045, rotation_rad=radians(25.))
HISTORICAL_REWARD_CONFIG = V1GRewardConfig()
REWARD_CONFIG = replace(HISTORICAL_REWARD_CONFIG, penetration_persistent_penalty=0., penetration_immediate_penalty=0.)
R018_REWARD_CONFIG = replace(REWARD_CONFIG, wrist_residual_weight=.018)
CAMPAIGN_CHANGES = {
    "relative_position": {"relative_position_m": .020},
    "wrist_position": {"wrist_position_m": .035},
    "rotation": {"rotation_rad": radians(16.)},
    "position": {"position_m": .024},
    "angular_velocity": {"angular_velocity_rad_s": 4.},
    "action_smoothness": {"action_rate_weight": .016},
}
def _reward_variants(baseline, changes_by_name):
    rewards = {"R0": baseline}
    for count in range(1, len(changes_by_name) + 1):
        for names in combinations(sorted(changes_by_name), count):
            changes = {key: value for name in names for key, value in changes_by_name[name].items()}
            rewards["+".join(names)] = replace(baseline, **changes)
    return rewards


CAMPAIGN_REWARDS = _reward_variants(REWARD_CONFIG, CAMPAIGN_CHANGES)
HISTORICAL_REWARDS = (
    *_reward_variants(HISTORICAL_REWARD_CONFIG,
                     CAMPAIGN_CHANGES | {"penetration": {"penetration_immediate_penalty": .19}}).values(),
    replace(HISTORICAL_REWARD_CONFIG, wrist_residual_weight=.018),
)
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


def study_exploration(variant):
    if variant in ("e2b", "e2c", "e3a", "e3b", "e3c", "e3d"):
        return dict(EXPLORATION_CONTRACT, finger_std_rad=.06, wrist_translation_std_m_per_axis=.005,
                    wrist_rotation_std_rad_per_axis=radians(3.))
    return EXPLORATION_CONTRACT


def action_scales_for_saved_contract(saved):
    """Bind a checkpoint to the exact V1-G action range used to train it."""
    if isinstance(saved, dict) and "action_ema_alpha" in saved:
        from ..mdp import FilteredActionScales

        filters = ("action_ema_alpha", "wrist_ema_alpha")
        base = action_scales_for_saved_contract({k: v for k, v in saved.items() if k not in filters})
        return FilteredActionScales(**asdict(base), action_ema_alpha=saved["action_ema_alpha"],
                                    wrist_ema_alpha=saved.get("wrist_ema_alpha"))
    for scales in (ACTION_SCALES, HISTORICAL_ACTION_SCALES, E3D_ACTION_SCALES, WIDE_WRIST_ACTION_SCALES):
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
