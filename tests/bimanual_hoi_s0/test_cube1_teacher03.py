"""teacher03 training-only options: source-sample reset focus, graded penetration cost, trained-reward record."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import (
    GradedPenetrationTerminationConfig, V1GRewardConfig, graded_penetration_cost,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import _trained_reward
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train import CUBE1_TRAINING_ONLY, source_sample_starts

STAGE1 = Path(__file__).resolve().parents[2] / "scripts/bimanual_hoi_s0/stage1_cc13"


def _pool(seeds):
    sys.path.insert(0, str(STAGE1))
    import clocked

    paths = [clocked.random_path(seed) for seed in seeds]
    s = np.concatenate([p[0] for p in paths])
    lengths = [len(p[0]) for p in paths]
    stops = np.cumsum(lengths)
    starts = stops - lengths
    reference = SimpleNamespace(command_rate=clocked.incoming(s, starts), segment_end=np.repeat(stops - 1, lengths))
    return reference, s


def test_source_sample_focus_matches_the_clocked_phase_of_every_sequence():
    reference, s = _pool(range(1000, 1006))
    starts = torch.arange(0, len(s), 2)
    focus = source_sample_starts(reference, starts, 540., 620.).numpy()
    expected = starts.numpy()[(s[starts.numpy()] >= 540.) & (s[starts.numpy()] <= 620.)]
    assert len(focus) > 100 and np.array_equal(focus, expected)
    # Every sequence of the pool contributes (each one passes the whole clip).
    ends = reference.segment_end
    assert len(np.unique(ends[focus])) == 6


def test_source_sample_focus_on_a_single_scheduled_profile():
    rate = np.r_[0., np.full(10, .5), np.zeros(5), np.full(10, 1.)]
    reference = SimpleNamespace(command_rate=rate, segment_end=None)
    phase = np.cumsum(rate)
    focus = source_sample_starts(reference, torch.arange(len(rate)), 3., 8.).numpy()
    assert np.array_equal(focus, np.flatnonzero((phase >= 3.) & (phase <= 8.)))


def test_penetration_penalty_is_training_only_and_recorded_in_the_trained_reward():
    assert {"penetration_penalty", "reset_focus_source"} <= set(CUBE1_TRAINING_ONLY)
    base = dict(V1GRewardConfig(penetration_persistent_penalty=0., penetration_immediate_penalty=0.).__dict__)
    identity = dict(reward=base, smoothness_scale=10., penetration_penalty=dict(at_3mm=.06, at_5mm=.3))
    trained = _trained_reward(identity)
    assert trained["penetration_persistent_penalty"] == .06 and trained["penetration_immediate_penalty"] == .3
    assert trained["action_rate_weight"] == base["action_rate_weight"] * 10.
    assert _trained_reward(dict(reward=base))["penetration_immediate_penalty"] == 0.


def test_graded_penetration_cost_at_the_teacher03_weights():
    config = V1GRewardConfig(penetration_persistent_penalty=.06, penetration_immediate_penalty=.3)
    limits = GradedPenetrationTerminationConfig()
    depth = torch.tensor([0., .002, .0025, .003, .004, .005, .008])
    cost = graded_penetration_cost(depth, limits, config)
    assert torch.allclose(cost, torch.tensor([0., 0., .03, .06, .18, .3, .3]), atol=1e-6)
