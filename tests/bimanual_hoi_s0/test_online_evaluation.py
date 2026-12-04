import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import DELTA_DIM, DELTA_SLICES
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.evaluation_manager import (
    HORIZONS, _NativePolicy, _frames, _prediction_windows, _pulse_scores,
)


def test_warp_cases_use_distinct_qualified_frames_and_exclude_terminal():
    eligible = np.array([640, 400, 0, 200, 400, 639, 450])
    assert np.array_equal(_frames(eligible, 641, 4), [0, 200, 400, 639])
    assert np.array_equal(_frames(eligible, 641, 24), [0, 200, 400, 450, 639])
    with pytest.raises(ValueError, match="frame zero"):
        _frames(eligible[eligible != 0], 641, 24)


def test_prediction_keeps_actual_short_prefix_and_masks_later_reset_states():
    count, lanes = 25, 2
    rows = torch.arange(count * lanes).reshape(count, lanes, 1)
    valid = torch.ones((count, lanes), dtype=torch.bool)
    valid[2:, 0] = False
    valid[-1, 1] = False
    real = {"x": rows, "x1": rows + 1, "u": rows + 50, "aux": rows + 100,
            "full_step": torch.ones_like(valid), "valid": valid}
    result = _prediction_windows(real)
    first_lane = result["env"] == 0
    assert int(first_lane.sum()) == 1
    assert result["mask"][first_lane].sum() == 2
    assert {span: int(result["mask"][:, span - 1].sum()) for span in HORIZONS} == {1: 4, 2: 4, 4: 3, 8: 3, 16: 2}
    assert torch.equal((result["x1"] - result["x"])[result["mask"]], torch.ones(42, 1, dtype=torch.long))
    real["valid"].zero_()
    assert _prediction_windows(real) is None


def test_native_adapter_calls_frozen_tensor_actor_with_exact_observation_schema():
    class ActorInput(torch.nn.Module):
        def forward(self, observation):
            return observation[:, :52]

    obs = torch.arange(757, dtype=torch.float32).repeat(2, 1)
    native_actor = _NativePolicy(ActorInput())
    assert torch.equal(native_actor({"policy": obs}), obs[:, :52])


def test_action_response_counts_direction_only_for_detectable_measured_motion():
    physical = torch.zeros((4, DELTA_DIM))
    predicted, repeat = torch.zeros_like(physical), torch.zeros_like(physical)
    p = DELTA_SLICES["object_position"].start
    physical[:, p] = torch.tensor([.001, .002, .001, 0.])
    predicted[:, p] = torch.tensor([.001, -.002, -.001, .02])
    repeat[2, p] = .0003
    scores = _pulse_scores(physical, predicted, repeat, torch.ones(4, dtype=torch.bool), (1.e-5, .001))
    assert scores["object_position"]["detectable"] == 2
    assert scores["object_position"]["same_direction"] == 1
    assert scores["object_position"]["magnitude_ratio_median"] == 1.
    assert scores["object_rotation"]["detectable"] == 0
    assert scores["object_rotation"]["median_cosine"] is None
