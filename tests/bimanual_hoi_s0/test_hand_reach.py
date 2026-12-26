"""Fingers that stay short together (DEXGYM_HAND_REACH) and the index finger that goes with them (DEXGYM_HAND_REACH_INDEX)."""

import os
import subprocess
import sys

CODE = """
import torch, numpy as np
from dataclasses import replace
import dexgym.tasks.direct.bimanual_hoi_s0.perception as P
n = 2048
state = torch.zeros((n, P.PERCEPTION_WIDTH)); state[:, P._SEED] = torch.arange(n).float() + 5; state[:, P._ARM_SCALE] = 1; state[:, P._SCALE] = 1
def zero(**change):
    p = P.Perception(replace(P.PerceptionConfig(), **change)); p.set_gap(10**6, "cpu")
    return np.degrees(p.finger_zero(state).numpy()).reshape(n, 2, 5, 4), p.config.to_dict() if hasattr(p.config, "to_dict") else {}
off, _ = zero(hand_reach_deg=None, hand_reach_index=None)
three, record = zero(hand_reach_deg=(-7., 1.), hand_reach_index=None)
assert "hand_reach_index" not in record
for name, sides in (("left", (0,)), ("right", (1,)), ("both", (0, 1))):
    shift = zero(hand_reach_deg=(-7., 1.), hand_reach_index=name)[0] - off
    old = three - off
    assert np.abs(shift[..., 1]).max() == 0 and np.abs(shift[:, :, 0]).max() == 0  # sideways joints and thumbs stay
    assert np.array_equal(shift[:, :, 2:], old[:, :, 2:])
    for side in (0, 1):
        index = shift[:, side, 1][:, [0, 2, 3]]
        assert np.abs(index - (old[:, side, 2, :1] if side in sides else 0)).max() < 1e-4
    assert -7.01 < shift.min() < -6.8 and .8 < shift.max() < 1.01
for wrong in (dict(hand_reach_deg=None, hand_reach_index="left"), dict(hand_reach_deg=(-7., 1.), hand_reach_index="middle")):
    try:
        zero(**wrong)
    except ValueError:
        continue
    raise AssertionError(wrong)
"""


def test_index_goes_with_the_other_three():
    env = {k: v for k, v in os.environ.items() if not k.startswith("DEXGYM_HAND_REACH")}
    env.update(DEXGYM_WRIST_OBS="1", DEXGYM_CAMERA_OBS="1", DEXGYM_FINGER_ZERO="-2.5,2.5")
    result = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
