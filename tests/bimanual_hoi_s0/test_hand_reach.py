"""DEXGYM_HAND_REACH="LO,HI[,INNER]": three fingers of a hand that reach too little together (run with DEXGYM_CAMERA_OBS=1 DEXGYM_WRIST_OBS=1)."""
import os
from dataclasses import replace

import pytest
import torch

for name in ("DEXGYM_CAMERA_OBS", "DEXGYM_WRIST_OBS"): os.environ.setdefault(name, "1")
from dexgym.tasks.direct.bimanual_hoi_s0 import perception as P

if not P.WRIST_OBS:
    pytest.skip("needs DEXGYM_WRIST_OBS=1", allow_module_level=True)


def draws(*reach):
    model = P.Perception(replace(P.PerceptionConfig(), finger_zero_deg=(0., 0.), hand_reach_deg=reach or None))
    state = torch.zeros(4000, P.PERCEPTION_WIDTH, dtype=torch.float64); state[:, P._SEED] = torch.arange(4000); state[:, P._ARM_SCALE] = 1.
    return torch.rad2deg(model.finger_zero(state)).reshape(-1, 2, 5, 4)


def test_outer_fingers_as_before():
    z = draws(-6., 0.)
    assert z[..., 1].abs().max() == 0 and z[:, :, :2].abs().max() == 0                # never sideways, never thumb and index
    assert torch.allclose(z[:, :, 2, 0], z[:, :, 4, 3]) and -6 <= z.min() < -5.9 and z.max() <= 0
    assert torch.equal(z, draws(-6., 0., 0.))


def test_some_hands_lose_index_middle_and_ring_instead():
    outer, z = draws(-6., 0.), draws(-6., 0., .5)
    inner = z[:, :, 1, 0] != 0
    assert abs(inner.double().mean() - .5) < .02 and z[:, :, 0].abs().max() == 0
    assert z[inner][:, 4].abs().max() == 0 and torch.equal(z[~inner], outer[~inner])
    assert torch.allclose(z[:, :, 2:4, 0], outer[:, :, 2:4, 0])                       # the size of the error stays the same draw


def test_wrong_values_are_refused():
    for bad in ((1., 0.), (-6., 0., 2.), (-6.,)):
        with pytest.raises(ValueError): draws(*bad)
