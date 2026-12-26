"""Frame-zero pose jitter must not affect other resets, costs or draws."""
from dataclasses import asdict
import math
from types import SimpleNamespace
import torch
import pytest
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train import _start_transfer
from dexgym.tasks.direct.bimanual_hoi_s0.contact_transfer import ContactTransfer
from dexgym.tasks.direct.bimanual_hoi_s0.env import TrackingEnv
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import _trained_reward
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG


def test_pose_scope():
    a, b = _start_transfer(None), _start_transfer((2., 1., .8))
    assert a == ContactTransfer()
    assert {k for k, v in asdict(a).items() if v != asdict(b)[k]} == {
        "start_translation_m", "start_rotation_deg", "start_noise_probability"}
    def reward(cfg):
        return _trained_reward(dict(cube1_contact_transfer=asdict(cfg), reward=asdict(REWARD_CONFIG)))
    assert reward(a) == reward(b)
    n = 65536
    pose = torch.zeros(n, 7)
    pose[:, 6] = 1.
    def draw(cfg):
        env = SimpleNamespace(rng=torch.Generator().manual_seed(49), device="cpu", table_support=None)
        q = TrackingEnv._perturbed_object_pose(env, pose, (
            cfg.start_translation_m, math.radians(cfg.start_rotation_deg), cfg.start_noise_probability))
        other = TrackingEnv._perturbed_object_pose(env, pose, (.003, math.radians(3.), .5))
        return q, other, env.rng.get_state()
    old, rsi, rng = draw(a)
    new, rsi2, rng2 = draw(b)
    assert torch.equal(rsi, rsi2) and torch.equal(rng, rng2)
    d = 1000 * new[:, :3].norm(dim=1)
    ang = 2 * torch.rad2deg(torch.asin(new[:, 3:6].norm(dim=1)))
    print('N', n, 'coverage', float((d > 0).float().mean()), 'mm', float(d.max()), 'deg', float(ang.max()))
    assert .79 < (d > 0).float().mean() < .81
    assert 1.99 < d.max() <= 2.00001 and .99 < ang.max() <= 1.00001
    assert not (d[old[:, :3].norm(dim=1) > 0] == 0).any()
    torch.testing.assert_close(new[:, 3:].norm(dim=1), torch.ones(n))


@pytest.mark.parametrize("bad", [(-1, 1, .8), (2, -1, .8), (2, 1, 1.1), (2, float("nan"), .8)])
def test_pose_validation(bad):
    with pytest.raises(ValueError):
        _start_transfer(bad)
