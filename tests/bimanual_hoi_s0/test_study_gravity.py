import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.study_gravity import GravityRamp, sampled_context


def test_gravity_replay_reconstructs_actual_physical_ticks_after_wrap():
    ramp = GravityRamp(prefill_controls=64, controls_per_iteration=2)
    ids = torch.tensor([[0, 4, 8], [1, 5, 9]])
    near_end = 64 + 2 * 1497
    result = ramp.replay_z(ids, first_control=near_end, num_envs=4)
    expected = torch.tensor([-9.81 * ramp.scale(i) for i in (1498, 1498, 1499)])
    torch.testing.assert_close(result, expected.expand_as(result), rtol=0., atol=0.)
    assert ramp.scale(0) == ramp.scale(1) == 0.
    assert ramp.scale(1500) == ramp.scale(1501) == 1.


def test_context_uses_recorded_gravity_for_windows_and_imagination_starts():
    context = torch.arange(10, dtype=torch.float32).repeat(2, 1)
    environments = torch.tensor([0, 1])
    z = torch.tensor([[-1., -2.], [-3., -4.]])
    rollout = sampled_context(dict(env=environments, gravity_z=z), context)
    assert torch.equal(rollout[..., 2], z)
    assert torch.equal(rollout[..., 3:], context[:, None, 3:].expand(2, 2, 7))
    start = sampled_context(dict(env=environments, gravity_z=z[:, 0]), context)
    assert torch.equal(start, rollout[:, 0])
