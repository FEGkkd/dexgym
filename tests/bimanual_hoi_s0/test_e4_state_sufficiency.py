"""A state-sufficiency comparison must preserve the actual issued sequence."""

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics import state_sufficiency as analysis
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_SLICES


def test_same_state_and_commands_are_required_for_cache_influence():
    b, h = 3, 8
    pose = torch.eye(3).reshape(-1)
    state = torch.zeros(b, h, 134)
    state[..., STATE_SLICES["object_rotation"]] = pose
    state[..., STATE_SLICES["wrist_rotation"]] = pose.repeat(2)
    command = torch.zeros(b, h, 64)
    command[:, :, 46:] = pose.repeat(2)
    same = dict(exact_start=torch.ones(b, dtype=torch.bool), valid=torch.ones(b, h, dtype=torch.bool),
                state=state, command=command, warmstart=torch.ones(b, 11),
                contact=torch.ones(b, h, 2, 6), changed_fields=[])
    changed = state.clone()
    changed[..., STATE_SLICES["object_position"]] = torch.tensor([.002, 0., 0.])
    changed_command = command.clone()
    changed_command[1, 2, 0] = .2
    altered = same | dict(state=changed, command=changed_command, exact_start=torch.tensor([1, 1, 0]).bool(),
                           warmstart=torch.zeros(b, 11))
    packet = dict(episode_id=torch.arange(b), complete_before_branch=torch.ones(b, dtype=torch.bool),
                  anchor_contact=torch.ones(b, 2, 6), arms=dict(baseline=same, repeat=same, zero_warmstart=altered),
                  decode_only=dict(history_twist=torch.zeros(b, 2, 6), older_twist=torch.ones(b, 2, 6),
                                   both_feasible=torch.ones(b, dtype=torch.bool), original=command[:, 0],
                                   alternate=changed_command[:, 2]))
    scored = analysis._report([packet])
    assert scored["exactly_restored_sources"] == 2
    assert scored["horizons"]["2"]["all"]["byte_identical_issued"] == 2
    fourth = scored["horizons"]["4"]["all"]
    assert fourth["complete_comparisons"] == 2
    assert fourth["byte_identical_issued"] == fourth["unique_episodes"] == 1
    assert fourth["channels"]["object_position"]["repeat_noise"]["p95"] == 0.
    assert fourth["channels"]["object_position"]["cleared_cache_effect"]["p95"] == 2.
    assert scored["controller_memory"]["changed_issued"] == 1
