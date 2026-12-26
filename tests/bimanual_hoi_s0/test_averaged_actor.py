"""DEXGYM_AVERAGED_ACTOR: the average follows the weights, takes the buffers as they are and leaves the actor alone."""

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import online_engine as OE


def test_average_follows_the_weights(monkeypatch):
    monkeypatch.setattr(OE, "AVERAGED_ACTOR", .9)
    actor = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    engine = object.__new__(OE.OnlineCubeEngine)
    engine.modules, engine.averaged_actor, engine.policy_updates = lambda: {"actor": actor}, None, 0
    weight = actor[0].weight
    values = []
    for step in range(1, 41):
        with torch.no_grad():
            weight.fill_(float(step))
            actor[1].running_mean.fill_(float(step))
        engine.policy_updates = step
        engine._average_actor()
        values.append(float(engine.averaged_actor[0][0, 0]))
    expected = 1.
    for step in range(1, 41):  # a plain mean at first, then a tenth of every new policy
        expected += max(.1, 1. / (1. + step)) * (step - expected)
        assert abs(values[step - 1] - expected) < 1e-4
    state = engine.averaged_actor_state()
    assert torch.equal(state["0.weight"], engine.averaged_actor[0]) and float(weight.detach()[0, 0]) == 40.
    assert float(state["1.running_mean"][0]) == 40.
    actor.load_state_dict(state)  # the same names and shapes as the actor itself
