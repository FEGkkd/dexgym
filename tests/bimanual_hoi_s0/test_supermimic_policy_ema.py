from copy import deepcopy

import pytest
import torch
from torch import nn

from dexgym.algorithms.supermimic.dex_reference.common import EmpiricalNorm
from dexgym.algorithms.supermimic.dex_reference.policy_ema import PolicyEMA


def _actor(device="cpu"):
    return nn.Sequential(EmpiricalNorm(3), nn.Linear(3, 2)).to(device)


@torch.no_grad()
def _change_policy(actor, value):
    for parameter in actor.parameters():
        parameter.fill_(value)
    batch = torch.arange(12, device=actor[1].weight.device, dtype=torch.float32).reshape(4, 3)
    actor[0].update(batch + value)


def _assert_state_matches(actual, expected):
    for name, value in actual.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)


def test_ema_averages_parameters_and_copies_normalization_in_place():
    live = _actor().train()
    _change_policy(live, 0.0)
    ema = PolicyEMA(live, decay=0.75)
    obs = torch.tensor([[1.0, 3.0, 4.0]])
    torch.testing.assert_close(ema(obs), live(obs), rtol=0, atol=0)
    assert ema.num_updates.item() == 0
    ema.train()
    assert live.training and not ema.training and not ema.actor.training
    assert all(not parameter.requires_grad for parameter in ema.actor.parameters())

    addresses = [tensor.data_ptr() for tensor in ema.state_dict().values()]
    for count, (value, expected) in enumerate(((4.0, 1.0), (9.0, 3.0)), start=1):
        _change_policy(live, value)
        ema.update(live)
        for parameter in ema.actor.parameters():
            torch.testing.assert_close(parameter, torch.full_like(parameter, expected), rtol=0, atol=0)
        for parameter in live.parameters():
            torch.testing.assert_close(parameter, torch.full_like(parameter, value), rtol=0, atol=0)
        _assert_state_matches(ema.actor[0], live[0])
        assert ema.num_updates.item() == count
    assert [tensor.data_ptr() for tensor in ema.state_dict().values()] == addresses


def test_ema_checkpoint_restores_shadow_update_count_and_decay():
    live = _actor()
    original = PolicyEMA(live, decay=0.75)
    _change_policy(live, 1.0)
    original.update(live)
    resumed = PolicyEMA(live, decay=0.9)
    resumed.load_state_dict(deepcopy(original.state_dict()))
    assert resumed.decay == original.decay
    _assert_state_matches(resumed, original)

    _change_policy(live, 2.0)
    original.update(live)
    resumed.update(live)
    _assert_state_matches(resumed, original)
    assert resumed.num_updates.item() == 2


@pytest.mark.parametrize("bad_actor", ["parameter_names", "buffer_shape"])
def test_ema_rejects_mismatched_live_state_before_updating(bad_actor):
    live = _actor()
    ema = PolicyEMA(live)
    original = deepcopy(ema)
    _change_policy(live, 0.0)
    if bad_actor == "parameter_names":
        live.register_parameter("another", nn.Parameter(torch.zeros(1)))
    else:
        live[0]._mean = torch.zeros(1, 2)
    with pytest.raises(ValueError, match=r"EMA (parameter names|buffer '.+?' has incompatible)"):
        ema.update(live)
    _assert_state_matches(ema, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a CUDA device")
def test_ema_cuda_graph_replay_matches_eager():
    live = _actor("cuda")
    captured = PolicyEMA(live, decay=0.75)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        captured.update(live)
    torch.cuda.current_stream().wait_stream(stream)
    eager = deepcopy(captured)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured.update(live)
    captured.load_state_dict(eager.state_dict())
    for value in (1.0, -2.0, 3.0):
        _change_policy(live, value)
        eager.update(live)
        graph.replay()
        _assert_state_matches(captured, eager)
