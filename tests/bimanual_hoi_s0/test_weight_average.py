import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.weight_average import WeightAverage


def test_average_follows_the_weights_and_leaves_them_alone(monkeypatch):
    monkeypatch.delenv("DEXGYM_ACTOR_AVERAGE", raising=False)
    assert WeightAverage.from_environment() is None
    monkeypatch.setenv("DEXGYM_ACTOR_AVERAGE", "0.9")
    average = WeightAverage.from_environment()
    net = torch.nn.Linear(2, 1)
    values = []
    for step in range(400):
        with torch.no_grad():
            net.weight.fill_(5.0 + (-1) ** step)
        values.append(net.weight.clone())
        average.update(net)
    assert torch.equal(net.weight, values[-1])
    assert (average.state["weight"] - 5.0).abs().max() < 0.1
