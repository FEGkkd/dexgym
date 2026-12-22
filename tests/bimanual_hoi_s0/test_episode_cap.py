import torch

from dexgym.tasks.direct.bimanual_hoi_s0.episode_cap import UNLIMITED, EpisodeCap
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import TaskProgress, Transition


def _transition(steps, failure):
    n = len(steps)
    no = torch.zeros(n, dtype=torch.bool)
    zero = torch.zeros(n, dtype=torch.long)
    return Transition(TaskProgress(zero, torch.tensor(steps), zero, zero), torch.tensor(failure), no, no, no)


def test_cap_stops_late_starts_only_and_never_hides_a_failure():
    cap = EpisodeCap(200, 500, 4, "cpu")
    cap.begin(torch.tensor([True, True, True, False]), torch.tensor([0, 64, 64, 64]), torch.Generator().manual_seed(0))
    assert cap.steps[0] == UNLIMITED and cap.steps[3] == UNLIMITED
    assert 200 <= cap.steps[1] <= 500 and 200 <= cap.steps[2] <= 500
    out = cap.apply(_transition([500, 500, 500, 500], [False, False, True, False]))
    assert out.truncated.tolist() == [False, True, False, False]
    assert out.done.tolist() == [False, True, True, False]
    assert not cap.apply(_transition([199] * 4, [False] * 4)).done.any()


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("DEXGYM_EPISODE_CAP", raising=False)
    assert EpisodeCap.from_environment(4, "cpu") is None
