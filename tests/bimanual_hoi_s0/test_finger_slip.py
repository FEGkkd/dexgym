"""Fingers that lose their hold for a moment (DEXGYM_FINGER_SLIP): how often, how long, how much, and that a new episode starts with a good hold."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import domain


class Batch:
    def __init__(self):
        self.friction = None

    def stream(self):
        return nullcontext()

    def set_domain(self, factors, **hand):
        self.friction = hand["finger_friction"].clone()

    def set_finger_friction(self, factors):
        self.friction = factors.clone()


def make(monkeypatch, slip, n=400):
    monkeypatch.setattr(domain, "FINGER_SLIP", slip)
    env = SimpleNamespace(num_envs=n, device=torch.device("cpu"), rng=torch.Generator().manual_seed(0), batch=Batch())
    random = domain.DomainRandomization(domain.DomainConfig(finger_friction=(.25, .55)))
    random.reset(env, torch.ones(n, dtype=torch.bool))
    return env, random


def test_rate_length_and_depth(monkeypatch):
    env, random = make(monkeypatch, (1., .1, .4, .2, .5))
    seen = []
    for _ in range(500):  # 10 s
        random.slip(env)
        assert torch.equal(env.batch.friction, random.friction_now())
        seen.append(env.batch.friction / random.finger_friction)
    ratio = torch.stack(seen)
    low = ratio < .999
    assert ((ratio[low] >= .2 - 1e-5) & (ratio[low] <= .5 + 1e-5)).all()
    starts = low[1:] & (~low[:-1] | ((ratio[1:] - ratio[:-1]).abs() > 1e-6))
    per_second = starts.float().mean() / .02
    share = low.float().mean()
    assert .7 < per_second < 1. and .16 < share < .23  # one per second while it holds; 0.25 s each, so about a fifth of the time
    assert (domain.HAND_FRICTION * random.finger_friction >= .25 - 1e-6).all()  # the episode's friction itself stays in its range


def test_new_episode_holds(monkeypatch):
    env, random = make(monkeypatch, (5., 1., 2., .1, .2))
    for _ in range(100):
        random.slip(env)
    assert (random.slip_left > 0).float().mean() > .5
    mask = torch.arange(env.num_envs) < 100
    before = random.friction_now().clone()
    random.reset(env, mask)
    assert torch.equal(random.friction_now()[mask], random.finger_friction[mask]) and torch.equal(random.friction_now()[~mask], before[~mask])
    assert torch.equal(env.batch.friction, random.friction_now())


def test_off(monkeypatch):
    env, random = make(monkeypatch, None)
    before = env.batch.friction.clone()
    random.slip(env)
    assert random.slip_left is None and torch.equal(env.batch.friction, before)
    monkeypatch.setattr(domain, "FINGER_SLIP", (1., .1, .4, .2, .5))
    random.gap = 0.  # before the ramp nothing slips
    for _ in range(50):
        random.slip(env)
    assert torch.equal(random.friction_now(), random.finger_friction)


def test_fixed_domain_never_slips(monkeypatch):
    env, random = make(monkeypatch, (5., 1., 2., .1, .2))
    random.fixed = (1., 1., 1., 1.)
    random.slip(env)
    assert random.slip_left is None


def test_bad_settings_are_refused(monkeypatch):
    import importlib

    monkeypatch.setenv("DEXGYM_FINGER_SLIP", "1,0.1,0.4,0.2,0.5")
    monkeypatch.delenv("DEXGYM_FINGER_FRICTION", raising=False)
    with pytest.raises(ValueError):
        importlib.reload(domain)
    monkeypatch.delenv("DEXGYM_FINGER_SLIP")
    importlib.reload(domain)


def test_some_episodes_never_slip(monkeypatch):
    monkeypatch.setattr(domain, "FINGER_SLIP_FREE", .4)
    env, random = make(monkeypatch, (4., .1, .2, .2, .5), n=2000)
    count = torch.zeros(env.num_envs)
    for _ in range(300):
        random.slip(env)
        count += (random.slip_left > 0).float().mean(-1)
    share, rate = count / 300, random.slip_rate[:, 0]
    assert abs((rate == 0).float().mean() - .4) < .04 and (share[rate == 0] == 0).all() and (share[rate > .1] > 0).all()
    assert torch.corrcoef(torch.stack((share, rate)))[0, 1] > .95 and .9 < rate.max() <= 1.
    mask, before = torch.arange(env.num_envs) < 500, rate.clone()
    random.reset(env, mask)
    assert torch.equal(random.slip_rate[~mask, 0], before[~mask]) and (random.slip_rate[mask, 0] != before[mask]).float().mean() > .7
