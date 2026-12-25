"""Fingers that drag the block although they hardly touch it (DEXGYM_FINGER_STICK)."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import domain
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import WarpBatch


class Batch:
    stick = None

    def stream(self):
        return nullcontext()

    def set_domain(self, factors, **hand):
        self.friction = hand["finger_friction"].clone()

    def set_finger_stick(self, stick, limit):
        self.stick, self.limit = stick.clone(), limit


def make(monkeypatch, stick, n=1000):
    monkeypatch.setattr(domain, "FINGER_STICK", stick)
    env = SimpleNamespace(num_envs=n, device=torch.device("cpu"), rng=torch.Generator().manual_seed(0), batch=Batch())
    random = domain.DomainRandomization(domain.DomainConfig(finger_friction=(.25, .55)))
    random.reset(env, torch.ones(n, dtype=torch.bool))
    return env, random


def test_off_changes_nothing(monkeypatch):
    env, random = make(monkeypatch, None)
    assert random.stick is None and env.batch.stick is None and torch.equal(random.friction_told(), random.friction_now())
    after_off = torch.rand(3, generator=env.rng)
    env, _ = make(monkeypatch, None)
    assert torch.equal(torch.rand(3, generator=env.rng), after_off)


def test_one_draw_per_episode(monkeypatch):
    env, random = make(monkeypatch, (0., .5))
    assert random.stick.shape == (1000, 1) and 0. <= random.stick.min() < .02 and .48 < random.stick.max() <= .5
    assert torch.allclose(env.batch.stick * domain.HAND_FRICTION, random.stick) and env.batch.limit == pytest.approx(1. / domain.HAND_FRICTION)
    mask, before = torch.arange(1000) < 300, random.stick.clone()
    random.reset(env, mask)
    assert torch.equal(random.stick[~mask], before[~mask]) and (random.stick[mask] != before[mask]).all()
    told = domain.HAND_FRICTION * random.friction_told()
    assert torch.allclose(told, domain.HAND_FRICTION * random.friction_now() + random.stick / domain.STICK_LOAD) and told.max() < 1.
    assert (domain.HAND_FRICTION * random.finger_friction <= .55 + 1e-6).all()  # chris's friction range itself stays


def test_friction_follows_the_load():
    base = torch.tensor([[1., .005, .0001], [.7, .005, .0001], [.7, .005, .0001], [.7, .005, .0001]])
    batch = SimpleNamespace(_finger_geoms=(torch.tensor([1, 2, 3]), torch.tensor([0, 0, 7])), _domain={"geom_friction": (base.expand(2, 4, 3).clone(), base)},
                            _finger_stick=None, _finger_load=None, _finger_friction=None)
    batch._drag = lambda load=None: WarpBatch._drag(batch, load)
    own = torch.full((2, 10), .4 / .7)
    WarpBatch.set_finger_friction(batch, own)
    now = lambda: batch._domain["geom_friction"][0][:, :, 0]
    assert torch.allclose(now()[:, 1:], torch.tensor(.4))
    rest = batch._domain["geom_friction"][0][:, :, 1:].clone()
    WarpBatch.set_finger_stick(batch, torch.tensor([[.3], [0.]]) / .7, 1. / .7)
    load = torch.zeros(2, 2, 6)
    load[:, 0, 0], load[:, 1, 2] = 2., .3
    batch._drag(load)
    assert torch.allclose(now()[0], torch.tensor([1., .55, .55, 1.])) and torch.allclose(now()[1, 1:], torch.tensor(.4))
    assert torch.equal(batch._domain["geom_friction"][0][:, :, 1:], rest)  # turning and rolling stay
    WarpBatch.set_finger_friction(batch, .5 * own)  # a slip in between keeps the drag
    assert torch.allclose(now()[0, 1:], torch.tensor([.35, .35, 1.])) and torch.allclose(now()[1, 1:], torch.tensor(.2))


def test_bad_settings_are_refused(monkeypatch):
    import importlib

    monkeypatch.setenv("DEXGYM_FINGER_FRICTION", "0.25,0.55")
    for bad in ("0.5,0.1", "0,5", "0.1"):
        monkeypatch.setenv("DEXGYM_FINGER_STICK", bad)
        with pytest.raises(ValueError):
            importlib.reload(domain)
    monkeypatch.delenv("DEXGYM_FINGER_STICK")
    monkeypatch.delenv("DEXGYM_FINGER_FRICTION")
    importlib.reload(domain)
