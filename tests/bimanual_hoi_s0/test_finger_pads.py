"""Resistance of the finger pads to turning and rolling (DEXGYM_FINGER_PADS): ranges, one draw per world and episode, contact rows, both simulators' friction columns."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import domain


def make(monkeypatch, pads, n=300, fixed=None):
    monkeypatch.setattr(domain, "FINGER_PADS", pads)
    seen = {}
    batch = SimpleNamespace(stream=nullcontext, set_domain=lambda factors, **hand: (seen.clear(), seen.update(hand)))
    env = SimpleNamespace(num_envs=n, device=torch.device("cpu"), rng=torch.Generator().manual_seed(0), batch=batch)
    random = domain.DomainRandomization(domain.DomainConfig(finger_friction=(.25, .55)), fixed=fixed)
    random.gap = 1.
    random.reset(env, torch.ones(n, dtype=torch.bool))
    return env, random, seen


def test_range_and_new_episode(monkeypatch):
    env, random, seen = make(monkeypatch, (0., 6., 2., 8.))
    pads = seen["pads"].clone()
    assert pads.shape == (300, 2) and pads[:, 0].max() < .006 and .002 <= pads[:, 1].min() and pads[:, 1].max() < .008
    assert pads[:, 0].std() > .001 and abs(torch.corrcoef(pads.T)[0, 1]) < .2
    mask = torch.arange(300) < 100
    random.reset(env, mask)
    assert torch.equal(seen["pads"][~mask], pads[~mask]) and (seen["pads"][mask] != pads[mask]).all()


def test_off_and_fixed(monkeypatch):
    assert "pads" not in make(monkeypatch, None)[2]
    pads = make(monkeypatch, (0., 6., 2., 8.), fixed=(1., 1., 1., 1.))[2]["pads"]
    assert torch.allclose(pads, torch.tensor([.003, .005]))


def test_model_and_simulator(monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    fingers = "".join(f'<body pos="0 {.1 * k} 1"><freejoint/><geom name="{s}_finger{i}_tip" size=".01" priority="1" friction=".6 .005 .0001"/></body>'
                      for k, (s, i) in enumerate((s, i) for s in "lr" for i in range(1, 6)))
    model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom name="table" type="plane" size="1 1 .1"/>{fingers}</worldbody></mujoco>')
    for name in ("finger_skin", "finger_spring", "little_spring", "finger_damping"):
        monkeypatch.setattr(domain, name, lambda: None)
    monkeypatch.setattr(domain, "DomainConfig", lambda: SimpleNamespace(joint_friction_deg=None))
    layout = lambda m: SimpleNamespace(actuator_ids=[], finger_qvel=[])
    monkeypatch.setattr(domain, "FINGER_PADS", None)
    assert domain.apply_hand_gaps(model, layout) is model
    for pads, rows in (((0., 6., 2., 8.), 6), ((0., 6., 0., 0.), 4)):
        monkeypatch.setattr(domain, "FINGER_PADS", pads)
        new = domain.apply_hand_gaps(model, layout)
        assert (new.geom_condim[1:] == rows).all() and new.geom_condim[0] == 3 and (model.geom_condim == 3).all()
        assert np.allclose(new.geom_friction[1:], [.6, .003, .0005 * (pads[2] + pads[3])]) and np.allclose(model.geom_friction[1:], [.6, .005, .0001])


def test_warp_columns():
    from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import WarpBatch
    base = torch.tensor([.6, .005, .0001]).expand(3, 3).clone()
    batch = SimpleNamespace(_finger_geoms=(torch.tensor([1, 2]), torch.tensor([0, 5])), _domain={"geom_friction": (base.expand(4, 3, 3).clone(), base)}, _pads=None)
    factors = torch.full((4, 10), .5)
    WarpBatch.set_finger_friction(batch, factors)
    assert torch.allclose(batch._domain["geom_friction"][0][:, 1:], .5 * base[1:]) and torch.allclose(batch._domain["geom_friction"][0][:, 0], base[0])
    batch._domain["geom_friction"][0][:, 1:, 1:] = torch.tensor([.003, .004])
    batch._pads = torch.full((4, 2), .003)
    WarpBatch.set_finger_friction(batch, .5 * factors)  # a slip changes the sliding only
    assert torch.allclose(batch._domain["geom_friction"][0][:, 1:], torch.tensor([.15, .003, .004]))


def test_palms(monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    names = [f"{s}_finger{i}_tip" for s in "lr" for i in range(1, 6)] + ["l_palm_collision", "r_palm_collision"]
    bodies = "".join(f'<body pos="0 {.1 * k} 1"><freejoint/><geom name="{n}" size=".01" priority="1" friction=".6 .005 .0001"/></body>' for k, n in enumerate(names))
    model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom name="table" type="plane" size="1 1 .1"/>{bodies}</worldbody></mujoco>')
    for name in ("finger_skin", "finger_spring", "little_spring", "finger_damping"):
        monkeypatch.setattr(domain, name, lambda: None)
    monkeypatch.setattr(domain, "DomainConfig", lambda: SimpleNamespace(joint_friction_deg=None))
    monkeypatch.setattr(domain, "FINGER_PADS", (0., 8., 0., 8.))
    layout = lambda m: SimpleNamespace(actuator_ids=[], finger_qvel=[])
    for on in (False, True):
        monkeypatch.setattr(domain, "PALM_PADS", on)
        new = domain.apply_hand_gaps(model, layout)
        assert (new.geom_condim[1:11] == 6).all() and (new.geom_condim[11:] == (6 if on else 3)).all() and new.geom_condim[0] == 3
        assert np.allclose(new.geom_friction[11:], [.6, .004, .004] if on else [.6, .005, .0001])
