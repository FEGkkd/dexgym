"""The further randomization of 2026-12-26: DEXGYM_SKIN_TIME, DEXGYM_PALM_SKIN, DEXGYM_SPREAD_ALL, DEXGYM_SIDE_ZERO; without them everything stays as it was."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import domain, perception
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import WarpBatch


def draws(monkeypatch, n=2000, **settings):
    base = dict(FINGER_PADS=None, SKIN_RANGE=(.1, 3., .9, 1.), SKIN_DRAW=(0., 1.), SPRING_SPREAD=(.3, 4.), SKIN_TIME=None, SPREAD_ALL=False, BLOCK_COM=0.)
    for name, value in {**base, **settings}.items():
        monkeypatch.setattr(domain, name, value)
    seen = {}
    batch = SimpleNamespace(stream=nullcontext, set_domain=lambda factors, **hand: seen.update(hand))
    env = SimpleNamespace(num_envs=n, device=torch.device("cpu"), rng=torch.Generator().manual_seed(0), batch=batch)
    random = domain.DomainRandomization(domain.DomainConfig())
    random.gap = 1.
    random.reset(env, torch.ones(n, dtype=torch.bool))
    return seen


def test_time_constant(monkeypatch):
    old, new = draws(monkeypatch), draws(monkeypatch, SKIN_TIME=(.012, .025))
    assert "skin_time" not in old and new["skin_time"].shape == (2000,)
    assert .012 <= new["skin_time"].min() < .0125 and .0245 < new["skin_time"].max() <= .025
    assert torch.equal(old["skin"], new["skin"]) and torch.equal(old["spring"][0], new["spring"][0])


def test_spread_of_all_springs(monkeypatch):
    old, new = draws(monkeypatch), draws(monkeypatch, SPREAD_ALL=True)
    assert old["spring"][0].shape == (2000, 12) and new["spring"][0].shape == new["spring"][1].shape == (2000, 40)
    assert .7 <= new["spring"][0].min() < .71 and 1.29 < new["spring"][0].max() <= 1.3 and torch.rad2deg(new["spring"][1]).abs().max() <= 4.001
    assert sorted(domain.spring_order()) == list(range(40)) and domain.spring_order()[:12] == [*range(0, 40, 4), 17, 37]
    monkeypatch.setattr(domain, "SPREAD_ALL", False)
    assert domain.spring_order() == [*range(0, 40, 4), 17, 37]


def test_simulator_columns(monkeypatch):
    names = [f"{s}_finger{i}_col" for s in "lr" for i in range(1, 6)] + ["l_palm_col", "r_palm_col", "table"]
    model = SimpleNamespace(ngeom=13, geom=lambda g: SimpleNamespace(name=names[g]), geom_contype=np.ones(13), geom_conaffinity=np.ones(13), geom_priority=np.ones(13), dof_jntid=np.arange(40) + 7,
                            jnt_qposadr=np.arange(47) + 1)
    for palms, changed in ((False, 10), (True, 12)):
        monkeypatch.setattr(domain, "PALM_SKIN", palms)
        monkeypatch.setattr(domain, "SPREAD_ALL", palms)
        base = {"geom_solimp": torch.full((13, 5), .9), "geom_solref": torch.tensor([.02, 1.5]).repeat(13, 1), "jnt_stiffness": torch.ones(47), "qpos_spring": torch.zeros(48),
                "geom_friction": torch.ones(13, 3), "body_mass": torch.ones(3), "body_inertia": torch.ones(3, 3), "actuator_gainprm": torch.ones(40, 10), "actuator_biasprm": torch.ones(40, 10), "dof_damping": torch.ones(40)}
        batch = SimpleNamespace(model=model, device="cpu", num_envs=4, layout=SimpleNamespace(finger_qvel=np.arange(40)), _domain={k: (v.expand(4, *v.shape).clone(), v) for k, v in base.items()},
                                _domain_ids=(1, torch.arange(40), torch.arange(40)))
        batch._skin_ids = lambda: WarpBatch._skin_ids(batch)
        k = len(domain.spring_order())
        WarpBatch.set_domain(batch, torch.ones(4, 4), skin=torch.tensor([[.3, .002]]).repeat(4, 1), skin_time=torch.tensor([.012, .015, .02, .025]), spring=(torch.full((4, k), 1.2), torch.full((4, k), .05)))
        ref, imp = batch._domain["geom_solref"][0], batch._domain["geom_solimp"][0]
        assert torch.allclose(ref[:, :changed, 0], torch.tensor([.012, .015, .02, .025])[:, None].expand(4, changed)) and (ref[:, changed:, 0] == .02).all() and (ref[..., 1] == 1.5).all()
        assert torch.allclose(imp[:, :changed, 0], torch.tensor(.3)) and torch.allclose(imp[:, changed:, 0], torch.tensor(.9))
        assert int((batch._domain["jnt_stiffness"][0][0] == 1.2).sum()) == int((batch._domain["qpos_spring"][0][0] > 0).sum()) == k


def test_center_of_mass(monkeypatch):
    old, new = draws(monkeypatch), draws(monkeypatch, BLOCK_COM=2.)
    com = 1e3 * new["block_com"]
    assert "block_com" not in old and com.shape == (2000, 3) and 1.95 < com.amax(0).min() and com.amin(0).max() < -1.95 and com.abs().max() <= 2.
    assert torch.equal(old["skin"], new["skin"]) and torch.equal(old["spring"][0], new["spring"][0])


def test_free_fall_does_not_turn_the_block(monkeypatch):
    import mujoco
    from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import load_model

    def turned(model, com):
        b = model.body("cube1").id; q = model.jnt_qposadr[model.body_jntadr[b]]; data = mujoco.MjData(model)
        model.body_ipos[b] += com; data.qpos[q:q + 7] = (0., 0., 5., 1., 0., 0., 0.)
        for _ in range(100):
            mujoco.mj_step(model, data)
        return float(np.degrees(2. * np.arccos(min(1., abs(data.qpos[q + 3]))))), 5. - data.qpos[q + 2]

    monkeypatch.delenv("DEXGYM_BLOCK_COM", raising=False)
    plain = load_model()
    monkeypatch.setenv("DEXGYM_BLOCK_COM", "2")
    movable = load_model()
    b = plain.body("cube1").id
    assert plain.body_simple[b] == 1 and movable.body_simple[b] == 0 and np.array_equal(plain.body_ipos, movable.body_ipos)
    angle, fell = turned(movable, (.002, -.001, .002))
    assert angle < 1e-3 and abs(fell - .5 * 9.81 * .2 ** 2) < .004


def test_sideways_zero(monkeypatch):
    n = 3000
    state = torch.zeros(n, perception.PERCEPTION_WIDTH, dtype=torch.float64)
    state[:, perception._SEED], state[:, perception._ARM_SCALE] = torch.arange(n) * 7919 + 1, 1.
    zero = lambda side: torch.rad2deg(perception.Perception.finger_zero(SimpleNamespace(gap=1., config=SimpleNamespace(finger_zero_deg=(-3., 3.), hand_reach_deg=None, side_zero_deg=side)), state))
    old, new, side = zero(0.), zero(4.), torch.arange(40) % 4 == 1
    assert (old[:, side] == 0.).all() and torch.equal(old[:, ~side], new[:, ~side])
    assert 3.9 < new[:, side].max() <= 4.0001 and -4.0001 <= new[:, side].min() < -3.9 and abs(torch.corrcoef(new[:, side].T)[0, 1]) < .1
