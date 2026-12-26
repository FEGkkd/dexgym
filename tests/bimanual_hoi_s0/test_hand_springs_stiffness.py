"""DEXGYM_SPRING_TABLE (springs for the joints without one) and DEXGYM_FINGER_STIFFNESS with a range per hand."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import domain

TABLE = Path(__file__).parents[2] / "scripts/bimanual_hoi_s0/take6/springs.json"


def stiffness(config, n=2000):
    seen = {}
    batch = SimpleNamespace(stream=nullcontext, set_domain=lambda factors, **hand: seen.update(hand))
    env = SimpleNamespace(num_envs=n, device=torch.device("cpu"), rng=torch.Generator().manual_seed(0), batch=batch)
    random = domain.DomainRandomization(config)
    random.gap = 1.
    random.reset(env, torch.ones(n, dtype=torch.bool))
    return seen["finger_stiffness"]


def test_stiffness_per_hand(monkeypatch):
    monkeypatch.setattr(domain, "FINGER_PADS", None)
    both = stiffness(domain.DomainConfig(finger_stiffness=(.3, 1.5)))
    assert torch.equal(both, stiffness(domain.DomainConfig(finger_stiffness=(.3, 1.5, .3, 1.5))))  # the draws themselves stay the same
    hands = stiffness(domain.DomainConfig(finger_stiffness=(.3, 1.5, .3, 2.6)))
    assert torch.equal(hands[:, :5], both[:, :5]) and 2.4 < hands[:, 5:].max() < 2.6 and hands[:, 5:].min() >= .3
    for bad in ((.3,), (.3, 1.5, 2.), (1.5, .3), (.3, 9.)):
        with pytest.raises(ValueError):
            domain.DomainConfig(finger_stiffness=bad)


def test_springs(monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    bodies = "".join(f'<body pos="0 {.1 * i} 1"><joint name="j{i}" axis="1 0 0"/><geom name="g{i}" size=".01"/></body>' for i in range(40))
    motors = "".join(f'<position joint="j{i}" kp="{1 + i % 3}"/>' for i in range(40))
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody><actuator>{motors}</actuator></mujoco>")
    layout = lambda m: SimpleNamespace(actuator_ids=np.arange(40), finger_qvel=np.arange(40))
    for name in ("finger_skin", "finger_damping"):
        monkeypatch.setattr(domain, name, lambda: None)
    monkeypatch.setattr(domain, "DomainConfig", lambda: SimpleNamespace(joint_friction_deg=None))
    monkeypatch.setattr(domain, "FINGER_PADS", None)
    monkeypatch.setattr(domain, "finger_spring", lambda: (.024, 15.))
    monkeypatch.setattr(domain, "little_spring", lambda: (.06, 15.))
    monkeypatch.delenv("DEXGYM_SPRING_TABLE", raising=False)
    old = domain.apply_hand_gaps(model, layout)
    monkeypatch.setenv("DEXGYM_SPRING_TABLE", str(TABLE))
    new, table = domain.apply_hand_gaps(model, layout), json.loads(TABLE.read_text())
    mine = np.r_[0:40:4, 17, 37]
    rest = np.setdiff1d(np.arange(40), mine)
    assert np.allclose(new.jnt_stiffness[mine], old.jnt_stiffness[mine]) and np.allclose(new.qpos_spring[mine], old.qpos_spring[mine])
    assert np.allclose(old.jnt_stiffness[rest], 0.) and np.allclose(new.jnt_stiffness[rest], (np.array(table["slope"]) * (1 + np.arange(40) % 3))[rest])
    assert np.allclose(new.qpos_spring[rest], np.radians(table["rest_deg"])[rest]) and new.jnt_stiffness[1] > 0 and new.jnt_stiffness[21] > 0
