from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_tracking import make_env
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import StateCodec
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.exploration import StructuredExplorer, pulse_templates
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.replay import CubeReplay, PhysicalReplayEnv


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "data/hoi/processed/cube1_1085186d_000165_000543"


def step_fixture(buffer, tick, *, episode=0, done=False, valid=True):
    batch = buffer.num_envs
    command = torch.zeros(batch, 64)
    end = torch.full((batch,), done)
    valid = torch.full_like(end, valid)
    lane = torch.arange(batch)
    buffer.physics.transition = dict(
        u=command, c=command,
        replay_fields=dict(episode_id=episode * batch + lane, safety_failure=end.clone()),
    )
    buffer.add(dict(
        x=torch.full((batch, 1), tick, dtype=torch.float32), c=command, u=command,
        obs=torch.ones(batch, 2), valid=valid, full_step=valid,
        done=end, terminated=end, imagination_valid=valid,
    ))


def test_replay_splits_episode_boundaries_and_resume(tmp_path):
    physics = SimpleNamespace(num_envs=5, device=torch.device("cpu"))
    buffer = CubeReplay(6, physics, reserve_steps=2)
    for tick in range(9):
        step_fixture(buffer, tick, episode=int(tick >= 2), done=tick == 1)
    chron = buffer.chronological()
    torch.testing.assert_close(buffer.ticks[chron], torch.tensor([0, 1, 5, 6, 7, 8]))
    for split, lanes in (("train", {0, 1, 2}), ("development", {3}), ("qualification", {4})):
        w = buffer.sample(64, window=2, split=split)
        assert set(w["env"].tolist()) <= lanes
        assert torch.all(w["x"].diff(dim=1) == 1.)
        assert torch.all(w["episode_id"].diff(dim=1) == 0)
        assert torch.all(w["mask"] == 1)
    path = tmp_path / "replay.pt"
    identity = {"reference": "fixture-v1"}
    buffer.save(path, identity=identity)
    loaded = CubeReplay.load(path, physics, identity=identity)
    step_fixture(loaded, 9, episode=1)
    # A resumed trajectory can reuse numeric episode IDs but may never
    # share a prediction window with the preceding collection generation.
    w = loaded.sample(256, window=2)
    assert w["x"].max() <= 8
    assert torch.all(w["x"].diff(dim=1) == 1.)


def test_structured_pulses_and_teacher_action_do_not_hide_saturation():
    directions = pulse_templates()
    torch.testing.assert_close(directions[:52], torch.eye(52))
    assert (directions[52:, :40].abs().sum(-1) >= 2).any()
    assert ((directions[:, 40:46].abs().sum(-1) > 0) &
            (directions[:, 46:].abs().sum(-1) > 0)).any()
    actor = torch.full((16, 52), 2.)
    episode = torch.arange(16)
    teacher = StructuredExplorer(len(episode), "cpu", proportions=(1, 0, 0, 0))
    torch.testing.assert_close(teacher(actor, episode), actor)
    pulse = StructuredExplorer(len(episode), "cpu", proportions=(0, 0, 1, 0))
    previous = pulse(actor, episode)
    state = pulse.state_dict()
    current = pulse(actor, episode)
    still_active = state["remaining"] > 0
    torch.testing.assert_close(current[still_active], previous[still_active])
    assert bool((current != 0).any()) and float(current.abs().max()) <= .550001
    pulse.load_state_dict(state)
    torch.testing.assert_close(pulse(actor, episode), current)


def test_native_replay_keeps_physical_terminal_before_reset():
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, _ = load_cube1_reference(LIBRARY, model)
    env = make_env(model, reference, np.array([0]), 3, 1., device="cpu")
    env.set_curriculum(1, 1.)
    wrapper = PhysicalReplayEnv(env)
    wrapper.reset()
    episode = wrapper.episode_id
    cursor = env.progress.cursor.clone()
    next_policy, _, ended, timed_out, info = wrapper.step(torch.zeros(3, 52))
    assert (timed_out & ~ended).all()
    cap = wrapper.transition
    replay = cap["replay_fields"]
    torch.testing.assert_close(replay["episode_id"], episode)
    torch.testing.assert_close(replay["next_reference_cursor"], cursor + 1)
    torch.testing.assert_close(replay["physical_substeps"], torch.full((3,), 10))
    torch.testing.assert_close(cap["c"], cap["u"], atol=1e-6, rtol=1e-6)
    assert cap["full_step"].all() and cap["valid"].all()
    assert not torch.allclose(cap["x1"], StateCodec.encode(env._state))
    assert not torch.allclose(info["terminal_observation"], next_policy["policy"])
    new_episode = wrapper.episode_id
    wrapper.reset(torch.arange(3))
    torch.testing.assert_close(wrapper.episode_id, new_episode)
