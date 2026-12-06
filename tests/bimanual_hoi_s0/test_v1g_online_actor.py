"""Regression checks for one shared V1-G actor and exact-run checkpoint boundaries."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from dexgym.algorithms.supermimic.dex_reference.common import RunningNorm
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import OBSERVATION_DIM, without_surface_geometry
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import (
    V1G_ACTOR_ARCHITECTURE, OnlineActor, V1GActor, load_v1g_actor, v1g_actor_metadata,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import load_checkpoint
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import TASK_VERSION


def _identity():
    identity = dict(
        run_id="smoke-original",
        task_version=TASK_VERSION,
        actor_architecture=V1G_ACTOR_ARCHITECTURE,
        physical={"training_gravity": 1., "reference_control_intervals": 1232},
        reward={"position_m": .05},
        reset={"first_frame_fraction": .25, "uniform_rsi_fraction": .5, "adaptive_rsi_fraction": .25},
        collection_exploration={"nominal_normalized_std": .1},
        training_smoke=True,
    )
    identity["task_fingerprint"] = v1g_actor_metadata(identity, 0)["task_fingerprint"]
    return identity


def test_actor_has_one_745d_mlp_and_normalizer_for_a_mixed_batch():
    actor = V1GActor()
    assert isinstance(actor.norm, RunningNorm)
    assert list(actor.modules()).count(actor.norm) == 1
    assert [type(layer) for layer in actor.net] == [nn.Linear, nn.ELU, nn.Linear, nn.ELU, nn.Linear, nn.ELU, nn.Linear]
    assert [(layer.in_features, layer.out_features) for layer in actor.net if isinstance(layer, nn.Linear)] == [
        (745, 1024), (1024, 512), (512, 256), (256, 52),
    ]
    assert sum(parameter.numel() for parameter in actor.parameters()) == 1_433_396
    observation = torch.randn(6, OBSERVATION_DIM)
    without_surface = without_surface_geometry(observation)
    actor.norm.update_masked(without_surface, torch.tensor([True, False, True, True, True, True]))
    assert actor.norm.count == 5
    expected = torch.tanh(actor.net(actor.norm(without_surface)))
    torch.testing.assert_close(actor.simulation_action(observation), expected)
    assert actor.norm.count == 5


def test_actor_only_checkpoint_round_trip_rejects_legacy_width_and_tampered_identity(tmp_path):
    actor = V1GActor()
    observation = torch.randn(4, OBSERVATION_DIM)
    actor.norm.update_masked(without_surface_geometry(observation), torch.ones(4, dtype=torch.bool))
    path = tmp_path / "checkpoint_00001.actor.pt"
    bundle = {"metadata": v1g_actor_metadata(_identity(), 1), "actor_state_dict": actor.state_dict()}
    torch.save(bundle, path)
    restored, metadata = load_v1g_actor(path)
    assert metadata == bundle["metadata"]
    assert restored.norm.count == 4
    torch.testing.assert_close(restored.simulation_action(observation), actor.simulation_action(observation))

    wrong_metadata = deepcopy(bundle["metadata"])
    wrong_metadata["training_smoke"] = False
    torch.save(bundle | {"metadata": wrong_metadata}, path)
    with pytest.raises(ValueError, match="task fingerprint"):
        load_v1g_actor(path)

    legacy_actor = OnlineActor(745)
    torch.save(bundle | {"actor_state_dict": legacy_actor.state_dict()}, path)
    with pytest.raises(ValueError, match="actor tensor"):
        load_v1g_actor(path)


def test_exact_resume_rejects_other_run_before_loading_replay(tmp_path):
    path = tmp_path / "checkpoint_00001.pt"
    identity = _identity()
    torch.save(dict(schema=1, identity=identity, task_version=TASK_VERSION, reward_config=identity["reward"]), path)
    for patch in ({"run_id": "other"}, {"task_fingerprint": "revised"}, {"actor_architecture": "legacy"}):
        with pytest.raises(ValueError, match="same run, actor architecture and task fingerprint"):
            load_checkpoint(tmp_path, path, identity | patch, "cpu", exact_run=True)

    outside = tmp_path / "other"
    outside.mkdir()
    with pytest.raises(ValueError, match="original output directory"):
        load_checkpoint(outside, path, identity, "cpu", exact_run=True)
