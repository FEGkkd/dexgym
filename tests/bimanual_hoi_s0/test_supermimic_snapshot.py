from pathlib import Path

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import load_cube1_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physical_snapshot import (
    capture_snapshot, compare_snapshots, restore_snapshot, smoke_snapshot_branching, snapshot_payload,
)


LIBRARY = Path(__file__).resolve().parents[2] / "data/hoi/processed/cube1_1085186d_000165_000543"


@pytest.fixture(scope="module")
def cube1():
    model = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(LIBRARY, model)
    return model, reference, shared_starts(LIBRARY / "rsi_qualification.json", reference)


def test_snapshot_indexed_restore_proves_visible_memory_solver_and_untouched_lane(cube1):
    env = make_physical_env(*cube1, num_envs=3, device="cpu")
    env.reset(frames=[0, 118, 0])
    action = torch.zeros(3, 52)
    env.step(action, auto_reset=False)
    source = capture_snapshot(env, [0], include_contacts=True)
    history = env.history
    previous_command = history.previous_command.finger_q.clone()
    untouched = capture_snapshot(env, [2])

    restore_snapshot(env, source, [1], source_rows=[0])
    target = capture_snapshot(env, [1])
    assert compare_snapshots(source, target).exact.tolist() == [True]
    assert compare_snapshots(untouched, capture_snapshot(env, [2])).exact.tolist() == [True]
    torch.testing.assert_close(history.previous_command.finger_q, previous_command, rtol=0, atol=0)
    payload = snapshot_payload(source)
    assert payload["fields"]["observation"].shape == (1, 757)
    assert len(payload["contact_evidence"]["substeps"]) == 10
    assert payload["fields"]["physics.time"].item() == pytest.approx(.02)

    env.batch.physics.data[1].qacc_warmstart[0] += 1
    mismatched = compare_snapshots(source, capture_snapshot(env, [1]))
    assert not mismatched.exact.item()
    assert not mismatched.fields["physics.qacc_warmstart"].item()
    assert mismatched.fields["observation"].item()


def test_native_snapshot_same_lane_and_cross_lane_physical_repeat(cube1):
    env = make_physical_env(*cube1, num_envs=3, device="cpu")
    env.reset(frames=[0, 0, 118])
    action = torch.zeros(8, 52)
    env.step(action[0].expand(3, -1), auto_reset=False)
    start = capture_snapshot(env)
    report = smoke_snapshot_branching(env, action, source=0, destinations=[1])

    for batch in (report["same_lane"], report["cross_lane"]):
        assert batch["exact_start"] == [True]
        assert all(batch["untouched_lanes_exact"])
        assert batch["complete_without_terminal"] == [True]
        assert batch["cost"]["solver_substeps"] == 240
        assert set(batch["horizons"]) == {"1", "4", "8"}
        for horizon in batch["horizons"].values():
            assert horizon["exact"] == [True]
            assert horizon["contact_regions_equal"] == [True]
    assert compare_snapshots(start, capture_snapshot(env)).exact.all()

    with pytest.raises(ValueError, match="duplicate"):
        restore_snapshot(env, start, [0, 0], source_rows=[0, 1])
    assert compare_snapshots(start, capture_snapshot(env)).exact.all()
