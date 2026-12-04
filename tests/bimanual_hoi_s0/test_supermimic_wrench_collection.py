from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import load_model
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import NativeBatch, WarpBatch, world_pose
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed.wrench_collection import (
    SubstepWrenchCollector, _sum_object_wrenches,
)


def test_device_reduction_audits_sign_frame_com_direct_torque_and_invalid_rows():
    wp.init()

    def array(data, dtype):
        return wp.array(np.asarray(data), dtype=dtype, device="cpu")

    frame = [[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]]
    local = [2., 3., 4., 5., 6., 7.]
    result = torch.zeros(2, 120)
    invalid = torch.zeros(2, dtype=torch.int32)
    wp.launch(
        _sum_object_wrenches, dim=6, device="cpu",
        inputs=[array([5], wp.int32), array([0, 0, 0, 0, 1, 0], wp.int32),
                array([(1, 0), (0, 2), (3, 0), (1, 0), (1, 0), (1, 0)], wp.vec2i),
                array([[0., 2., 1.]] * 6, wp.vec3), array([frame] * 6, wp.mat33),
                array([0.] * 6, wp.float32), array([[0], [0], [0], [-1], [0], [0]], wp.int32),
                array([local] * 4 + [[float("nan"), *local[1:]], local], wp.spatial_vector),
                array([[[0., 0., 1.]], [[0., 0., 1.]]], wp.vec3),
                array([[[0.] * 6, [0., 0., 0., 1., 0., 0.], [0., 0., 0., 0., 0., 2.], [0.] * 6]] * 2,
                      wp.spatial_vector), array([[[0., 0., 1.]] * 4] * 2, wp.vec3), 0,
                array([True, False, False, False], wp.bool), array([0, 1, 2, 3], wp.int32),
                array([0, 1, 2, 3], wp.int32), array([-1, 0, 1, -1], wp.int32),
                array([-1, 0, 4, -1], wp.int32), .0005],
        outputs=[wp.from_torch(result), wp.from_torch(invalid)],
    )
    expected = torch.tensor([3., 2., -4., -2., 5., -13.])
    torch.testing.assert_close(result[0, :6], expected, rtol=0., atol=0.)
    torch.testing.assert_close(result[0, 6:12], -expected, rtol=0., atol=0.)
    torch.testing.assert_close(result[0, 12:18], expected, rtol=0., atol=0.)
    torch.testing.assert_close(result[0, 18:90].reshape(2, 6, 6)[1, 4], -expected, rtol=0., atol=0.)
    torch.testing.assert_close(result[0, 102:108].reshape(2, 3)[0], torch.tensor([6., 5., -7.]), rtol=0., atol=0.)
    assert result[0, 108:].reshape(2, 6)[0, 0] == 1
    assert result[0, 108:].reshape(2, 6)[1, 4] == 2
    assert invalid.tolist() == [0, 1]
    assert result[1].count_nonzero() == 0


def _reset_fixture(batch, height):
    device = batch.device
    cast = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
    qpos0 = batch.model.qpos0
    q = cast(qpos0[batch.layout.finger_qpos])[None]
    wrist = world_pose(cast(qpos0[batch.layout.wrist_qpos]))[None]
    wrist[0, :, :3] = cast([[-.8, 0., .5], [.8, 0., .5]])
    pose = cast([[0., 0., height, 0., 0., 0., 1.]])
    with batch.stream():
        batch.reset(torch.ones(1, dtype=torch.bool, device=device), q, torch.zeros_like(q), wrist,
                    cast([[[0.] * 6] * 2]), pose, cast([[0.] * 6]))
    return Command(q, wrist)


@pytest.mark.parametrize("backend", ["native", "warp"])
def test_free_flight_collector_reads_every_substep_without_changing_execution(backend):
    if backend == "warp" and not torch.cuda.is_available():
        pytest.skip("Warp execution requires CUDA")
    model = load_model()
    batch = NativeBatch(model, 1) if backend == "native" else WarpBatch(model, 1, "cuda:0")
    collector = SubstepWrenchCollector(SimpleNamespace(device=batch.device, batch=batch))
    command = _reset_fixture(batch, height=.5)
    with batch.stream():
        batch.step(command)
        expected = batch.state().object_pose
    command = _reset_fixture(batch, height=.5)
    with collector.capture(), batch.stream():
        batch.step(command)
        solved = batch.state().object_pose
    record = collector.result()
    torch.testing.assert_close(expected, solved, rtol=0., atol=0.)
    torch.testing.assert_close(record.object_pose_before[:, 1:], record.object_pose_after[:, :-1], rtol=0., atol=0.)
    torch.testing.assert_close(record.object_twist_before[:, 1:], record.object_twist_after[:, :-1], rtol=0., atol=0.)
    torch.testing.assert_close(record.object_pose_after[:, -1].float(), solved, rtol=0., atol=1e-7)
    assert record.hand_wrench_world.shape == (1, 10, 2, 6)
    assert record.valid.all() and record.physical_valid.all() and not record.contact_mode.any()
    assert not record.hand_wrench_world.any() and not record.other_wrench_world.any()
    torch.testing.assert_close(record.dt_s.sum(), record.dt_s.new_tensor(.02))

    with collector.capture():
        pass
    assert not collector.result().valid.any()
    assert record.valid.all()  # A later context must not zero the recorded evidence.


def test_native_support_is_other_force_instead_of_hand_and_mean_is_not_last():
    batch = NativeBatch(load_model(ground=True), 1)
    collector = SubstepWrenchCollector(SimpleNamespace(device=batch.device, batch=batch), debug_worlds=(0,))
    command = _reset_fixture(batch, height=.045)
    with collector.capture(), batch.stream():
        batch.step(command)
    sample = collector.result()
    assert sample.valid.all() and not sample.hand_wrench_world.any() and not sample.contact_mode.any()
    assert not sample.region_wrench_world.any()
    assert len(sample.debug_contacts) == 10 and len(sample.debug_contacts[0]) > 0
    assert sample.other_wrench_world[0, 0, 2] > 0
    vertical = sample.other_wrench_world[0, :, 2]
    assert abs(float(vertical.mean() - vertical[-1])) > 1e-4
    for time_index in range(10):
        debug_sum = sum((c["force_on_object_world_n"] for c in sample.debug_contacts[time_index]), np.zeros(3))
        torch.testing.assert_close(sample.other_wrench_world[0, time_index, :3], torch.from_numpy(debug_sum),
                                   rtol=0., atol=1e-10)
