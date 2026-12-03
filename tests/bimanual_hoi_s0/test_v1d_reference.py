import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexgym.tasks.direct.bimanual_hoi_s0.reference.loader import REFERENCE_PATH, Reference, world_twist
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import HORIZONS, geometry_candidates, layout_joint_names, qualify_rsi


def test_frozen_trajectory_and_explicit_model_order():
    reference = Reference.load()
    assert (reference.num_states, reference.control_intervals, reference.duration_s) == (1233, 1232, 24.64)
    reverse_order = reference.joint_names[::-1]
    reordered = Reference.load(model_joint_names=reverse_order)
    assert reordered.joint_names == reverse_order
    np.testing.assert_array_equal(reordered.q_ref, reference.q_ref[:, ::-1])
    np.testing.assert_array_equal(reordered.qd_ref, reference.qd_ref[:, ::-1])
    np.testing.assert_array_equal(reordered.object_pose_ref, reference.object_pose_ref)
    assert reference.archived_qd_max_error < 1e-12
    assert max(reference.archived_twist_max_error) < 1e-12
    assert np.all(reference.contact_valid <= reference.contact_mask)
    assert not reference.q_ref.flags.writeable
    with pytest.raises(ValueError, match="WRITEABLE"):
        reference.q_ref.setflags(write=True)
    with pytest.raises(ValueError, match="bijection"):
        Reference.load(model_joint_names=reference.joint_names[:-1] + (reference.joint_names[0],))


def test_reference_hash_rejects_even_a_valid_npz_repack(tmp_path):
    candidate = tmp_path / "candidate.npz"
    with np.load(REFERENCE_PATH, allow_pickle=False) as source:
        np.savez(candidate, **dict(source))
    with pytest.raises(ValueError, match="SHA256"):
        Reference.load(candidate)


def test_world_twist_nonuniform_clock_and_world_rotation_axis():
    time = np.array([0.0, .01, .03, .075])
    initial = Rotation.from_euler("y", 90.0, degrees=True)
    spin = Rotation.from_rotvec(time[:, None] * [0., 0., 2.])
    pos = time[:, None] * [1., -2., 3.]
    poses = np.concatenate((pos, (spin * initial).as_quat()), axis=-1)
    poses[-1, 3:] *= -1
    twist = world_twist(poses, time)
    np.testing.assert_allclose(twist, np.tile([1., -2., 3., 0., 0., 2.], (len(time), 1)), atol=1e-12, rtol=0.)
    np.testing.assert_allclose(world_twist(np.stack((poses, poses), axis=1), time),
                               np.stack((twist, twist), axis=1), atol=1e-12, rtol=0.)


def test_actual_asset_geometry_and_frame_zero_native_reset_and_replay():
    from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
    from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics
    from dexgym.tasks.direct.bimanual_hoi_s0.reference.replay import zero_residual_replay

    asset = load_object_asset("remote_control-a40d7079b9ab")
    physics = NativePhysics(asset.load_model())
    reference = Reference.load(model_joint_names=layout_joint_names(physics.layout))
    geometry = geometry_candidates(reference, physics.layout)
    np.testing.assert_array_equal(np.flatnonzero(~geometry.mask), [248, 513, 1018])
    assert [len(geometry.eligible_starts(h)) for h in HORIZONS] == [1180, 1080, 831, 1]
    qualified = qualify_rsi(reference, physics, frames=(0, 1, 248))
    np.testing.assert_array_equal(qualified.eligible_starts(50), [0, 1])
    assert qualified.rows[0]["physical_probe_attempted"]
    assert qualified.rows[0]["first_cycle_s"] == pytest.approx(.02)
    assert not qualified.rows[248]["physical_probe_attempted"]
    initial = reference.initial_state(0)
    assert np.linalg.norm(initial.object_twist) > .1
    replay = zero_residual_replay(physics, reference, start=0, horizon=3)
    assert replay.report["status"] == "EXECUTED"
    assert replay.report["completed_control_intervals"] == 3
    assert replay.report["solver_object_witness"]["completed_audited_solves"] == 30
    assert replay.report["physics_substeps"] == 30
    np.testing.assert_array_equal(replay.trace["physics_substeps"], [0, 10, 10, 10])
    np.testing.assert_array_equal(replay.trace["episode_physics_substeps"], [0, 10, 20, 30])
    assert replay.report["mid_episode_resets"] == 0
    np.testing.assert_array_equal(replay.trace["frame_index"], np.arange(4))
    np.testing.assert_allclose(replay.trace["time_s"], [.0, .02, .04, .06], rtol=0., atol=1e-12)
    np.testing.assert_allclose(replay.trace["object_twist"][0], initial.object_twist, rtol=0., atol=1e-10)
    assert not np.allclose(replay.trace["object_pose"][1:], reference.object_pose_ref[1:4], atol=1e-6, rtol=0.)
