import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_model
from dexgym.tasks.direct.bimanual_hoi_s0.physics import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import (
    PHYSICS_DT,
    SUBSTEPS,
    WristTrajectory,
    normalise_pose,
    twist_from_mujoco,
    twist_to_mujoco,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)


def test_pose_and_twist_conversions_with_nonidentity_wrist():
    pose = np.array([[0.09, -0.15, 1.12, 0.5, -0.5, 0.5, 0.5]])
    local_twist = np.array([[0.2, 0, -0.1, 2, 0, 0]])
    assert np.array_equal(xyzw_to_wxyz(pose), [[0.09, -0.15, 1.12, 0.5, 0.5, -0.5, 0.5]])
    assert np.array_equal(wxyz_to_xyzw(xyzw_to_wxyz(pose)), pose)
    world = twist_from_mujoco(pose, local_twist)
    assert np.allclose(world, [[0.2, 0, -0.1, 0, 0, 2]])
    assert np.allclose(twist_to_mujoco(pose, world), local_twist)
    with pytest.raises(ValueError, match="nonzero quaternion"):
        normalise_pose(np.zeros(7))


def test_short_arc_and_qvel_reproduce_mujoco_free_joint_substep():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="sphere" size="0.02"/>'
        '</body></worldbody></mujoco>',
    )
    origin = Rotation.from_euler("x", 60, degrees=True)
    start = np.concatenate(([0, 0, 1], origin.as_quat()))[None]
    stop = np.concatenate(([0.02, -0.01, 1], -(origin * Rotation.from_euler("y", 15, degrees=True)).as_quat()))[None]
    plan = WristTrajectory.between(start, stop)
    assert len(plan.pose) == SUBSTEPS + 1
    assert np.allclose(plan.world_twist[0, :3], [1, -0.5, 0])
    assert np.isclose(np.linalg.norm(plan.qvel[0, 3:]) * PHYSICS_DT * SUBSTEPS, np.deg2rad(15))
    for step in range(SUBSTEPS):
        qpos = plan.qpos[step, 0].copy()
        mujoco.mj_integratePos(model, qpos, plan.qvel[0], PHYSICS_DT)
        assert np.allclose(qpos, plan.qpos[step + 1, 0], atol=1e-12)


def test_antipodal_same_orientation_has_no_motion():
    pose = np.array([[0, 0, 1, 0, 0, 1, 0]], dtype=float)
    target = pose.copy()
    target[:, 3:] *= -1
    plan = WristTrajectory.between(pose, target)
    assert np.allclose(plan.qvel, 0)
    assert np.allclose(plan.pose, np.broadcast_to(pose, plan.pose.shape))


def test_layout_rejects_two_same_side_sdk_channels_swapped():
    model = load_model()
    thumb = model.actuator("l_THJ0").id
    index = model.actuator("l_FFJ0").id
    model.actuator_trnid[[thumb, index], 0] = model.actuator_trnid[[index, thumb], 0]
    with pytest.raises(ValueError, match="corresponding distinct named finger hinge"):
        Layout(model)
