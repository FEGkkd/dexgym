"""Test free-joint dynamics against mj_step, including nonzero COM and nonprincipal body axes."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed.oracle import evaluate_oracle, oracle_record
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed.rigid_body_dynamics import (
    RigidBodyDynamics, RigidBodySpec,
)


def _model(offset=False):
    com,axes,damping = ("0.009 -0.004 0.006", ".92387953 0 .38268343 0", ".000014") if offset else ("0 0 0", "1 0 0 0", "0")
    return mujoco.MjModel.from_xml_string(f"""<mujoco><compiler alignfree="false"/>
    <option integrator="implicitfast" timestep=".002"/><worldbody><body name="cube1">
    <joint name="obj" type="free" damping="{damping}"/>
    <inertial mass=".06973" pos="{com}" quat="{axes}" diaginertia=".0000726354 .0000726354 .0000290542"/>
    <geom type="box" size=".025 .025 .05"/></body></worldbody></mujoco>""")


def _observation(data):
    q = data.qpos.copy()
    r = Rotation.from_quat(q[[4,5,6,3]])
    pose = np.r_[q[:3], r.as_quat()]
    twist = np.r_[data.qvel[:3], r.apply(data.qvel[3:])]
    return pose,twist,np.r_[q[:3],r.as_matrix().flatten(),twist]


@pytest.mark.parametrize("offset", [False,True])
def test_oracle_matches_real_native_freejoint_and_wrench_gradients(offset):
    m=_model(offset); d=mujoco.MjData(m)
    d.qpos[3:]=[.5,.5,.5,.5]
    d.qvel[:]=[.2,-.7,.3,10.,11.,-12.]
    mujoco.mj_forward(m,d)
    dynamics=RigidBodyDynamics(RigidBodySpec.from_model(m))
    start=torch.from_numpy(_observation(d)[2]);ones=torch.tensor([3.,-2.,.7,.015,-.009,.003],dtype=torch.float64)
    controls=torch.stack((ones,torch.zeros_like(ones)))[None].repeat(5,1,1).requires_grad_()
    gravity=torch.tensor(m.opt.gravity.copy())
    predicted=dynamics(start,controls,gravity)
    for _ in range(10):
        d.xfrc_applied[1]=ones.numpy()
        mujoco.mj_step(m,d)
    truth=torch.from_numpy(_observation(d)[2])
    torch.testing.assert_close(predicted,truth,rtol=2e-8,atol=2e-9)
    assert torch.autograd.gradcheck(lambda wrench:dynamics(start,wrench,gravity)[[0,3,15,16]],(controls,),
                                    eps=1.e-6,atol=1.e-6,rtol=2.e-4,fast_mode=True)
    assert torch.allclose(dynamics(start,controls.reshape(1,5,2,6).mean(1),gravity),predicted,atol=2e-12)


def _rows():
    m=_model();d=mujoco.MjData(m);d.qvel[3:]=[3.,-2.,4.];mujoco.mj_forward(m,d)
    rows=[];g=torch.tensor(m.opt.gravity.copy()).reshape(1,3)
    for t in range(9):
        raw={key:[] for key in ("object_pose_before","object_pose_after","object_twist_before","object_twist_after","time_before_s","hand_wrench_world")}
        for j in range(10):
            p,v,_=_observation(d)
            raw["time_before_s"].append(d.time); raw["object_pose_before"].append(p); raw["object_twist_before"].append(v)
            force=np.array([.8,.03,.7,.001,0.,.005]) if (t+j)%4==0 else np.zeros(6)
            d.xfrc_applied[1]=force
            raw["hand_wrench_world"].append(np.stack((force,np.zeros(6))))
            mujoco.mj_step(m,d)
            p,v,_=_observation(d);raw["object_pose_after"].append(p); raw["object_twist_after"].append(v)
        raw={key:torch.from_numpy(np.array(value)).unsqueeze(0) for key,value in raw.items()}
        raw.update(other_wrench_world=torch.zeros(1,10,6,dtype=torch.float64),
                   dt_s=torch.full((1,10),.002,dtype=torch.float64),valid=torch.ones(1,10,dtype=torch.bool),
                   physical_valid=torch.ones(1,10,dtype=torch.bool))
        rows.append(oracle_record(SimpleNamespace(**raw),g,torch.tensor([49]),torch.tensor([t])))
    return RigidBodyDynamics(RigidBodySpec.from_model(m)),rows


def test_recursive_oracle_real_solver_boundaries_episode_and_label_coverage():
    dyn,rows=_rows()
    out=evaluate_oracle(dyn,rows)
    assert out["numeric_gate"] and out["status"]=="BLOCKED" and "right_push" in out["missing_modes"]
    res=out["resolutions"]["10"]["horizons"]
    assert [res[str(k)]["windows"] for k in (1,2,4,8)]==[9,8,6,2]
    assert res["8"]["errors"]["position_mm"]["p95"]<1e-8
    assert res["8"]["errors"]["rotation_deg"]["p95"]<1e-7
    assert out["substep_momentum_closure"]["discrete_angular_momentum_error_nms"]["max"]<1e-10
    # Wrong unmeasured synthetic rows cannot be stitched into a multi-control trajectory.
    for row in rows[4:]:
        row["episode_id"] = torch.tensor([51])
    assert evaluate_oracle(dyn,rows)["resolutions"]["10"]["horizons"]["8"]["windows"]==0
    rows[1]["step_id"] = rows[0]["step_id"]
    with pytest.raises(ValueError,match="Duplicate"):
        evaluate_oracle(dyn,rows)


def test_integrator_zero_world_quaternion_tangent_and_force_sign():
    dyn=RigidBodyDynamics(RigidBodySpec.from_model(_model()))
    state=torch.tensor([0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,0.,0.,0.])
    wrench=torch.zeros(1,2,6,requires_grad=True);g=torch.zeros(3)
    pred=dyn(state,wrench,g)
    grad=torch.autograd.grad(pred[15]+pred[12],wrench)[0]
    assert grad.isfinite().all() and (grad[:,:,0]>0).all() and (grad[:,:,3]>0).all()
    assert torch.equal(pred,state)


def test_grouped_force_preserves_fine_clock_and_autocast_state_precision():
    dynamics = RigidBodyDynamics(RigidBodySpec.from_model(_model()))
    x = torch.zeros(3, 134)
    x[:, 119:128] = torch.eye(3).flatten()
    wrench = torch.zeros(3, 2, 2, 6)
    wrench[:, 0, 0, 0] = 0.7
    fine = wrench.repeat_interleave(5, dim=1)
    gravity = torch.tensor([[0.,0.,-9.81]]).expand(3,-1)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        x2 = dynamics(x, wrench, gravity)
        p2 = dynamics.momenta(x2)
    assert x2.dtype == p2.dtype == torch.float32
    torch.testing.assert_close(x2, dynamics(x, fine, gravity), rtol=2e-6, atol=1e-8)
    assert (x2[..., 0] > 0).all()
