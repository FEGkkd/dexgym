"""Evidence-backed physical feasibility audit for canonical hand-object references."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import hashlib

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..assets import REMOTE_CONTROL_ASSET_ID, load_object_asset, load_remote_control_asset
from ..physics.contract import Layout, xyzw_to_wxyz
from ..physics.native import NativePhysics
from ..sim_batch import ObjectSurface
from ..supermimic.online_training import write_json
from .cube1 import load_cube1_reference
from .loader import Reference, _read, _rotation_checks, world_twist
from .replay import zero_residual_replay
from .rsi import layout_joint_names

REMOTE_WALLS = ((129,129),(163,163),(316,343),(528,553),(574,592),(622,692),
                (729,729),(795,795),(855,868),(988,992),(1080,1080))
# The hard shell's own 1g zero-residual sweep adds two failure onsets the 165-part scene did not have.
SHELL_EXTRA_WALLS = ((224,224),(477,477))
NEAR = .002
FAST_ANGULAR = 2.
FAST_LINEAR = .2


def read_reference(path, library):
    if library:
        asset = load_object_asset("cube1")
        model = asset.load_model()
        loaded = load_cube1_reference(path, model)
        if isinstance(loaded, tuple):
            reference = loaded[0]
        else:
            reference = loaded
        return asset, model, reference
    with np.load(path, allow_pickle=False) as archive:
        asset_id = str(archive["object_asset_id"])
        # A Remote Controller reference is audited on the selected collision model (DEXGYM_REMOTE_COLLISION).
        asset = (load_remote_control_asset(asset_id) if asset_id == REMOTE_CONTROL_ASSET_ID
                 else load_object_asset(asset_id))
        model = asset.load_model()
        layout = Layout(model, asset)
        order = layout_joint_names(layout)
        n = len(archive["timestamps"])
        timestamps = _read(archive,"timestamps",(n,),"f")
        if n < 2 or not np.allclose(np.diff(timestamps),.02,atol=1e-8,rtol=0):
            raise ValueError("Audit input requires a 50 Hz trajectory")
        names = tuple(_read(archive,"joint_names",(40,),"U"))
        if len(set(names)) != 40 or set(names) != set(order) or tuple(archive["hand_order"]) != ("left","right"):
            raise ValueError("Expected canonical left/right hand order and a joint-name bijection")
        columns = [names.index(name) for name in order]
        q = _read(archive,"q_ref",(n,40),"f")[:,columns]
        qd = _read(archive,"qd_ref",(n,40),"f")[:,columns]
        wrist = _read(archive,"wrist_pose_ref",(n,2,7),"f")
        obj = _read(archive,"object_pose_ref",(n,7),"f")
        for name,value in (("wrist",wrist),("object",obj)):
            _rotation_checks(value,name)
        human = _read(archive,"hand_points_human",(n,2,21,3),"f") if "hand_points_human" in archive else None
        ref = Reference(path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        object_asset_id=asset.tracks_reference_asset_id, reference_stage=str(archive["reference_stage"])
                        if "reference_stage" in archive else "canonical-audit-input",
                        joint_names=order, source_joint_names=names, hand_order=("left","right"),
                        hand_point_names=tuple(_read(archive,"hand_point_names",(21,),"U")),
                        q_ref=q,qd_ref=qd,wrist_pose_ref=wrist,object_pose_ref=obj,
                        wrist_twist_ref=world_twist(wrist,timestamps),object_twist_ref=world_twist(obj,timestamps),
                        hand_points_ref=_read(archive,"hand_points_ref",(n,2,21,3),"f"),hand_points_human=human,
                        contact_mask=None,contact_valid=None,
                        native_geometry_peak_depth_m=np.zeros((n,3)),timestamps=timestamps,
                        frame_ids=_read(archive,"frame_ids",(n,),"iu") if "frame_ids" in archive else np.arange(n),
                        actual_mesh_peak_depth_m=None,object_to_hand_peak_depth_m=None,
                        geometry_valid_mask=np.ones(n,dtype=bool),archived_twist_max_error=None,
                        archived_qd_max_error=None,fps=50.)
    return asset, model, ref


def robot_geometry(model, layout, reference):
    """Exact MuJoCo shape queries within 2 mm, using a sphere lower bound only to skip pairs."""
    side = layout.hand_side
    region = layout.hand_region
    body = model.geom_bodyid
    hand = np.flatnonzero((side >= 0) & (region >= 0))
    obj = np.array(sorted(layout.object_geom_ids),dtype=int)
    a,b = (value.ravel() for value in np.meshgrid(hand,obj,indexing="ij"))
    contype, conaffinity = model.geom_contype, model.geom_conaffinity
    collidable = ((contype[a] & conaffinity[b]) != 0) | ((contype[b] & conaffinity[a]) != 0)
    a,b = a[collidable],b[collidable]
    bound = model.geom_rbound[a] + model.geom_rbound[b] + NEAR
    n = reference.num_states
    near = np.zeros((n,2,6),dtype=bool)
    links = np.zeros((n,2),dtype=int)
    depth = np.zeros(n)
    data = mujoco.MjData(model)
    for index in range(n):
        data.qpos[layout.finger_qpos] = reference.q_ref[index]
        data.qpos[layout.wrist_qpos] = xyzw_to_wxyz(reference.wrist_pose_ref[index])
        data.qpos[layout.object_qpos] = xyzw_to_wxyz(reference.object_pose_ref[index])
        mujoco.mj_forward(model,data)
        delta = data.geom_xpos[a] - data.geom_xpos[b]
        candidates = np.flatnonzero(np.einsum("ij,ij->i",delta,delta) <= bound**2)
        hits = set()
        for pair in candidates:
            distance = mujoco.mj_geomDistance(model,data,int(a[pair]),int(b[pair]),NEAR+1e-7,None)
            if distance <= NEAR:
                hits.add(a[pair])
                depth[index] = max(depth[index],-distance)
        for which in range(2):
            lane = [geom for geom in hits if side[geom] == which]
            near[index,which,region[lane]] = True
            links[index,which] = len(set(body[lane]))
    return near, links, depth


def human_geometry(model, layout, reference):
    if reference.hand_points_human is None:
        return None,None
    obj = reference.object_pose_ref
    axes = Rotation.from_quat(obj[:,3:]).as_matrix()
    local = np.einsum("tij,tski->tskj",axes,reference.hand_points_human - obj[:,None,None,:3])
    with torch.inference_mode():
        # The human touched the real object, buttons included: audit against the visual mesh.
        surface = ObjectSurface(model,layout,"cpu",source="visual")
        distance = surface.signed_distances_local(torch.from_numpy(local)).numpy()
    close = np.abs(distance) <= NEAR
    regions = np.concatenate((close[:,:,1:].reshape(len(close),2,5,4).any(-1),close[:,:,:1]),axis=-1)
    return distance,regions


def physical_sweep(asset, reference, gravity, output):
    model = asset.load_model()
    physics = NativePhysics(model, object_asset=asset)
    model.opt.gravity[:] = (0., 0., -9.81 * gravity)
    starts = list(range(0,min(1001,reference.control_intervals),40))
    report = []
    output.mkdir(parents=True, exist_ok=True)
    for start,horizon in [(0,reference.control_intervals), *[(s,min(200,reference.control_intervals-s)) for s in starts]]:
        case = zero_residual_replay(physics, reference, start=start, horizon=horizon)
        replay = case.report
        np.savez_compressed(output / f"start_{start:04d}_h{horizon:04d}.npz", **case.trace)
        event = replay["first_sustained_rotation_error_index"]
        report.append(dict(start=start,horizon=horizon,solved=replay["completed_control_intervals"],
                           trigger_frame=None if event is None else event + 9, onset_frame=event,
                           status=replay["status"],failure=replay["solver_error"]))
    return report


def wall_evidence(intervals, fast, rcount, hcount, spin, velocity, sweeps):
    output = []
    for start,end in intervals:
        ids = np.arange(start,end+1)
        near_window = np.arange(max(0,start-6),min(len(spin),end+7))
        evidence_ids = near_window[fast[near_window]]
        ids_for_labels = evidence_ids if len(evidence_ids) else near_window
        r = rcount[ids_for_labels] > 0
        h = None if hcount is None else hcount[ids_for_labels] > 0
        nearby = {key: [row["onset_frame"] for row in rows if row["onset_frame"] is not None
                         and start-20 <= row["onset_frame"] <= end+20]
                  for key,rows in sweeps.items()}
        lost = int((h & ~r).sum()) if h is not None else 0
        fast_no_contact = int((~h & ~r & fast[ids_for_labels]).sum()) if h is not None else 0
        grounded = int((h | r).sum()) if h is not None else int(r.sum())
        if h is None:
            label = "unresolved_missing_human_points"
        elif lost and lost > max(fast_no_contact,grounded-lost):
            label = "retarget_lost_contact"
        elif fast_no_contact and fast_no_contact >= max(lost,grounded):
            label = "suspected_object_pose_error"
        elif grounded and nearby["0g"]:
            label = "contact_present_zero_g_tracking_failure"
        else:
            label = "unresolved"
        output.append(dict(start=start,end=end,label=label,rapid_frames=int(len(evidence_ids)),
                           measured_neighborhood=[int(near_window[0]),int(near_window[-1])],
                           robot_contact_frames=int(r.sum()),human_contact_frames=None if h is None else int(h.sum()),
                           human_near_robot_missing_frames=lost,rapid_without_near_points_or_robot_links=fast_no_contact,
                           angular_speed_max_rad_s=float(spin[ids].max()),linear_speed_max_m_s=float(velocity[ids].max()),
                           nearby_first_orientation_onsets=nearby))
    return output


def run(args):
    before = perf_counter()
    asset,model,reference = read_reference(args.reference,args.cube1_library)
    n = reference.num_states
    contact = np.zeros((n,2,6),dtype=bool)
    reference = replace(reference,contact_mask=contact,contact_valid=contact)
    layout = Layout(model,asset)
    robot,links,depth = robot_geometry(model,layout,reference)
    human,near_human = human_geometry(model,layout,reference)
    v = np.linalg.norm(reference.object_twist_ref[:,:3],axis=-1)
    w = np.linalg.norm(reference.object_twist_ref[:,3:],axis=-1)
    rcount = robot.sum((1,2))
    hcount = None if near_human is None else near_human.sum((1,2))
    print("Completed per-frame geometry", flush=True)
    sweeps = {key:physical_sweep(asset,reference,gravity,args.output / "sweeps" / key)
              for key,gravity in (("1g",1.),("0g",0.))}
    fast = (w > FAST_ANGULAR) | (v > FAST_LINEAR)
    if n == 1233 and asset.asset_id.startswith("remote_control"):
        intervals = REMOTE_WALLS
        if asset.reference_asset_id is not None:
            intervals = tuple(sorted(REMOTE_WALLS + SHELL_EXTRA_WALLS))
    else:
        events = {row["onset_frame"] for row in sweeps["1g"] if row["onset_frame"] is not None}
        intervals = [(index,index) for index in sorted(events)]
    evidence = wall_evidence(intervals,fast,rcount,hcount,w,v,sweeps)
    mask = np.zeros(n,dtype=bool)
    for item in evidence:
        if item["label"] in ("retarget_lost_contact","suspected_object_pose_error","contact_present_zero_g_tracking_failure"):
            mask[item["start"]:item["end"]+1] = True
    args.output.mkdir(parents=True,exist_ok=True)
    rows = []
    for i in range(n):
        rows.append(dict(frame=i,linear_speed_m_s=float(v[i]),angular_speed_rad_s=float(w[i]),
                         robot_near_regions=robot[i].sum(-1).tolist(),robot_near_links=links[i].tolist(),
                         human_distance_m=None if human is None else human[i].tolist(),
                         human_near_regions=None if near_human is None else near_human[i].sum(-1).tolist(),
                         robot_hand_object_peak_mm=float(depth[i]*1000)))
    np.savez_compressed(args.output/"infeasible_mask.npz",infeasible_mask=mask,
                        human_near_regions=near_human if near_human is not None else contact,
                        reference_sha256=np.asarray(reference.sha256),asset_id=np.asarray(asset.asset_id))
    report=dict(asset=asset.asset_id,reference_sha256=reference.sha256,controls=n-1,
                evidence_rule="signed 2 mm proximity; human landmark proximity is a proxy, not measured force",
                rapid_thresholds=dict(m_s=FAST_LINEAR,rad_s=FAST_ANGULAR),
                walls=evidence,physical_sweeps=sweeps,masked_frames=np.flatnonzero(mask).tolist(),
                per_frame=rows,elapsed_s=perf_counter()-before)
    write_json(args.output/"reference_wall_audit.json",report)
    if n==1233 and human is not None:
        plot(args.output,reference,w,robot,near_human,human)
    print([(row["start"],row["end"],row["label"]) for row in evidence], flush=True)


def plot(output,reference,spin,robot,near_human,human):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s=slice(108,133)
    x=reference.timestamps[s]
    fig,axes=plt.subplots(3,1,sharex=True,figsize=(8,6),layout="constrained")
    axes[0].plot(x,spin[s])
    axes[0].axhline(FAST_ANGULAR,color="0.5",linestyle="--")
    axes[0].set_ylabel("Spin (rad/s)")
    for hand,color,label in ((0,"tab:blue","Left"),(1,"tab:orange","Right")):
        axes[1].step(x,robot[s,hand].sum(-1),where="mid",color=color,label=label+" robot")
        axes[1].step(x,near_human[s,hand].sum(-1),where="mid",color=color,linestyle=":",label=label+" human")
        axes[2].plot(x,1000*np.abs(human[s,hand]).min(-1),color=color,label=label)
    axes[1].set_ylabel("Regions within 2 mm")
    axes[1].legend(ncol=2)
    axes[2].axhline(2.,color="0.5",linestyle="--")
    axes[2].set_ylabel("Min human gap (mm)")
    axes[2].set_xlabel("Reference time (s)")
    fig.savefig(output/"frames_108_132.png",dpi=170)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cube1-library",action="store_true")
    run(parser.parse_args())


if __name__=="__main__":
    main()
