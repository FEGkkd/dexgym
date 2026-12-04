"""Measured-wrench diagnostic for recursive Cube1 dynamics on disjoint development episodes."""
import argparse
import json
from pathlib import Path

import mujoco
import torch

from ..codec import quat_to_matrix
from .rigid_body_dynamics import RigidBodyDynamics, RigidBodySpec


HORIZONS = (1, 2, 4, 8)
RESOLUTIONS = (1, 2, 5, 10)
# Registered in the V1-E.2 request, before viewing development trajectories.
LIMITS = {1: {"position_mm": .5, "rotation_deg": .5}, 4: {"position_mm": 2., "rotation_deg": 2.}}
REQUIRED_MODES = ("free_fall", "free_rotation", "static_support", "left_push", "right_push",
                  "both_hands", "force_couple", "sliding", "establishment", "release")


def _pack(pose, twist):
    return torch.cat((pose[..., :3], quat_to_matrix(pose[..., 3:]).flatten(-2), twist), -1)


def oracle_record(substeps, gravity_world, episode_id, step_id, mode_masks=None):
    """Prepare B leading rows. IDs uniquely identify a physical world/episode, step IDs advance by one."""
    row = dict(before=_pack(substeps.object_pose_before, substeps.object_twist_before),
               after=_pack(substeps.object_pose_after, substeps.object_twist_after),
               hand=substeps.hand_wrench_world, other=substeps.other_wrench_world,
               valid=substeps.valid & substeps.physical_valid, gravity=gravity_world,
               episode_id=episode_id, step_id=step_id, dt_s=substeps.dt_s, time_before_s=substeps.time_before_s)
    if hasattr(substeps, "contact_tangent_speed_mps"):
        row["contact_tangent_speed_mps"] = substeps.contact_tangent_speed_mps
    for name, mask in (mode_masks or {}).items():
        if name not in REQUIRED_MODES:
            raise ValueError(f"Unrecognized oracle mode {name}")
        row[f"mode_{name}"] = mask
    # The collector reuses its buffers. Keep this diagnostic independent even when
    # the collector and archive are both on CPU and `.cpu()` would return a view.
    return {key: value.detach().clone() for key,value in row.items()}


def _stack(rows, device):
    if not isinstance(rows, dict):
        rows = list(rows)
        if not rows or any(row.keys() != rows[0].keys() for row in rows):
            raise ValueError("Oracle records need a common schema and at least one actual control interval")
        rows = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    result = {k:v.detach().to(device) for k,v in rows.items() if isinstance(v,torch.Tensor)}
    need = {"before","after","hand","other","valid","gravity","episode_id","step_id","dt_s","time_before_s"}
    if not need <= result.keys():
        raise ValueError(f"Missing raw oracle fields: {sorted(need-result.keys())}")
    n = len(result["before"])
    shapes = dict(before=(10,18),after=(10,18),hand=(10,2,6),other=(10,6),valid=(10,),gravity=(3,),
                  episode_id=(),step_id=(),dt_s=(10,),time_before_s=(10,))
    for name,shape in shapes.items():
        if result[name].shape != (n,*shape):
            raise ValueError(f"Oracle {name} requires shape {(n,*shape)}, found {result[name].shape}")
    if result["valid"].dtype != torch.bool or any(result[k].dtype not in (torch.int32,torch.int64) for k in ("episode_id","step_id")):
        raise ValueError("Oracle validity and physical episode/step IDs must preserve boolean and integer types")
    return result


def _rotation_deg(actual, target):
    rel = actual.transpose(-1,-2) @ target
    diff = rel - rel.transpose(-1,-2)
    sine = .5 * torch.linalg.vector_norm(torch.stack((diff[...,2,1],diff[...,0,2],diff[...,1,0]),-1),dim=-1)
    cosine = .5*(rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)
    return torch.rad2deg(torch.atan2(sine,cosine))


def _errors(pred, truth):
    return {name:torch.linalg.vector_norm(delta,dim=-1) for name,delta in (
                ("position_mm",1000*(pred[...,:3]-truth[...,:3])),
                ("linear_velocity_mps",pred[...,12:15]-truth[...,12:15]),
                ("angular_velocity_radps",pred[...,15:]-truth[...,15:]))} | {
                "rotation_deg":_rotation_deg(pred[...,3:12].unflatten(-1,(3,3)),truth[...,3:12].unflatten(-1,(3,3)))}


def _stats(values):
    if not values.numel():
        return {"count":0,"rms":None,"p50":None,"p95":None,"max":None}
    values=values.float()
    quant=torch.quantile(values,values.new_tensor([.5,.95]))
    return dict(count=values.numel(),rms=values.square().mean().sqrt().item(),p50=quant[0].item(),
                p95=quant[1].item(),max=values.max().item())


def _links(data):
    ep,steps=(data[k].cpu().tolist() for k in ("episode_id","step_id"))
    keys=list(zip(ep,steps))
    if len(set(keys))!=len(keys):
        raise ValueError("Duplicate physical (episode_id, step_id); distinguish independent worlds and branches")
    index={key:i for i,key in enumerate(keys)}
    nxt=torch.tensor([index.get((e,t+1),-1) for e,t in keys],device=data["before"].device)
    safe=nxt.clamp_min(0)
    valid=data["valid"].all(-1)
    for key in ("before","after","hand","other","gravity","time_before_s","dt_s"):
        valid &= torch.isfinite(data[key]).flatten(1).all(-1)
    valid &= ((data["dt_s"]-.002).abs()<1e-6).all(-1)
    # Actual simulator clocks may use FP32. Check elapsed-sample continuity with magnitude-aware ULPs.
    t=data["time_before_s"]
    slack=2e-6+2*torch.finfo(t.dtype).eps*t.abs().amax(-1)
    valid &= ((t[:,1:]-t[:,:-1]-data["dt_s"][:,:-1]).abs()<=slack[:,None]).all(-1)
    state_contiguous=(data["after"][:,:-1]-data["before"][:,1:]).abs().flatten(1).amax(-1)<1e-4
    valid &= state_contiguous
    endpoint=(data["after"][:,-1]-data["before"][safe,0]).abs().amax(-1)<1e-4
    clock=(data["time_before_s"][safe,0]-t[:,-1]-data["dt_s"][:,-1]).abs()<=slack
    linked=(nxt>=0)&valid&valid[safe]&endpoint&clock
    return valid, torch.where(linked,nxt,-1)


def _modes(data, next_index):
    hand=data["hand"]; force=hand[...,:3]; tor=hand[...,3:]
    strong=torch.linalg.vector_norm(force,dim=-1)>.05
    contact=strong.any(-1)
    no_load=((torch.linalg.vector_norm(force,dim=-1)<1e-4).all(dim=(-1,-2))
             & (torch.linalg.vector_norm(tor,dim=-1)<1e-6).all(dim=(-1,-2))
             & (data["other"].abs().flatten(1).amax(-1)<1e-5))
    speed=torch.linalg.vector_norm(data["before"][:,:,12:15],dim=-1)
    omega=torch.linalg.vector_norm(data["before"][:,:,15:],dim=-1)
    both=strong.all(-1)
    oppose=(force[:,:,0]*force[:,:,1]).sum(-1)<-.5*torch.linalg.vector_norm(force[:,:,0],dim=-1)*torch.linalg.vector_norm(force[:,:,1],dim=-1)
    balanced=torch.linalg.vector_norm(force.sum(-2),dim=-1)<=.35*torch.linalg.vector_norm(force,dim=-1).sum(-1)
    large_moment=torch.linalg.vector_norm(tor.sum(-2),dim=-1)>.001
    masks=dict(free_fall=no_load&(torch.linalg.vector_norm(data["gravity"],dim=-1)>1.),
               free_rotation=no_load&(omega.amax(-1)>1.),static_support=contact.all(-1)&(speed.amax(-1)<.05)&(omega.amax(-1)<1.),
               left_push=strong[:,:,0].any(-1)&~strong[:,:,1].any(-1),right_push=strong[:,:,1].any(-1)&~strong[:,:,0].any(-1),
               both_hands=both.any(-1),force_couple=(both&oppose&balanced&large_moment).any(-1),
               establishment=(~contact[:,:-1]&contact[:,1:]).any(-1),release=(contact[:,:-1]&~contact[:,1:]).any(-1))
    origins=torch.where(next_index>=0)[0]; target=next_index[origins]
    masks["establishment"][target] |= ~contact[origins,-1]&contact[target,0]
    masks["release"][target] |= contact[origins,-1]&~contact[target,0]
    if "contact_tangent_speed_mps" in data:
        rates=data["contact_tangent_speed_mps"].flatten(2).amax(-1)
        masks["sliding"]=(contact&(rates>.01)).any(-1)
    else:
        masks["sliding"]=torch.zeros_like(no_load)
    for name in REQUIRED_MODES:
        if "mode_"+name in data:
            supplied=data["mode_"+name]
            if supplied.dtype != torch.bool or supplied.shape!=no_load.shape:
                raise ValueError(f"Externally audited mode {name} must be Boolean per record")
            masks[name] = supplied
    return masks


def _one_step_closure(dyn,data,valid):
    # Diagnostic real momentum balance and a separate check after matching the simulator integrator.
    before=data["before"][valid]; after=data["after"][valid]
    force=data["hand"][valid].sum(-2)+data["other"][valid]
    gravity=data["gravity"][valid,None].expand_as(force[...,:3])
    h=dyn.dt; m=dyn.spec.mass
    p0,l0=dyn.momentum(before);p1,l1=dyn.momentum(after)
    r=before[...,3:12].unflatten(-1,(3,3)); w=(r.transpose(-1,-2)@before[...,15:,None]).squeeze(-1)
    d=dyn.damping.to(before)
    passive_force=-d[:3]*before[...,12:15]
    passive_couple=(r@(-d[3:]*w)[...,None]).squeeze(-1)
    arm=(r@dyn.com.to(before)[...,None]).squeeze(-1)
    passive_couple -= torch.linalg.cross(arm,passive_force)
    physical_linear=p1-p0-h*(force[...,:3]+m*(1-dyn.spec.gravcomp)*gravity+passive_force)
    physical_angular=l1-l0-h*(force[...,3:]+passive_couple)
    predicted=dyn.substep(before,force,gravity)
    pp,lp=dyn.momentum(predicted)
    return {name:_stats(torch.linalg.vector_norm(x,dim=-1).flatten()) for name,x in (
            ("raw_linear_impulse_residual_ns",physical_linear),("raw_angular_impulse_residual_nms",physical_angular),
            ("discrete_linear_momentum_error_ns",p1-pp),("discrete_angular_momentum_error_nms",l1-lp))} | {
            name:_stats(x.flatten()) for name,x in _errors(predicted,after).items()}


@torch.no_grad()
def evaluate_oracle(dynamics, records, split="development", device=None, selected_k=None):
    """Future wrenches enter only this diagnostic; recursive paths read one initial measured state."""
    if split not in {"development","independent","diagnostic"}:
        raise ValueError("Oracle split must be explicitly named")
    if selected_k is not None and selected_k not in RESOLUTIONS:
        raise ValueError("Selected deployment resolution must be 1, 2, 5 or 10")
    if split == "independent" and selected_k is None:
        selected_k = 5
    device=dynamics.damping.device if device is None else torch.device(device)
    dynamics=dynamics.to(device)
    data=_stack(records,device)
    valid,nxt=_links(data)
    modes=_modes(data,nxt)
    count=int(valid.sum().item())
    if not count:
        raise ValueError("No complete continuous 10-substep control intervals")
    paths={1:torch.where(valid)[0][:,None]}
    for h in range(2,max(HORIZONS)+1):
        prior=paths[h-1]
        following=nxt[prior[:,-1]]
        paths[h]=torch.cat((prior[following>=0],following[following>=0,None]),dim=-1)
    total=data["hand"].shape[0]
    mode_count={name:int((mask&valid).sum().item()) for name,mask in modes.items()}
    missing=[key for key,val in mode_count.items() if not val]
    results={}
    for k in RESOLUTIONS:
        grouped=data["hand"].reshape(total,k,10//k,2,6).mean(2)
        other=data["other"].reshape(total,k,10//k,6).mean(2)
        rows={}
        for h in HORIZONS:
            path=paths[h]
            prediction=data["before"][path[:,0],0]
            for step in range(h):
                idx=path[:,step]
                prediction=dynamics(prediction,grouped[idx],data["gravity"][idx],other[idx])
            errors=_errors(prediction,data["after"][path[:,-1],-1])
            rows[str(h)]={"windows":len(path),"errors":{name:_stats(x) for name,x in errors.items()},
                          "by_start_mode":{mode:{name:_stats(x[select[path[:,0]]])
                                           for name,x in errors.items() if name in ("position_mm","rotation_deg")}
                                           for mode,select in modes.items()}}
        passed=all(rows[str(h)]["windows"] and rows[str(h)]["errors"][key]["p95"]<=limit
                   for h,limits in LIMITS.items() for key,limit in limits.items())
        results[str(k)]={"horizons":rows,"numeric_gate":bool(passed)}
    # K=5 is preregistered first choice. Preserve temporal information if averaging fails.
    candidates=(5,10,2,1) if selected_k is None else (selected_k,)
    passing=[k for k in candidates if results[str(k)]["numeric_gate"]]
    numerics=bool(passing) and results["10"]["numeric_gate"]
    missing_horizons=[h for h in HORIZONS if not len(paths[h])]
    return dict(status="BLOCKED" if missing_horizons else "FAIL" if not numerics else "BLOCKED" if missing else "PASS",numeric_gate=numerics,
                chosen_k=passing[0] if numerics else None,split=split,asset=dynamics.spec.audit(),total_controls=total,
                valid_controls=count,raw_substeps=count*10,mode_control_counts=mode_count,missing_modes=missing,
                missing_horizons=missing_horizons,full_resolution_gate=results["10"]["numeric_gate"],
                mask_definition="Physical validity, finite states/loads and continuous 500 Hz measured boundaries. Horizons never cross physical episode IDs or discontinuous states/clocks.",
                mode_definition="Start-control tags. Hand threshold 0.05 N; couple requires opposing hand forces (cos<-0.5), net/summed force magnitude <=0.35 and >0.001 Nm net moment. Sliding requires measured active tangential speed >0.01 m/s or explicitly audited tags.",
                resolution_contract="Average 10/K measured world COM wrenches; hold each bin constant on the unchanged 500 Hz physical grid.",
                gate_limits=LIMITS,substep_momentum_closure=_one_step_closure(dynamics,data,valid),resolutions=results)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records",type=Path,required=True);cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--body",default="cube1");cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--device",default="cpu");cli.add_argument("--split",choices=("development","independent","diagnostic"),default="development")
    cli.add_argument("--selected-k",type=int,choices=RESOLUTIONS)
    args=cli.parse_args()
    model=mujoco.MjModel.from_xml_path(str(args.model))
    records=torch.load(args.records,map_location="cpu",weights_only=True)
    dyn=RigidBodyDynamics(RigidBodySpec.from_model(model,args.body))
    report=evaluate_oracle(dyn,records,args.split,args.device,args.selected_k)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(report["status"],report["chosen_k"],report["valid_controls"],report["missing_modes"])


if __name__=="__main__":
    main()
