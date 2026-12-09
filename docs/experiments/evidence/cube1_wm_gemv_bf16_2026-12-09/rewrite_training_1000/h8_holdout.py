"""Compare final models against the same fresh anchor-policy Warp motions."""

from dataclasses import replace
import json
import math
import os
from pathlib import Path

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import rollout_loss
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_SLICES, rotation_delta

ROOT = Path(os.environ["DEXGYM_WM_HOLDOUT_ROOT"])
MODE = os.environ["DEXGYM_WM_HOLDOUT_MODE"]


@torch.no_grad()
def capture(engine):
    assert engine.iteration == 23000
    assert engine.task.physical.num_envs == 4096
    rng = torch.Generator().manual_seed(4914)
    ids = torch.randperm(4096, generator=rng)[:512].to(engine.device)
    ticks = []
    names = ("x", "x1", "u", "aux", "valid", "episode_id")

    def record(values):
        ticks.append({name: values[name][ids].detach().cpu().clone() for name in names})

    engine.freeze_policy_normalizers = True
    engine.cfg = replace(engine.cfg, action_noise=0.)
    engine.buffer.add = record
    engine.collect(24)
    assert len(ticks) == 24
    batches = []
    for start in (0,8,16):
        window = ticks[start:start+8]
        batch = {name: torch.stack([tick[name] for tick in window], dim=1) for name in names}
        same = batch["episode_id"] == batch["episode_id"][:, :1]
        batch["mask"] = batch["valid"] & same
        batch["sim"] = engine.task.simulator_context[ids].detach().cpu()
        batches.append(batch)
    assert all(bool(batch["mask"].all(-1).any()) for batch in batches)
    torch.save(batches,ROOT/"shared_warp_controls.pt")
    print("shared frozen-actor Warp holdout", [int(b["mask"].all(-1).sum()) for b in batches], flush=True)


def errors(prediction, truth):
    values = {}
    for key in ("finger_q","finger_qd","object_position","object_rotation","object_linear_velocity",
                "object_angular_velocity","wrist_position","wrist_rotation"):
        column = STATE_SLICES[key]
        a,b = prediction[..., column],truth[..., column]
        if "rotation" in key:
            shape = (-1,2,3,3) if key.startswith("wrist_") else (-1,3,3)
            distances = torch.linalg.vector_norm(rotation_delta(b.reshape(shape),a.reshape(shape)),dim=-1)
            values[key+"_deg"] = float(distances.square().mean().sqrt())*180/math.pi
        else:
            values[key] = float((a-b).square().mean().sqrt())
    return values


@torch.no_grad()
def score(engine):
    assert engine.iteration == 24000
    windows = torch.load(ROOT/"shared_warp_controls.pt",weights_only=True)
    comparison = []
    for window in windows:
        batch={key:value.to(engine.device) for key,value in window.items()}
        _,_,forecast,mask=rollout_loss(engine.wm,batch,keypoint_weight=.05,return_rollout=True)
        end=mask[:, -1]
        comparison.append(dict(valid=int(end.sum()),rmse=errors(forecast[:, -1][end],batch["x1"][:, -1][end])))
    (ROOT/f"{MODE}_h8_metrics.json").write_text(json.dumps(comparison,indent=2)+"\n")
    print(MODE, comparison,flush=True)


def run(args,engine,*unused,**unused_options):
    if MODE=="capture":
        capture(engine)
    else:
        score(engine)


if __name__=="__main__":
    v1g_train.run_iterations=run
    v1g_train.main()
