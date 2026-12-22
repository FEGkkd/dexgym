"""Can the hands hold the object at a reference frame with the corrections the policy is allowed to make?

At each probed frame the wrists stay at the reference pose, the object starts at its reference pose, and a
cross-entropy search looks for constant finger and wrist corrections (inside the residual limits of the action
contract) that keep the object there. Gravity is compensated while the grip closes (CLOSE controls), then the object
is released for HOLD controls. Friction and mass are set per run, so the answer separates "the reference hand pose is
not a grasp" from "no grasp within the policy's reach". No learning is involved.

usage (env.sh sourced, via host.sh): grasp_search.py --library L --clip C --frames 120 150 ... --friction .22
       --mass-scale 1 --output out.json [--finger .25 --wrist-mm 25 --wrist-deg 15 --samples 128 --iterations 10]
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.contact_reduce import WarpContactReduction
from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import HandEngagement
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command, exp_so3, orientation_error, quaternion_product
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import WarpBatch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import quat_to_matrix
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.mesh_distance import MeshSignedDistance

CLOSE, HOLD = 15, 25
MODEL_FRICTION = .7  # sliding friction of the hand colliders in the scene
FINGER_RADIUS_M = .009


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--frames", type=int, nargs="+", required=True)
    p.add_argument("--friction", type=float, default=.22)
    p.add_argument("--mass-scale", type=float, default=1.)
    p.add_argument("--finger", type=float, default=.25)
    p.add_argument("--wrist-mm", type=float, default=25.)
    p.add_argument("--wrist-deg", type=float, default=15.)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--table-frame", type=int, help="frame at which this grip must clear the table")
    p.add_argument("--only", choices=("left", "right"), help="search with this hand alone; the other one is moved away")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    began = time.time()
    dev = torch.device("cuda:0")
    asset, _, ref, _ = open_reference(a.library, a.clip)
    model = replace(asset, table=False).load_model()  # a table close below would catch the object and fake a hold
    F, S = len(a.frames), a.samples
    n = F * S
    batch = WarpBatch(model, n, dev, contacts_per_world=192, constraints_per_world=1024)
    T = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=dev)
    frames = torch.tensor(a.frames, device=dev).repeat_interleave(S)
    q, wrist, obj = (T(x)[frames] for x in (ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref))
    lower, upper = T(batch.layout.lower), T(batch.layout.upper)
    limit = torch.cat((torch.full((40,), a.finger), torch.full((6,), a.wrist_mm / 1000),
                       torch.full((6,), np.radians(a.wrist_deg)))).to(dev)
    with batch.stream():
        batch._contacts = WarpContactReduction(batch)
        batch.set_domain(torch.tensor([[a.friction / MODEL_FRICTION, a.mass_scale, 1., 1.]], device=dev).expand(n, 4))
        geometry = HandObjectGeometry(model, mesh_distance=MeshSignedDistance(batch.surface)).to(dev)
        engaged = HandEngagement(geometry, ref, dev).weight[torch.tensor(a.frames, device=dev)] > .5  # (F, 2)
        if a.only:
            engaged = torch.tensor([[a.only == "left", a.only == "right"]], device=dev).expand(F, 2)
            wrist = wrist.clone()
            wrist[:, 1 if a.only == "left" else 0, 2] += 1.
        side = torch.cat((engaged.repeat_interleave(20, 1), engaged.repeat_interleave(3, 1),
                          engaged.repeat_interleave(3, 1)), 1).float()  # a free hand stays on the reference
        weight = float(model.body_mass[batch.layout.object_body_id]) * a.mass_scale * 9.81
        generator = torch.Generator(device=dev).manual_seed(a.seed)
        mean, std = torch.zeros(F, 52, device=dev), torch.full((F, 52), .5, device=dev)
        best = dict(cost=torch.full((F,), 1e9, device=dev), action=torch.zeros(F, 52, device=dev))
        # A grip that lifts the object from the table or sets it down must also fit there: with the object as it is at
        # the --table-frame, no landmark may lie closer to the table than a finger radius.
        rest_pose = None if a.table_frame is None else torch.as_tensor(
            np.array(ref.object_pose_ref[a.table_frame]), dtype=torch.float32, device=dev)
        hand = 0 if a.only == "left" else 1

        def below_table(state):  # metres that the hand would have to reach below the table to use this grip there
            if rest_pose is None:
                return torch.zeros(n, device=dev)
            points = geometry.landmarks(state.finger_q, state.wrist_pose)[:, hand] - state.object_pose[:, None, :3]
            local = points @ quat_to_matrix(state.object_pose[:, 3:])
            height = local @ quat_to_matrix(rest_pose[None, 3:])[0, 2] + rest_pose[2]
            return (FINGER_RADIUS_M - height.amin(-1)).clamp_min(0)

        everyone, zero = torch.ones(n, dtype=torch.bool, device=dev), torch.zeros_like
        report, holding, kept = {}, {}, {}

        def rollout(action):  # (F, S, 52) in [-1, 1]
            delta = (action * side[:, None]).reshape(n, 52) * limit
            goal_q = (q + delta[:, :40]).clamp(lower, upper)
            goal_p = wrist[..., :3] + delta[:, 40:46].reshape(n, 2, 3)
            goal_r = quaternion_product(exp_so3(delta[:, 46:].reshape(n, 2, 3)), wrist[..., 3:])
            batch.reset(everyone, q, zero(q), wrist, torch.zeros(n, 2, 6, device=dev), obj,
                        torch.zeros(n, 6, device=dev))
            peak_position = torch.zeros(n, device=dev)
            peak_rotation = torch.zeros(n, device=dev)
            force = torch.zeros(n, device=dev)
            path = torch.zeros(n, device=dev)  # mean error over the episode: still informative when every sample drops
            for k in range(CLOSE + HOLD):
                f = min(1., (k + 1) / (CLOSE * .7))
                r = quaternion_product(exp_so3(f * delta[:, 46:].reshape(n, 2, 3)), wrist[..., 3:]) if f < 1 else goal_r
                carried = weight * max(0., 1. - k / CLOSE)
                batch.training_object_wrench.zero_()
                batch.training_object_wrench[:, 2] = carried
                summary = batch.step(Command(torch.lerp(q, goal_q, f),
                                             torch.cat((torch.lerp(wrist[..., :3], goal_p, f), r), -1)))
                now = batch.state().object_pose
                position = torch.linalg.vector_norm(now[:, :3] - obj[:, :3], dim=-1) * 1000
                rotation = torch.rad2deg(torch.linalg.vector_norm(orientation_error(now[:, 3:], obj[:, 3:]), dim=-1))
                bad = ~torch.isfinite(position) | summary.solver_failure | summary.overflow
                peak_position = torch.maximum(peak_position, torch.where(bad, 1e4, position))
                peak_rotation = torch.maximum(peak_rotation, torch.where(bad, 180., rotation))
                path += (torch.where(bad, 1e3, position).clamp_max(300) / 10 + torch.where(bad, 180., rotation) / 10) / (CLOSE + HOLD)
                if k >= CLOSE:
                    force = torch.maximum(force, summary.peak_normal_force.amax((-1, -2)))
            batch.training_object_wrench.zero_()
            drift = torch.linalg.vector_norm(batch.state().object_twist[:, :3], dim=-1).nan_to_num(1e3) * 1000
            final = batch.state()
            holding.update(q=final.finger_q.clone(), wrist=final.wrist_pose.clone(), object=final.object_pose.clone())
            shape = lambda x: x.reshape(F, S)
            return shape(peak_position), shape(peak_rotation), shape(drift), shape(force), shape(path), shape(below_table(final))

        for iteration in range(a.iterations + 1):
            # Continuation: find a grip at the model friction first, then lower friction to the requested value.
            progress = min(1., iteration / max(1, .6 * a.iterations))
            friction = a.friction + (max(a.friction, MODEL_FRICTION) - a.friction) * (1. - progress)
            batch.set_domain(torch.tensor([[friction / MODEL_FRICTION, a.mass_scale, 1., 1.]], device=dev).expand(n, 4))
            if progress < 1. or iteration <= .6 * a.iterations + 1:
                best["cost"].fill_(1e9)  # costs at another friction do not compare
            noise = torch.randn(F, S, 52, generator=generator, device=dev)
            action = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            if iteration == 0:
                action[:, 0] = 0.  # the reference itself
            else:
                action[:, 0] = best["action"]
            position, rotation, drift, force, path, below = rollout(action)
            cost = 3 * path + position.clamp_max(300) / 30 + rotation / 30 + drift.clamp_max(2000) / 100 + .05 * (action * side[:, None]).square().mean(-1)
            if iteration == 0:
                report["reference"] = [dict(position_mm=round(float(position[f, 0]), 1),
                                            rotation_deg=round(float(rotation[f, 0]), 1)) for f in range(F)]
            cost = cost + 1000 * below  # 1 per millimetre
            order = cost.argsort(1)[:, :max(8, S // 10)]
            elite = action.gather(1, order[..., None].expand(-1, -1, 52))
            mean = .2 * mean + .8 * elite.mean(1)
            std = (.2 * std + .8 * elite.std(1)).clamp_min(.05)
            top = order[:, 0]
            row = torch.arange(F, device=dev)
            better = cost[row, top] < best["cost"]
            best["cost"] = torch.where(better, cost[row, top], best["cost"])
            best["action"] = torch.where(better[:, None], action[row, top], best["action"])
            last = [dict(position_mm=round(float(position[f, top[f]]), 1), rotation_deg=round(float(rotation[f, top[f]]), 1),
                         drift_mm_s=round(float(drift[f, top[f]]), 1), peak_force_n=round(float(force[f, top[f]]), 1),
                         below_table_mm=round(float(below[f, top[f]]) * 1000, 1))
                    for f in range(F)]
            # Every frame keeps its grip at the lowest friction that still held during the descent.
            ok = (position[row, top] < 20) & (rotation[row, top] < 25) & (drift[row, top] < 50) & (below[row, top] < .003)
            pick = torch.arange(F, device=dev) * S + top
            for f in torch.nonzero(ok).flatten().tolist():
                kept[f] = dict(friction=round(friction, 3), best=last[f], action=(action[f, top[f]] * side[f]).cpu().tolist(),
                               **{f"held_{k}": v[pick[f]].cpu().numpy().tolist() for k, v in holding.items()})
            held = ((position < 20) & (rotation < 25) & (drift < 50) & (below < .003)).float().mean(1)
    rows = []
    for f, frame in enumerate(a.frames):
        hands = "".join("LR"[h] for h in range(2) if bool(engaged[f, h]))
        grip = kept.get(f, dict(friction=None, best=last[f], action=(best["action"][f] * side[f]).cpu().tolist()))
        act = torch.tensor(grip["action"])
        rows.append(dict(frame=frame, hands=hands, holds=f in kept and kept[f]["friction"] <= a.friction + 1e-3,
                         holds_at_some_friction=f in kept, reference=report["reference"][f],
                         share_of_final_samples_holding=round(float(held[f]), 2),
                         limit_use=dict(finger=round(float(act[:40].abs().max()), 2), wrist=round(float(act[40:].abs().max()), 2)),
                         **grip))
        print({k: v for k, v in rows[-1].items() if k != "action" and not k.startswith("held_")}, flush=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    print(f"friction {a.friction} mass x{a.mass_scale}: {sum(r['holds'] for r in rows)}/{F} hold, {time.time() - began:.0f} s")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(settings=settings, rows=rows)))


if __name__ == "__main__":
    main()
