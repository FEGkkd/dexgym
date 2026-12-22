"""Turn a kinematic reference into hand commands that really move the object in simulation (sampling, no learning).

Receding-horizon cross-entropy search over the policy's own correction (40 finger, 6 wrist translation, 6 wrist
rotation, inside the residual limits): every window samples two correction knots for HORIZON controls in parallel
worlds, all started from the current simulated state, and executes the first EXECUTE controls of the best one. The
object target is the recorded motion. The result shows where the demonstration can be carried out with the given
friction, mass and limits, and where it cannot.

usage (env.sh sourced, via host.sh): physical_retarget.py --library L --clip C --friction .7 --mass-scale 1
       --output out.npz [--start 0 --stop N --worlds 1024 --iterations 6]
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.contact_reduce import WarpContactReduction
from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import HandEngagement
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command, exp_so3, orientation_error, quaternion_product
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import WarpBatch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.mesh_distance import MeshSignedDistance

MODEL_FRICTION = .7


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--friction", type=float, default=.7)
    p.add_argument("--mass-scale", type=float, default=1.)
    p.add_argument("--finger", type=float, default=.25)
    p.add_argument("--wrist-mm", type=float, default=25.)
    p.add_argument("--wrist-deg", type=float, default=15.)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--execute", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth-cost", type=float, default=.05, help="cost per millimetre of hand-object overlap beyond --depth-mm")
    p.add_argument("--depth-mm", type=float, default=2.)
    p.add_argument("--grips", type=Path, nargs="*", default=[], help="grasp_search.py results that seed the search")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    began = time.time()
    dev = torch.device("cuda:0")
    _, model, ref, _ = open_reference(a.library, a.clip)
    n, last = a.worlds, ref.num_states - 1 if a.stop is None else a.stop
    batch = WarpBatch(model, n, dev, contacts_per_world=192, constraints_per_world=1024)
    T = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=dev)
    q_ref, wrist_ref, obj_ref = T(ref.q_ref), T(ref.wrist_pose_ref), T(ref.object_pose_ref)
    q_command = q_ref if ref.finger_squeeze is None else q_ref + T(ref.finger_squeeze)
    lower, upper = T(batch.layout.lower), T(batch.layout.upper)
    limit = torch.cat((torch.full((40,), a.finger), torch.full((6,), a.wrist_mm / 1000),
                       torch.full((6,), np.radians(a.wrist_deg)))).to(dev)
    everyone = torch.ones(n, dtype=torch.bool, device=dev)

    def command(cursor, correction):  # correction (n, 52) in [-1, 1]
        delta = correction * limit
        rotation = quaternion_product(exp_so3(delta[:, 46:].reshape(n, 2, 3)),
                                      wrist_ref[cursor, :, 3:].expand(n, 2, 4))
        return Command((q_command[cursor] + delta[:, :40]).clamp(lower, upper),
                       torch.cat((wrist_ref[cursor, :, :3] + delta[:, 40:46].reshape(n, 2, 3), rotation), -1))

    def errors(state, cursor):
        position = torch.linalg.vector_norm(state.object_pose[:, :3] - obj_ref[cursor, :3], dim=-1) * 1000
        target = obj_ref[cursor, 3:].expand(n, 4)
        return position, torch.rad2deg(torch.linalg.vector_norm(
            orientation_error(state.object_pose[:, 3:], target), dim=-1))

    def load(fields):
        batch.reset(everyone, *(x.expand(n, *x.shape).contiguous() for x in fields))

    with batch.stream():
        batch._contacts = WarpContactReduction(batch)
        batch.set_domain(torch.tensor([[a.friction / MODEL_FRICTION, a.mass_scale, 1., 1.]], device=dev).expand(n, 4))
        geometry = HandObjectGeometry(model, mesh_distance=MeshSignedDistance(batch.surface)).to(dev)
        engaged = HandEngagement(geometry, ref, dev).weight  # (frames, 2)
        generator = torch.Generator(device=dev).manual_seed(a.seed)
        c = a.start
        now = [q_ref[c], T(ref.qd_ref)[c] * 0, wrist_ref[c], torch.zeros(2, 6, device=dev), obj_ref[c],
               torch.zeros(6, device=dev)]
        current = torch.zeros(52, device=dev)
        guess = torch.zeros(2, 52, device=dev)
        log = dict(cursor=[], command_q=[], command_wrist=[], q=[], wrist=[], object=[], position_mm=[], rotation_deg=[], depth_mm=[],
                   correction=[], force=[])
        lost = None
        # Holding grips found at single frames: the sampler rarely discovers a multi-finger squeeze by chance.
        grips = [row for path_ in a.grips for row in json.loads(path_.read_text())["rows"] if row["holds"]]
        grip_frames = torch.tensor([row["frame"] for row in grips], device=dev, dtype=torch.float32)
        grips = torch.tensor([row["action"] for row in grips], device=dev, dtype=torch.float32).reshape(-1, 52)
        weight_n = float(model.body_mass[batch.layout.object_body_id]) * a.mass_scale * 9.81
        while c < last:
            steps, half = min(a.horizon, last - c), a.horizon / 2

            def path(knots, k):  # knots (n, 2, 52): correction at half and full horizon
                f = (k + 1) / half
                return torch.lerp(current.expand(n, 52), knots[:, 0], f) if f <= 1 else torch.lerp(
                    knots[:, 0], knots[:, 1], min(1., f - 1))

            mean, std, best_cost, best = guess.clone(), torch.full((2, 52), .3, device=dev), None, None
            for iteration in range(a.iterations):
                knots = mean + std * torch.randn(n, 2, 52, generator=generator, device=dev)
                knots[:n // 8, 1] = knots[:n // 8, 0]  # some constant corrections: a steady grip
                knots = knots.clamp(-1, 1)
                if len(grips) and iteration < a.iterations / 2:
                    near = (grip_frames - (c + steps)).abs().argsort()[:4]
                    seeds = grips[near[torch.randint(len(near), (n // 3,), generator=generator, device=dev)]]
                    scale = .6 + .6 * torch.rand(n // 3, 1, generator=generator, device=dev)
                    noise = .15 * torch.randn(n // 3, 52, generator=generator, device=dev)
                    knots[-(n // 3):] = (seeds * scale + noise).clamp(-1, 1)[:, None]
                # Continuation: part of the weight is carried early in the search, none in its second half.
                support = weight_n * max(0., 1. - 2 * iteration / a.iterations) * .8
                if support or iteration <= a.iterations / 2 + 1:
                    best_cost = None  # costs under another load do not compare
                knots[0] = guess.clamp(-1, 1) if best is None else best
                load(now)
                batch.training_object_wrench.zero_()
                batch.training_object_wrench[:, 2] = support
                cost = torch.zeros(n, device=dev)
                for k in range(steps):
                    summary = batch.step(command(c + k + 1, path(knots, k)))
                    position, rotation = errors(batch.state(), c + k + 1)
                    bad = ~torch.isfinite(position) | summary.solver_failure | summary.overflow
                    position = torch.where(bad, 500., position).clamp_max(500)
                    rotation = torch.where(bad, 180., rotation)
                    cost += (position / 10 + rotation / 10) * (1 + 2 * (k + 1 == steps) * steps / 4) / steps
                    cost += a.depth_cost * (summary.object_penetration * 1000 - a.depth_mm).clamp_min(0).nan_to_num(50.) / steps
                free = 1 - .9 * engaged[min(c + steps, last)]  # a free hand is held close to the reference
                weight = torch.cat((free.repeat_interleave(20), free.repeat_interleave(3), free.repeat_interleave(3)))
                cost += .3 * (weight * knots.square()).mean((-1, -2)) + .1 * (knots[:, 0] - current).square().mean(-1)
                order = cost.argsort()[:max(16, n // 16)]
                elite = knots[order]
                mean, std = .1 * mean + .9 * elite.mean(0), (.1 * std + .9 * elite.std(0)).clamp_min(.03)
                if best_cost is None or cost[order[0]] < best_cost:
                    best_cost, best = cost[order[0]].clone(), knots[order[0]].clone()
            batch.training_object_wrench.zero_()
            # Execute the best plan: identical worlds, world 0 is the trajectory.
            load(now)
            knots = best.expand(n, 2, 52)
            count = min(a.execute, steps)
            for k in range(count):
                correction = path(knots, k)
                sent = command(c + k + 1, correction)
                summary = batch.step(sent)
                state = batch.state()
                position, rotation = errors(state, c + k + 1)
                for key, value in (("cursor", torch.tensor(c + k + 1)), ("command_q", sent.finger_q[0]),
                                   ("command_wrist", sent.wrist_pose[0]), ("q", state.finger_q[0]),
                                   ("wrist", state.wrist_pose[0]), ("object", state.object_pose[0]),
                                   ("position_mm", position[0]), ("rotation_deg", rotation[0]),
                                   ("correction", correction[0]), ("depth_mm", summary.object_penetration[0] * 1000), ("force", summary.peak_normal_force[0])):
                    log[key].append(value.detach().cpu().numpy().copy())
            now = [x[0].clone() for x in (state.finger_q, state.finger_qd, state.wrist_pose, state.wrist_twist,
                                          state.object_pose, state.object_twist)]
            now[0] = now[0].clamp(lower, upper)
            current = correction[0].clone()
            guess = torch.stack((best[1], best[1]))
            c += count
            print(f"{c:4d} position {float(position[0]):6.1f} mm rotation {float(rotation[0]):5.1f} deg "
                  f"cost {float(best_cost):.2f} force {float(summary.peak_normal_force[0].amax()):.1f} N "
                  f"overlap {max(float(x) for x in log['depth_mm'][-count:]):.1f} mm", flush=True)
            if float(position[0]) > 150:
                lost = c
                break
    out = {k: np.asarray(v) for k, v in log.items()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, **out, settings=json.dumps({k: str(v) for k, v in vars(a).items()}),
                        reference_sha256=ref.sha256)
    ok = (out["position_mm"] < 20) & (out["rotation_deg"] < 25)
    print(json.dumps(dict(friction=a.friction, mass_scale=a.mass_scale, reached=c, of=last, lost=lost,
                          within_20mm_25deg=round(float(ok.mean()), 3),
                          position_mm_median=round(float(np.median(out["position_mm"])), 1),
                          rotation_deg_median=round(float(np.median(out["rotation_deg"])), 1),
                          seconds=round(time.time() - began))))


if __name__ == "__main__":
    main()
