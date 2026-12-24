"""Run a trained policy over its whole clip and keep what the hands did and what they were commanded (Native MuJoCo, CPU).

One run per --friction value, without disturbances and from frame 0, with the arm model on. Written per control step:
cursor (frame of the stretched reference), fingers, wrists, object and the finger command that was sent.
usage (host.sh, the environment the policy was trained in): record_policy.py --actor A.actor.pt --output DIR [--friction .30 .37 .45]
"""
import argparse
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import START_HOLD
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--friction", type=float, nargs="+", default=[.30, .37, .45])
    a = p.parse_args()
    torch.set_num_threads(1)
    _, model, ref, starts = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
    actor, meta = load_v1g_actor(a.actor)
    action = action_scales_for_saved_contract(meta["physical_identity"]["action"])
    a.output.mkdir(parents=True, exist_ok=True)
    for friction in a.friction:
        env = _make_env(deepcopy(model), ref, np.asarray(sorted(set(starts.tolist()) | {0}), dtype=np.int64), "cpu",
                        ref.control_intervals, reward_config=REWARD_CONFIG, action_config=action)
        env.perception.scale = 0.
        env.domain = DomainRandomization(fixed=(friction / .7, 1., 1., 1.))
        env.rng.manual_seed(0)
        obs, rows, failed = env.reset(frames=0), [], False
        with torch.inference_mode():
            for _ in range(ref.control_intervals + START_HOLD):
                out = env.step(actor.simulation_action(obs), auto_reset=False)
                s, sent = out.state, env.sent_command
                rows.append([int(out.transition.progress.cursor[0])] + [x[0].numpy().copy() for x in (
                    s.finger_q, s.wrist_pose, s.object_pose, sent.finger_q, sent.wrist_pose)])
                if bool(out.transition.failure[0]):
                    failed = True
                    break
                obs = out.observation
        cursor, q, wrist, obj, q_sent, wrist_sent = (np.array(x) for x in zip(*rows))
        goal = ref.object_pose_ref[cursor]
        mm = 1e3 * np.linalg.norm(obj[:, :3] - goal[:, :3], axis=1)
        deg = np.degrees((R.from_quat(obj[:, 3:]) * R.from_quat(goal[:, 3:]).inv()).magnitude())
        name = a.output / f"{a.actor.name.split('.')[0]}_{friction:.2f}.npz"
        np.savez(name, cursor=cursor, q=q, wrist=wrist, object=obj, q_sent=q_sent, wrist_sent=wrist_sent, failed=failed,
                 position_mm=mm, rotation_deg=deg, reference_sha=ref.sha256, friction=friction)
        print("RUN", name, "failed" if failed else "complete", len(rows), "rms %.1f mm %.1f deg, p95 %.1f mm %.1f deg" % (
            np.sqrt(np.mean(mm ** 2)), np.sqrt(np.mean(deg ** 2)), np.percentile(mm, 95), np.percentile(deg, 95)), flush=True)


if __name__ == "__main__":
    main()
