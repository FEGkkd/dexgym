"""Checks of the wrist-frame observation on the real task (Native physics, CPU).

1. the observation equals an independent SciPy computation from the simulator's own states, with a late cube;
2. it does not change when the whole scene (state, goals, past) is moved and turned about the vertical, and the same action
   then gives the same command relative to the scene;
3. the observation rebuilt from the packed task memory (what imagination starts from) equals the collected one;
4. sizes of the noise: a rest state measured many times.
usage (via host.sh, after env.sh): check_observation.py [ACTOR_FREE_STEPS]
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import mdp, perception as P
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import task_adapter as T
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def nine(a, b):
    """b seen from a, both XYZW poses: position and the first two columns of the rotation matrix."""
    ra, rb = R.from_quat(a[3:]), R.from_quat(b[3:])
    m = (ra.inv() * rb).as_matrix()
    return np.r_[ra.inv().apply(b[:3] - a[:3]), m[:, 0], m[:, 1]]


def expected(ref, start, step, states, actions, gravity, delay):
    """The 1199 columns at episode step `step`, from the logged true states only."""
    now, last = states[-1], ref.num_states - 1
    moved = max(step - mdp.START_HOLD, 0)
    waiting = max(mdp.START_HOLD - step, 0)
    ahead = [min(start + moved + max(k - waiting, 0), last) for k in range(1, 38, 4)]
    out = []
    for h in range(2):
        w = now["wrist"][h]
        inverse = R.from_quat(w[3:]).inv()
        f = slice(20 * h, 20 * h + 20)
        out += [nine(w, ref.wrist_pose_ref[i][h]) for i in ahead]
        out += [ref.q_ref[i][f] for i in ahead]
        out += [nine(w, ref.object_pose_ref[i]) for i in ahead]
        for k in range(4):
            past = states[max(len(states) - 1 - delay - k, 0)]
            out.append(nine(past["wrist"][h], past["cube"]))
        out += [now["q"][f], now["qd"][f], inverse.apply(now["twist"][h][:3]), inverse.apply(now["twist"][h][3:]),
                inverse.apply(gravity / np.linalg.norm(gravity))]
        for k in range(5):
            a = actions[len(actions) - 1 - k] if k < len(actions) else np.zeros(52)
            out += [a[f], a[40 + 3 * h:43 + 3 * h], a[46 + 3 * h:49 + 3 * h]]
    out.append(nine(now["wrist"][0], now["wrist"][1]))
    return np.concatenate(out)


def log(env):
    s = env._state
    return dict(wrist=s.wrist_pose[0].double().numpy().copy(), cube=s.object_pose[0].double().numpy().copy(),
                q=s.finger_q[0].double().numpy().copy(), qd=s.finger_qd[0].double().numpy().copy(),
                twist=s.wrist_twist[0].double().numpy().copy())


def moved(pose, turn, shift):
    q = turn.expand(*pose.shape[:-1], 4)
    return torch.cat((mdp.rotate(q, pose[..., :3]) + shift, mdp.quaternion_product(q, pose[..., 3:])), -1)


def main():
    result = dict(columns=mdp.OBSERVATION_DIM, groups=dict(mdp.OBSERVATION_GROUPS))
    asset, model, ref, starts = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
    result["reference"] = dict(sha256=ref.sha256, controls=ref.control_intervals)
    first = int(starts[np.argmin(np.abs(starts - 300))])
    late = int(starts[np.argmin(np.abs(starts - (ref.num_states - 40)))])
    worst = {}
    for start in (0, first, late):
        controls = ref.control_intervals - start
        env = make(model, ref, starts, controls)
        env.perception.scale = 0.  # no noise; the delay below does not follow the scale
        obs = env.reset(frames=start)
        delay = int(env.perception.episode(env.perception_state)["gt_delay"][0])
        states, actions = [log(env)], []
        rng = np.random.default_rng(start)
        error = 0.
        for step in range(min(STEPS, controls + mdp.START_HOLD)):
            want = expected(ref, start, step, states, actions, env.batch.gravity().reshape(-1, 3)[0].double().numpy(), delay)
            assert obs.shape == (1, mdp.OBSERVATION_DIM) and len(want) == mdp.OBSERVATION_DIM
            error = max(error, float(np.abs(obs[0].double().numpy() - want).max()))
            # 3: from packed memory
            memory = T.task_memory(env.progress, env.history)
            memory[T.PERCEPTION_KEY] = env.perception_state
            again = T.decode_memory(T.pack_memory(memory))
            state = env.perception.perceive(env._state, again["perception"], again["steps"])
            progress = T.unpack_progress(again)
            goal = env._goal(mdp.next_goal_index(progress, env.limit(progress.cursor)), mdp.held(progress), progress)
            rebuilt = mdp.observation(state, goal, T.unpack_history(again), env.batch.gravity())
            assert torch.equal(rebuilt, obs), "memory round trip"
            # 2: the scene moved and turned about the vertical
            angle = float(rng.uniform(-3, 3))
            turn = torch.tensor([0., 0., np.sin(angle / 2), np.cos(angle / 2)], dtype=torch.float32)
            shift = torch.tensor(rng.uniform(-1, 1, 3), dtype=torch.float32)
            g = goal.preview
            state2 = replace(state, wrist_pose=moved(state.wrist_pose, turn, shift), object_pose=moved(state.object_pose, turn, shift),
                             wrist_twist=torch.cat((mdp.rotate(turn, state.wrist_twist[..., :3]), mdp.rotate(turn, state.wrist_twist[..., 3:])), -1))
            goal2 = replace(goal, wrist_pose=moved(goal.wrist_pose, turn, shift), object_pose=moved(goal.object_pose, turn, shift),
                            preview=(g[0], moved(g[1], turn, shift), moved(g[2], turn, shift)))
            other = mdp.observation(state2, goal2, env.history, env.batch.gravity())
            worst["scene_moved"] = max(worst.get("scene_moved", 0.), float((other - obs).abs().max()))
            action = torch.tensor(rng.uniform(-.3, .3, (1, 52)), dtype=torch.float32)
            past = env.history
            past2 = replace(past, previous_command=mdp.Command(past.previous_command.finger_q, moved(past.previous_command.wrist_pose, turn, shift)),
                            previous_wrist_twist=torch.cat((mdp.rotate(turn, past.previous_wrist_twist[..., :3]), mdp.rotate(turn, past.previous_wrist_twist[..., 3:])), -1))
            a = mdp.decode_action(action, goal, past, env.lower, env.upper, env.config.action, progress=env.progress).requested.wrist_pose
            b = mdp.decode_action(action, goal2, past2, env.lower, env.upper, env.config.action, progress=env.progress).requested.wrist_pose
            a = moved(a, turn, shift)
            b = torch.cat((b[..., :3], b[..., 3:] * (a[..., 3:] * b[..., 3:]).sum(-1, keepdim=True).sign()), -1)
            worst["command_moved"] = max(worst.get("command_moved", 0.), float((a - b).abs().max()))
            out = env.step(action, auto_reset=False)
            actions.append(out.action.bounded_action[0].double().numpy().copy())
            states.append(log(env))
            obs = out.observation
            if bool(out.transition.done[0]):
                break
        result[f"start_{start}"] = dict(delay=delay, steps=step + 1, largest_difference=error)
    result.update(worst)
    # 4: noise of a state at rest, full scale
    n = 4000
    pose = env._state
    many = mdp.TrackingState(*(None if x is None else x.expand(n, *x.shape[1:]) for x in (
        pose.finger_q, pose.finger_qd, pose.wrist_pose, pose.wrist_twist, pose.object_pose, pose.object_twist, pose.hand_points,
        pose.surface_distance)))
    model_ = P.Perception()
    model_.scale = 1.
    s = model_.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(1, n + 1), many)
    for k in range(1, 13):
        s = model_.advance(s, many, torch.full((n,), k), many.finger_q)
    seen = model_.perceive(many, s, torch.full((n,), 12))
    true = mdp._relative(many.wrist_pose, many.object_pose[:, None])
    d = seen.object_in_wrist - true[:, None]
    turn = torch.rad2deg(mdp.log_so3(mdp.quaternion_product(seen.object_in_wrist[..., 3:], mdp.conjugate(true[:, None, :, 3:].expand(n, 4, 2, 4)))).norm(dim=-1))
    q = lambda x: [round(float(v), 2) for v in torch.quantile(x.flatten(), torch.tensor([.5, .9, .99]))]
    delays = model_.episode(s)["gt_delay"]
    result["noise_at_full_scale"] = dict(cube_position_mm=q(1e3 * d[..., :3].norm(dim=-1)), cube_rotation_deg=q(turn),
        cube_control_to_control_mm=q(1e3 * (d[:, 0, :, :3] - d[:, 1, :, :3]).norm(dim=-1)),
        finger_deg=q(torch.rad2deg((seen.finger_q - many.finger_q).abs())),
        finger_rate_rad_s=q((seen.finger_qd - many.finger_qd).abs()),
        wrist_mm=q(1e3 * (seen.wrist_pose - many.wrist_pose)[..., :3].norm(dim=-1)),
        delay_controls=dict(zip(*(x.tolist() for x in delays.unique(return_counts=True)))))
    print(json.dumps(result, indent=1))


def make(model, ref, starts, controls):
    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import FilteredActionScales
    action = FilteredActionScales(action_ema_alpha=.3, wrist_ema_alpha=.2)
    return _make_env(model, ref, np.asarray(sorted(set(starts.tolist()) | {0}), dtype=np.int64), "cpu", controls,
                     reward_config=REWARD_CONFIG, action_config=action)


main()
