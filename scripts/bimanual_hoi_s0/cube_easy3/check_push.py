"""GPU check of DEXGYM_OBJECT_PUSH: the written wrench must move the cube as Newton says, and stop when it ends."""
import os
from pathlib import Path

import numpy as np
import torch

os.environ["DEXGYM_OBJECT_PUSH"] = "0,1.0,0.02,5,25"
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import ACTION_SCALES, REWARD_CONFIG
from dexgym.tasks.direct.bimanual_hoi_s0.env import EnvConfig, TrackingEnv
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_evaluate as ev

asset, model, ref, starts = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
env = TrackingEnv(EnvConfig(num_envs=64, device="cuda:0", gravity=1., horizon=ref.control_intervals,
                            contacts_per_world=ev.CONTACTS_PER_WORLD, constraints_per_world=ev.CONSTRAINTS_PER_WORLD,
                            action=ACTION_SCALES, reward=REWARD_CONFIG, termination=ev.TERMINATION_CONFIG),
                  reference=ref, model=model, qualified_frames=np.array([0]))
env.object_kicks = env.reset_object_noise = env.reset_rigid = env.reset_bank = None
n = env.num_envs
env.reset(frames=0)
mass = float(model.body_mass[env.batch.layout.object_body_id])
zero = torch.zeros(n, 52, device=env.device)
for _ in range(20):
    env.step(zero, auto_reset=False)
env.push_left = torch.full((n,), 5, dtype=torch.long, device=env.device)
env.push_wrench = torch.zeros(n, 6, device=env.device)
env.push_wrench[:, 2] = 3 * mass * 9.81  # three times its weight, upwards: the cube leaves the hands at 2 g
speeds = []
for _ in range(8):
    out = env.step(zero, auto_reset=False)
    speeds.append(float(out.state.object_twist[0, 2]))
steps = np.diff([0.] + speeds)
print("vertical speed after each control", np.round(speeds, 3), "\nchange per control", np.round(steps, 3),
      "\nexpected +%.3f while pushed, %.3f afterwards" % (2 * 9.81 * .02, -9.81 * .02))
assert np.allclose(steps[1:5], 2 * 9.81 * .02, atol=.08) and np.allclose(steps[5:], -9.81 * .02, atol=.03)
# Random draws: the share of pushed controls and the sizes.
env.object_push = (.01, 1.0, .02, 5, 25)
env.push_left = None
share, force, torque = [], [], []
for _ in range(400):
    env._push_object()
    w = env.batch.training_object_wrench
    on = w.abs().sum(-1) > 0
    share.append(float(on.float().mean()))
    if on.any():
        force.append(float(w[on, :3].norm(dim=-1).max())); torque.append(float(w[on, 3:].norm(dim=-1).max()))
print("worlds", n, "pushed share %.3f" % np.mean(share[50:]), "largest force %.3f N torque %.4f N m" % (max(force), max(torque)))
print("PASS")
