"""Digest of the unchanged 817-column path: run it with two checkouts and compare the printed lines.

Collects with random actions, noise, delay and arm model on, and digests observations, memory and the sensing state.
usage (via host.sh of either checkout, candidate 3 environment): check_old_layout.py [CONTROLS]
"""
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import task_adapter as T
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env

controls = int(sys.argv[1]) if len(sys.argv) > 1 else 60
asset, model, ref, starts = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
digest = sha256()
for start in (0, int(starts[len(starts) // 2])):
    env = _make_env(model, ref, starts, "cpu", ref.control_intervals - start, reward_config=REWARD_CONFIG,
                    action_config=mdp.FilteredActionScales(action_ema_alpha=.3, wrist_ema_alpha=.2))
    env.perception.scale = env.perception.arm_scale = 1.
    env.rng.manual_seed(5)
    obs = env.reset(frames=start)
    rng = torch.Generator().manual_seed(7)
    for _ in range(controls):
        memory = T.task_memory(env.progress, env.history)
        memory[T.PERCEPTION_KEY] = env.perception_state
        for x in (obs, T.pack_memory(memory)):
            digest.update(x.numpy().tobytes())
        out = env.step(.6 * torch.rand((1, 52), generator=rng) - .3, auto_reset=False)
        obs = out.observation
        if bool(out.transition.done[0]):
            break
print("OLD LAYOUT", obs.shape[-1], T.MEMORY_DIM, digest.hexdigest(), flush=True)
