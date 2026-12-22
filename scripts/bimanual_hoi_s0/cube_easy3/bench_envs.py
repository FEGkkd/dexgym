"""Collection speed and GPU memory of the training simulator for several environment counts (no learner)."""
import gc, os, sys, time
from pathlib import Path

import torch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import ACTION_SCALES, REWARD_CONFIG, TERMINATION_CONFIG

asset, model, ref, starts = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
free0 = torch.cuda.mem_get_info()[0]
for n in map(int, sys.argv[1:]):
    env = make_physical_env(model, ref, starts, num_envs=n, device="cuda:0", reward_config=REWARD_CONFIG,
                            termination_config=TERMINATION_CONFIG, action_config=ACTION_SCALES, fused_remote_contacts=True)
    env.reset()
    act = torch.zeros(n, 52, device="cuda:0")
    for _ in range(40):
        env.step(act)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(100):
        env.step(act)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 100
    print(f"ENVS {n} step {dt*1e3:.1f} ms {n/dt/1e3:.0f}k steps/s memory {(free0-torch.cuda.mem_get_info()[0])/2**30:.1f} GB", flush=True)
    del env; gc.collect(); torch.cuda.empty_cache()
