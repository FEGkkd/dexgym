"""check_pads.py RUN.args WORLDS: with that run's settings (and DEXGYM_FINGER_PADS from the environment), are the contact rows enough, and what does a control step cost?"""
import os, sys, time
from pathlib import Path
extra = os.environ.get("DEXGYM_FINGER_PADS")
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith("DEXGYM_") and "=" in line: k, v = line.split("=", 1); os.environ[k] = v
if extra: os.environ["DEXGYM_FINGER_PADS"] = extra
os.environ.pop("DEXGYM_CAPTURE_ARENA_GB", None)   # 24 GB, only for a training
import torch, warp as wp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0 import domain as D
_, model, reference, starts = open_cube1_scene(Path("artifacts/station_db"), "9cf0f33a/take6_heldcalm", None, Path("artifacts/cube_take6/qualify_heldcalm/rsi_qualification.json"))
n = int(sys.argv[2]); env = make_physical_env(model, reference, starts, num_envs=n, device="cuda:0", horizon=30)
env.perception = Perception(); env.perception.scale = env.perception.arm_scale = 1.; env.domain = D.DomainRandomization(); env.domain.gap = 1.
s = torch.as_tensor(env.starts, device="cuda:0"); g = torch.Generator("cuda:0").manual_seed(3); env.reset(s[torch.arange(n, device="cuda:0") * 7 % len(s)])
geom = wp.to_torch(env.batch._model.geom_friction); tip = env.batch._finger_geoms[0][0]
print("pads", D.FINGER_PADS, "condim", sorted(set(env.batch.model.geom_condim.tolist())), "cone", int(env.batch.model.opt.cone), "friction columns of a finger, mm:", [tuple(round(1e3 * float(x), 2) for x in geom[:, tip, c].aminmax()) for c in (0, 1, 2)])
peak, rows, t0 = 0, [], None
for i in range(60):
    if i == 10: torch.cuda.synchronize(); t0 = time.time()
    env.step(.3 * torch.randn((n, 52), generator=g, device="cuda:0")); f = wp.to_torch(env.batch.data.nefc); peak = max(peak, int(f.max())); rows.append(float(f.float().mean()))
torch.cuda.synchronize(); print(f"rows mean {sum(rows) / len(rows):.0f}, peak {peak} of {env.batch.constraints_per_world}; contacts peak {int(env.batch._nacon.max())} of {len(env.batch._dist)}; overflow {int((env.batch._overflow != 0).sum())}; finite {bool(torch.isfinite(env.batch.qpos).all())}; {(time.time() - t0) / 50 * 1e3:.0f} ms per control for {n} worlds")
