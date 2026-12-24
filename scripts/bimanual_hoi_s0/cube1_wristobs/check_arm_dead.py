"""Checks of the arm's dead time (DEXGYM_ARM_DEAD=LO,HI) in the training physics, no training: remote.sh env DEXGYM_ARM_DEAD=3,5 bash scripts/supermimic/host.sh THIS."""
import os
from pathlib import Path
import numpy as np, torch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0 import perception as P
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization

ok = lambda text, good: print('ok  ' if good else 'FAIL', text)
asset, model, reference, starts = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q']))
n = 256; env = make_physical_env(model, reference, starts, num_envs=n, device='cuda:0', horizon=60)
p = env.perception = P.Perception(); p.scale = p.arm_scale = 1.; env.domain = DomainRandomization()
starts = torch.as_tensor(env.starts, device='cuda:0'); starts = starts[starts < 600]; env.reset(starts[torch.arange(n, device='cuda:0') * 2 % len(starts)])
print('arm limits', p.config.arm_linear_speed_m_s, p.config.arm_angular_speed_rad_s, p.config.arm_lag_s, 'dead', p.config.arm_dead_steps, 'state width', P.PERCEPTION_WIDTH)
lo, hi = (int(x) for x in p.config.arm_dead_steps); g = torch.Generator('cuda:0').manual_seed(3)
first = env._state.wrist_pose.clone(); issued, used, alive = [], [], torch.ones(n, dtype=torch.bool, device='cuda:0'); real = p._late_wrist_command
def spy(state, command):
    out = real(state, command); issued.append(command.clone()); used.append(out.clone()); return out
p._late_wrist_command = spy; calls = []
for k in range(12):
    before = len(issued); r = env.step(.3 * torch.randn((n, 52), generator=g, device='cuda:0')); calls.append(len(issued) - before); alive &= ~(r.transition.terminated | r.transition.truncated) if k < 11 else True
ok(f'one call per control {set(calls)}', set(calls) == {1}); I, U = torch.stack(issued), torch.stack(used)
steps = torch.full((n,), -1, device='cuda:0')
for d in range(lo, hi + 1):
    same = torch.stack([(U[k] == I[k - d]).flatten(1).all(-1) for k in range(hi, 12)]).all(0); steps[same] = d
live = alive; share = [(steps[live] == d).float().mean().item() for d in range(lo, hi + 1)]
ok(f'every arm follows the command from {lo}..{hi} controls ago, shares {np.round(share, 2)}', bool((steps[live] >= lo).all()) and min(share) > .2)
held = torch.stack([torch.linalg.vector_norm(U[k][..., :3] - U[0][..., :3], dim=-1).amax(-1) for k in range(1, lo)]).amax() if lo > 1 else torch.zeros(())
ok(f'before the first command arrives the arm keeps its start: {1000 * float(held):.3f} mm', float(held) < 1e-6)
off = 1000 * torch.linalg.vector_norm(U[0][..., :3] - first[..., :3], dim=-1); print('     start against the true wrist, mm (calibration error of the arm):', np.round(off.quantile(torch.tensor([.5, 1.], device='cuda:0')).cpu().numpy(), 2))
p.arm_scale = 0.; env.reset(starts[torch.arange(n, device='cuda:0') * 2 % len(starts)]); issued.clear(); used.clear()
env.step(.3 * torch.randn((n, 52), generator=g, device='cuda:0')); ok('arm level 0: the newest command', bool((issued[0] == used[0]).all()))
