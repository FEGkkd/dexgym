"""Checks of DEXGYM_FINGER_STOP in the training environment, no training. Run like check_gaps.py on card 1 (tmp/chk_stop.sh)."""
import os, sys
if os.environ.get('DEXGYM_SRC'): sys.path.insert(0, os.environ['DEXGYM_SRC'])
from math import radians
from pathlib import Path
import torch
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
ok = lambda t, c: print('ok  ' if c else 'FAIL', t); D = 'cuda:0'; q = torch.zeros(6, 40, device=D); a = q.clone(); b = q.clone(); z = q.clone()
a[1, 5] = radians(40.); a[2, 5] = radians(10.); b[2, 5] = radians(-11.); a[3, 5] = radians(15.); a[4, 5] = radians(19.); b[4, 5] = radians(-2.5); z[5, 4] = radians(3.); b[5, 4] = radians(3.)
s, c = mdp.finger_stop(a, b, q, z); print('stopped', s.tolist(), 'cost', [round(x, 3) for x in c.tolist()])
ok('at rest free; 40 deg ahead of a still finger is no stop (the robot cuts the command to 17.2 deg) but costs; pushed 11 deg away from a 10 deg command: stop; 15 deg: small cost; 17.2 deg cut + 2.5 deg pushed: no stop yet; the zero does not count', s.tolist() == [False, False, True, False, False, False] and c[0] == 0 and c[1] > c[2] > c[3] > 0 and c[5] == 0)
asset, model, reference, starts = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q']))
n = 256; env = make_physical_env(model, reference, starts, num_envs=n, device=D, horizon=200); env.perception = Perception(); env.perception.scale = env.perception.arm_scale = 1.; env.domain = DomainRandomization(); env.reset()
g = torch.Generator(D).manual_seed(3); stops = ends = 0; worst = 0.; same = True; moved = 0.
for k in range(150):
    before = env._state.finger_q.clone(); zero = env.perception.finger_zero(env.perception_state); r = env.step((.6*torch.randn((n, 52), generator=g, device=D)).clamp(-1, 1), auto_reset=True)
    cmd, now = r.action.issued.finger_q, r.state.finger_q; s, c = mdp.finger_stop(cmd, now, before, zero); moved = max(moved, float((now-before).abs().max()))
    free = r.reward if hasattr(r, 'reward') else r.scores; parts = free.object_tracking + free.hand_tracking; stops += int(s.sum()); ends += int((s & r.transition.failure).sum()); worst = max(worst, float(c.max()))
print('stops', stops, 'of them ended as failure', ends, 'largest cost %.3f' % worst, 'largest finger move in a control %.1f deg' % (moved*57.3))
ok('every stop in the running simulator ends the attempt as a failure', stops > 0 and stops == ends); ok('the angles before the control are the old ones, not the new', moved > 0)
