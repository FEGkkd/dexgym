"""Size of the measurement errors the ground-truth-layout policy sees (DEXGYM_GT_OBS_NOISE=1, delay on, full scale).
usage (via host.sh, training environment): check_noise.py [WORLDS]"""
import os, sys
from pathlib import Path
import numpy as np
import torch
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception, _GT_DELAY_MAX

n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
p = Perception(); p.scale = p.arm_scale = 1.; assert p.config.gt_noise
q = lambda v: torch.nn.functional.normalize(v, dim=-1)
rng = torch.Generator().manual_seed(1)
pose0 = torch.cat((torch.randn(n, 3, generator=rng) * .02, q(torch.randn(n, 4, generator=rng))), -1); w = torch.randn(n, 3, generator=rng) * .5
def true(t):
    a = w * t * .02; h = a.norm(dim=-1, keepdim=True) / 2
    rot = torch.cat((a * .5 * torch.sinc(h / torch.pi), h.cos()), -1)
    pose = torch.cat((pose0[:, :3] + w * .1 * t * .02, mdp.quaternion_product(rot, pose0[:, 3:])), -1)
    z = torch.zeros(n, 40); wr = torch.zeros(n, 2, 7); wr[..., 6] = 1
    return mdp.TrackingState(z, z, wr, torch.zeros(n, 2, 6), pose, torch.cat((w * .1, w), -1), torch.zeros(n, 2, 21, 3), None, None)
state = p.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(n) * 97 + 5, true(0)); delay = p.episode(state)["gt_delay"]
deg = lambda a, b: np.degrees(mdp.log_so3(mdp.quaternion_product(a, mdp.conjugate(b))).norm(dim=-1))
mm, dg, tw, repeat, last = [], [], [], [], None
for t in range(40):
    s = p.perceive(true(t), state, torch.full((n,), t))
    if t > 12:
        late = [true(t - k).object_pose for k in range(_GT_DELAY_MAX + 1)]
        ref = torch.stack(late, 1)[torch.arange(n), delay]
        mm.append((s.object_pose - ref)[:, :3].norm(dim=-1) * 1e3); dg.append(deg(s.object_pose[:, 3:], ref[:, 3:])); tw.append((s.object_twist - true(0).object_twist).abs())
        if last is not None: repeat.append(float((s.object_history[:, 1] - last).abs().max()))
    last = s.object_history[:, 0]; state = p.advance(state, true(t + 1), torch.full((n,), t + 1), torch.zeros(n, 40))
f = lambda x: [round(float(v), 2) for v in torch.quantile(torch.cat(x).float()[:200000], torch.tensor([.5, .95]))]
print("cube error mm p50/p95", f(mm), "deg", f(dg), "| twist error m/s, rad/s", torch.cat(tw).mean(0).numpy().round(3)[[0, 3]],
      "| late episodes", round(float((delay > 0).float().mean()), 2), "| a pose keeps its noise in the history:", max(repeat) < 1e-6,
      "| finger bias + noise rad", round(float(s.finger_q.std()), 4))
