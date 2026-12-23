"""Sizes and timing of the live-tracking cube model (DEXGYM_VISION_CUBE=1) without physics: 3000 episodes of 400 controls.
usage (after env.sh with TRAJ=new1): DEXGYM_GT_OBJECT_DELAY=2,8,1 check_vision.py
"""
import json
import torch
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp, perception as P

n, steps = 3000, 400
torch.manual_seed(0)
unit = torch.tensor([0., 0., 0., 1.])


def state(k):  # the cube moves 1 mm per control along x: the distance behind tells the age of the pose; wrists at the origin
    cube = torch.cat((torch.tensor([1e-3 * k, 0., 0.]), unit)).expand(n, 7)
    wrist = torch.cat((torch.zeros(3), unit)).expand(n, 2, 7)
    return mdp.TrackingState(torch.zeros(n, 40), torch.zeros(n, 40), wrist, torch.zeros(n, 2, 6), cube, torch.zeros(n, 6),
                             torch.zeros(n, 42, 3), None)


def rollout(config):
    model = P.Perception(config)
    model.scale = 1.
    s = model.reset(None, torch.ones(n, dtype=torch.bool), torch.arange(1, n + 1), state(0))
    seen = []
    for k in range(1, steps):
        s = model.advance(s, state(k), torch.full((n,), k), torch.zeros(n, 40))
        seen.append(model.perceive(state(k), s, torch.full((n,), k)).object_in_wrist[:, 0, 0])
    return torch.stack(seen, 1), model.episode(s)["gt_delay"]


from dataclasses import replace
c = P.PerceptionConfig()
quiet = replace(c, object_position_sigma_m=0., object_position_bias_m=0., object_rotation_sigma_rad=0., object_rotation_bias_rad=0.,
                wrist_position_sigma_m=0., wrist_rotation_sigma_rad=0., vision=replace(c.vision, drift_position_m=0., drift_rotation_rad=0.))
clean, delay = rollout(quiet)
noisy, _ = rollout(c)
k = torch.arange(1, steps)
age = (k - 1e3 * clean[..., 0])[:, 30:]
q = lambda x, p=(.5, .9, .95, .99): [round(float(v), 2) for v in torch.quantile(x.flatten()[::7].float(), torch.tensor(p))]
fresh = (clean[:, 1:, 0] - clean[:, :-1, 0]).abs() > 1e-5
e = 1e3 * (noisy[..., :3] - clean[..., :3])
turn = torch.rad2deg(mdp.log_so3(noisy[..., 3:]))
v = e - e.mean(1, keepdim=True)
corr = {lag: round(float((v[:, lag:] * v[:, :v.shape[1] - lag]).mean() / (v * v).mean()), 2) for lag in (1, 2, 3, 5, 8, 12, 20, 35)}
print(json.dumps(dict(position_mm=q(e.norm(dim=-1)), rotation_deg=q(turn.norm(dim=-1)), correlation=corr,
    new_pose_hz=round(50 * float(fresh.float().mean()), 1), delay_controls=q(delay, (0., .5, 1.)),
    age_ms_p5_50_90_99_max=[round(20 * float(x)) for x in torch.quantile(age.flatten()[::7], torch.tensor([.05, .5, .9, .99, 1.]))]), indent=1))
