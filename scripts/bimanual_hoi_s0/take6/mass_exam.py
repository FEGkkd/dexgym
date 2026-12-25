"""Many robots at once in the training physics (one card): full runs of take6 from frame 0 with the hand, the localisation and the disturbances of the
real robot.  exam.py stays the independent check in Native MuJoCo; this one has enough runs to tell two policies apart.
Conditions, --robots each (all but soft unless named: 512 robots are what fits beside a training), every policy and condition gets the same draws (start of the block, hands, sensing, pushes):
  robot     hands fitted to all robot runs of the block-turning policies (the block task's ke3w of 2026-12-25 02:13, 512 hands: skin, contact, strength, friction, zero)
  pushed    robot, and one push of 0.3 to 0.6 N for 0.3 s in each of the three parts
  soft      soft skin, strength 0.5-1.1
  weak      any skin, strength 0.3-0.6
  slippery  any skin, strength 0.5-1.5, friction 0.20-0.35
Block starts up to 8 mm and 9 deg off, hands up to 3 mm per axis off where the arms believe them, 60 Hz localisation without losses.
"ok": reached the end without being lost, at most 30 deg off (chris's rule).  usage (mass.sh does it): mass_exam.py OUT.json ACTOR...
"""
import argparse, json, os, time
from dataclasses import replace
from pathlib import Path

for k in ("DEXGYM_RESET_BANK", "DEXGYM_RESET_RIGID", "DEXGYM_GAP_RAMP"):
    os.environ.pop(k, None)
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.contact_transfer import ContactTransfer
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import MonitoredPenetrationConfig, START_HOLD
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract

FIT = np.load(os.environ.get("HANDS", "artifacts/cube_take6/hands/fitted_ke3w.npz"))  # hands fitted to the robot's recordings
CONDITIONS = dict(robot=dict(fit=1), pushed=dict(fit=1, push=1),
                  soft=dict(hard=(0, 0), closer=(0, 0), stiff=(.5, 1.1), mu=(.3, .5)),
                  weak=dict(hard=(0, 1), closer=(0, 3), stiff=(.3, .6), mu=(.3, .5)),
                  slippery=dict(hard=(0, 1), closer=(0, 3), stiff=(.5, 1.5), mu=(.2, .35)))
PLAIN = os.environ.get("PLAIN") == "1"  # check of the exam itself: the hand of version 1's training, errors of hand and arms off
PARTS = ((20, 410), (430, 780), (800, 1230))
p = argparse.ArgumentParser()
p.add_argument("output", type=Path)
p.add_argument("actors", nargs="+", type=Path)
p.add_argument("--robots", type=int, default=128)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--conditions", nargs="+", default=["robot", "pushed", "weak", "slippery"])
p.add_argument("--spread", action="store_true", help="start all along the clip and say how many still hold the block 25, 50, 100, 200 controls later")
p.add_argument("--zero", action="store_true", help="no policy: the reference alone (the actor file only gives the action scales)")
a = p.parse_args()
# A clip with its own clock (pace_reference.py): the pushes come at the same places of the motion, and losses are counted there.
pace = Path(os.environ["Q"]).parents[1] / f"pace_{os.environ['CLIP'].split('/')[1]}.npy"
pace = np.load(pace) if pace.exists() else None
here = (lambda k: k) if pace is None else (lambda k: np.rint(np.interp(k, np.arange(len(pace)), pace)).astype(int))
began, dev, m = time.time(), "cuda:0", a.robots
groups = [(i, c) for i in range(len(a.actors)) for c in a.conditions]
G, n = len(groups), len(groups) * m
_, model, reference, starts = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
loaded = [load_v1g_actor(x) for x in a.actors]
actors, L = [x.to(dev).eval() for x, _ in loaded], reference.num_states
env = make_physical_env(model, reference, starts, num_envs=n, device=dev, horizon=L - 1 if not a.spread else 215, termination_config=MonitoredPenetrationConfig(),
                        action_config=action_scales_for_saved_contract(loaded[0][1]["physical_identity"]["action"]))
env.contact_guidance = lambda *args, **kwargs: None
env.reset_rigid = env.arm_calibration = env.object_push = env.object_kicks = None
env.command_delay = 0.

t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
rng = np.random.default_rng([20261225, a.seed])
tile = lambda f: t(np.concatenate([f(CONDITIONS[c]) for _, c in groups]))
u = {k: rng.random((m, w)) for k, w in dict(mu=10, stiff=10, hard=1, closer=1, start=2, offset=6).items()}
pick = rng.permutation(len(FIT["hard"]))[:m]
fitted = dict(mu=FIT["mu"], stiff=FIT["strength"], hard=FIT["hard"][:, None], closer=FIT["closer"][:, None])
between = lambda key: tile(lambda c: fitted[key][pick] if "fit" in c else c[key][0] + (c[key][1] - c[key][0]) * u[key])
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
measured = json.loads(Path("scripts/bimanual_hoi_s0/cube1_wristobs/deploy/measured_hand.json").read_text())
friction, strength, hard, closer = between("mu") / .7, between("stiff"), between("hard")[:, 0], between("closer")
joint_friction = tile(lambda c: np.radians(np.maximum(measured["friction_deg"], .6) * (FIT["kfr"][pick][:, None] if "fit" in c else np.full((m, 1), 1.35))))
some = rng.normal(size=(m, 40)) * np.minimum(measured["zero_sd_deg"], 1.)
zero = (not PLAIN) * tile(lambda c: np.radians(FIT["zero"][pick] if "fit" in c else some))
offset = (not PLAIN) * t(np.tile(.003 * (2 * u["offset"].reshape(m, 2, 3) - 1), (G, 1, 1)))
axis = unit(rng.normal(size=(m, 2, 3)))
pose = np.asarray(reference.object_pose_ref[0], float)
first_pose = t(np.tile(np.c_[pose[:3] + axis[:, 0] * .008 * u["start"][:, :1],
                             (Rot.from_rotvec(axis[:, 1] * np.radians(9) * u["start"][:, 1:]) * Rot.from_quat(pose[3:])).as_quat()], (G, 1)))
frames0 = np.zeros(m, int) if not a.spread else env.starts.cpu().numpy()[np.linspace(0, len(env.starts) - 1, m).astype(int)]
if a.spread:
    first_pose = t(np.tile(reference.object_pose_ref[frames0], (G, 1)))
push_at = torch.as_tensor(np.tile(here(np.stack([rng.integers(*x, size=m) for x in PARTS], 1)), (G, 1)), device=dev)
forces = unit(np.random.default_rng([7, a.seed]).normal(size=(m, 3, 3))) * np.random.default_rng([8, a.seed]).uniform(.3, .6, (m, 3, 1))
push_force = tile(lambda c: c.get("push", 0) * forces)

r = np.radians
c0 = Perception().config
env.domain = domain = DomainRandomization(replace(DomainRandomization().config, **({} if PLAIN else dict(finger_grip=(1., 1., 1.))), mass=.05, damping=.1, **({} if PLAIN else dict(block_edges_mm=(-.1, 0., -.2, 0.)))))
domain.gap = 1.
domain_reset = domain.reset


def reset_domain(env_, mask, frames=None):
    domain_reset(env_, mask, frames)
    if PLAIN:
        domain.factors[:, 0] = friction.mean(-1)
        return env_.batch.set_domain(domain.factors, **domain.hand())
    domain.finger_friction, domain.joint_friction, domain.finger_stiffness, domain.skin_hardness = friction, joint_friction, strength, hard
    domain.spring, domain.block_edges, domain.factors[:, 0] = torch.zeros((n, 24), device=dev), 2. * closer.expand(n, 2), friction.mean(-1)
    env_.batch.set_domain(domain.factors, **domain.hand())
    env_.batch.set_block_edges(domain.block_edges, 2. * domain.config.glove_mm[1])


domain.reset = reset_domain
env.perception = sense = Perception(replace(
    c0, object_position_sigma_m=.0004, object_rotation_sigma_rad=r(.6), object_position_bias_m=.002, object_rotation_bias_rad=r(1.5), finger_bias_rad=0.,
    finger_offset_rad=0., finger_zero_deg=(-1., 1.), finger_lag_s=(.005, .04), action_mask=None, wrist_bias_position_m=.002, wrist_bias_rotation_rad=r(.5),
    arm_spread=.15, gt_object_delay=(1., 2., 1.), vision=replace(c0.vision, period_steps=(1., 1.), drift_position_m=.0005, drift_rotation_rad=r(.7),
                                                               loss_probability=0., bad_frame_probability=0., spin_error=(0., 0., 1.5))))
sense.scale = sense.arm_scale = 1.
sense.set_gap(10, dev)
env.contact_transfer = still = ContactTransfer(start_translation_m=0., start_rotation_deg=0., start_noise_probability=0., wrist_spread_m_per_side=0.)
sense.contact_transfer = (still, env.hand_object_geometry)
sense.finger_zero = lambda state: zero
sense_episode, hand_command, band = sense.episode, sense.hand_command, r(11.46)


def episode(state):
    d = sense_episode(state)
    d["wrist_position_bias"] = offset
    return d


def limited_command(state, command):  # the hand controller of the robot keeps the command within 0.2 rad of the measured angle
    read = env._state.finger_q - zero
    return hand_command(state, torch.minimum(torch.maximum(command, read - band), read + band))


sense.episode, sense.hand_command = episode, limited_command
env._perturbed_object_pose = lambda pose, noise=None, frames=None: first_pose.to(pose.dtype)
for name in ("rand", "randn", "randint"):  # the same draws in every group
    def shared(*args, _draw=getattr(torch, name), **kwargs):
        x = _draw(*args, **kwargs)
        return x[:m].repeat(G, *([1] * (x.ndim - 1))) if kwargs.get("generator") is env.rng and x.ndim and x.shape[0] == n else x
    setattr(torch, name, shared)

env.rng.manual_seed(a.seed)
with torch.inference_mode():
    obs = env.reset(torch.as_tensor(np.tile(frames0, G), dtype=torch.long, device=dev))
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    good, at, why, trace = ~alive, torch.full((n,), -1, device=dev), torch.zeros(n, dtype=torch.long, device=dev), []
    acts = []
    print("ready", round(time.time() - began), "s,", n, "robots", flush=True)
    for k in range(L - 1 + START_HOLD if not a.spread else 215):
        cursor = env.progress.cursor
        on = alive[:, None] & (cursor[:, None] >= push_at) & (cursor[:, None] < push_at + 15)
        env.batch.training_object_wrench[:, :3] = (push_force * on[..., None]).sum(1)
        action = torch.cat([actors[i].simulation_action(obs[g * m:g * m + m]) for g, (i, _) in enumerate(groups)]) * (not a.zero)
        out = env.step(action)
        obs, mm, deg = out.observation, 1e3 * out.error[0], torch.rad2deg(out.error[1])
        done, fail = alive & out.transition.done, alive & out.transition.failure
        at = torch.where(fail, cursor, at)
        why = torch.where(fail, torch.where(out.dropped, 1, torch.where(out.action.command_infeasible, 2, 3)), why)
        good |= done & ~fail & (deg <= 30)
        if k % 5 == 0:   # block error, each wrist's error, and how far the block sits from its reference pose in each hand
            x, w, wr, ow = out.state, out.state.wrist_pose, out.goal.wrist_pose, out.goal.object_pose
            turn = lambda p, q: torch.rad2deg(2 * torch.acos((p * q).sum(-1).abs().clamp(max=1.)))
            inhand = lambda h, o: mdp.quaternion_product(h[..., 3:] * h.new_tensor([-1, -1, -1, 1]), o[:, None, 3:].expand(-1, 2, -1))
            row = torch.cat((mm[:, None], deg[:, None], 1e3 * (w[..., :3] - wr[..., :3]).norm(dim=-1), turn(w[..., 3:], wr[..., 3:]),
                             turn(inhand(w, x.object_pose), inhand(wr, ow))), -1)
            trace.append(torch.where(alive[:, None], row, torch.nan).float())
            acts.append((100 * action).round().to(torch.int8))   # the policy's output, 100 = at its limit: 40 fingers (14.3 deg), wrists 6 + 6 (25 mm, 15 deg)
        alive = alive & ~done
        if not bool(alive.any()):
            break
trace = torch.stack(trace, 1).cpu().numpy()   # robots, samples, (block mm, deg, wrists mm L R, wrists deg L R, block in hand deg L R); sample k is control 5k-10
good, at, why = good.cpu().numpy(), at.cpu().numpy(), why.cpu().numpy()
a.output.parent.mkdir(parents=True, exist_ok=True)
if a.spread:
    for g, (i, c) in enumerate(groups):
        lived = np.where(at[g * m:g * m + m] < 0, 999, at[g * m:g * m + m] - frames0)
        parts = np.searchsorted(here(np.array([427, 795])), frames0, side="right")
        print("SPREAD", os.environ["REF"], "zero" if a.zero else a.actors[i].parent.name + "/" + a.actors[i].name, c, "| still held after 25/50/100/200 controls, starts in left alone, both, right alone:",
              *[[round(100 * float((lived[parts == q] > k).mean())) for k in (25, 50, 100, 200)] for q in range(3)], "% of", np.bincount(parts, minlength=3).tolist(), flush=True)
    raise SystemExit
EDGES = [*here(np.array([0, 150, 427, 795])), 10 ** 6]
rows = []
for g, (i, c) in enumerate(groups):
    s = slice(g * m, g * m + m)
    lost = at[s][at[s] >= 0]
    parts = [int(((lost >= lo) & (lost < hi)).sum()) for lo, hi in zip(EDGES, EDGES[1:])]
    e = trace[s][good[s]]
    rows.append(dict(actor=str(a.actors[i]), condition=c, ok=int(good[s].sum()), n=m, lost=parts, stop_or_drop=int((why[s] == 1).sum()),
                     mm=float(np.nanmedian(e[..., 0])) if len(e) else None, deg=float(np.nanmedian(e[..., 1])) if len(e) else None,
                     good=good[s].astype(int).tolist(), at=at[s].tolist()))
a.output.write_text(json.dumps(dict(seed=a.seed, rows=rows)) + "\n")
if "hand_role" in env.ref: np.save(a.output.parent.parent / ("roles_" + os.environ["REF"] + ".npy"), env.ref["hand_role"].cpu().numpy())   # for the robot-side bundle (twoarm.sh)
np.savez_compressed(a.output.with_suffix(".npz"), trace=trace.astype(np.float16), good=good, at=at, why=why, action=torch.stack(acts, 1).cpu().numpy())
for i, x in enumerate(a.actors):
    mine = [w for w in rows if w["actor"] == str(x)]
    print(f"MASS {x.parent.name}/{x.name.split('.')[0]} s{a.seed} | " + " | ".join(f"{w['condition']} {w['ok']}/{m} {w['lost']}" for w in mine)
          + f" | {np.mean([w['mm'] or np.nan for w in mine]):.1f} mm {np.mean([w['deg'] or np.nan for w in mine]):.1f} deg | {round(time.time() - began)} s", flush=True)
