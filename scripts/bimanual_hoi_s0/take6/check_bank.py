"""A file of start states (DEXGYM_RESET_BANK) in the training physics with all gaps on, no training: check_bank.py BANK.npz ACTOR.actor.pt [KIND].  check_bank.sh does it with the settings of a run.
The states must arrive unchanged and not fly apart, and there must be something to learn from them: how many a policy still holds after 2 and 4 s, against starts from the reference in the same frames."""
import os, sys
from pathlib import Path
import numpy as np, torch, warp as wp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import MonitoredPenetrationConfig

n, dev, KEYS = 512, "cuda:0", ("frame", "q", "qd", "wrist", "wrist_twist", "obj", "obj_twist")
limit = float(os.environ.get("ROT_LIMIT", 35)); os.environ.pop("DEXGYM_RESET_BANK", None)
z = np.load(sys.argv[1]); keep = np.ones(len(z["frame"]), bool) if len(sys.argv) < 4 else z["kind"] == int(sys.argv[3])
actor, saved = load_v1g_actor(Path(sys.argv[2])); actor = actor.to(dev).eval()
_, model, reference, starts = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
env = make_physical_env(model, reference, starts, num_envs=n, device=dev, horizon=220, termination_config=MonitoredPenetrationConfig(rotation_rad=float(np.radians(limit))),
                        action_config=action_scales_for_saved_contract(saved["physical_identity"]["action"]))
env.perception = Perception(); env.perception.scale = env.perception.arm_scale = 1.; env.domain = DomainRandomization(); env.domain.gap = 1.; env.perception.set_gap(10, dev)


@torch.inference_mode()
def fly(bank, controls=200):
    g = torch.Generator(dev).manual_seed(5); env.rng.manual_seed(5); env.reset_bank_probability = 0.
    low, high = int(z["frame"][keep].min()), int(z["frame"][keep].max()); focus = env.starts[(env.starts >= low) & (env.starts <= high)]
    if bank:
        env.reset_bank = {k: torch.as_tensor(z[k][keep], device=dev) for k in KEYS}; env.reset_bank["frame"] = env.reset_bank["frame"].long(); env.reset_bank_probability = 1.
    obs = env.reset(focus[torch.randint(len(focus), (n,), generator=g, device=dev)]); s = env._state; begin = s.object_pose.clone(); out = {}
    if bank:
        b = env.reset_bank; print(f"  {len(b['frame'])} of {int(keep.sum())} states begin at a frame that training allows")
        print("  states arrive unchanged: largest difference %.1e" % float((begin[:, None] - b["obj"][None]).abs().amax(-1).amin(1).max()))
    alive, lost_at, peak, over, why = torch.ones(n, dtype=torch.bool, device=dev), torch.full((n,), 999, device=dev), 0, 0, {}
    for k in range(controls):
        e = env.step(actor.simulation_action(obs)); obs = e.observation; mm, deg = 1e3 * e.error[0], torch.rad2deg(e.error[1])
        if k == 0: first = (mm.clone(), deg.clone())
        if k == 2: jump = (1e3 * (e.state.object_pose[:, :3] - begin[:, :3]).norm(dim=-1))[alive]
        peak, over = max(peak, int(wp.to_torch(env.batch.data.nefc).max())), over + int(e.contacts.overflow.sum())
        fail = alive & e.transition.failure
        for name, m in (("dropped", e.dropped), ("no wrist command", e.action.command_infeasible & ~e.dropped), ("off the reference", ~e.dropped & ~e.action.command_infeasible)): why[name] = why.get(name, 0) + int((fail & m).sum())
        lost_at = torch.where(fail, k, lost_at); alive &= ~e.transition.done
        if k in (99, 199): out[k] = (100 * (lost_at > k).float().mean().item(), float(mm[alive].median()), float(deg[alive].median()))
    print(f"  frames {low}-{high}: begin {first[0].median():.1f} mm, {first[1].median():.1f} deg off | lost within 0.2 s {100 * (lost_at < 10).float().mean():.1f} % | held after 2 s {out[99][0]:.0f} % ({out[99][1]:.1f} mm, {out[99][2]:.1f} deg), after 4 s {out[199][0]:.0f} % ({out[199][1]:.1f} mm, {out[199][2]:.1f} deg)"
          f" | block moved in 3 controls: median {jump.median():.1f}, most {jump.max():.1f} mm | constraint rows at most {peak}, overflow {over} | why {why}", flush=True)


print("starts from the reference"); fly(False)
print("starts from the file", sys.argv[1], "" if len(sys.argv) < 4 else "kind " + sys.argv[3]); fly(True)
