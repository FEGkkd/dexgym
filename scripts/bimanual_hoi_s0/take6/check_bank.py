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
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization, finger_geoms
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


def settings():
    """What the simulator's own arrays hold after a reset: the ranges a run asks for must arrive there."""
    env.rng.manual_seed(5); env.reset(env.starts[torch.zeros(n, dtype=torch.long, device=env.starts.device)]); m, model = env.batch._model, env.batch.model
    pct = lambda x: "%.2f to %.2f, median %.2f" % (float(x.min()), float(x.max()), float(x.median()))
    names = [model.geom(g).name for g in range(model.ngeom)]; palms = [g for g, x in enumerate(names) if "palm" in x and model.geom_priority[g] == 1]; fingers = list(finger_geoms(model)[0])
    f = wp.to_torch(m.geom_friction); print("palms", [names[g] for g in palms], "rows per contact", [int(model.geom_condim[g]) for g in palms], "| turning mm", pct(1e3 * f[:, palms, 1]), "| rolling mm", pct(1e3 * f[:, palms, 2]), "| fingers", sorted({int(model.geom_condim[g]) for g in fingers}), "turning mm", pct(1e3 * f[:, fingers, 1]), "| palms as the fingers in every world", bool((f[:, palms[:1], 1:] == f[:, fingers + palms, 1:]).all()))
    k = env.domain.finger_stiffness; print("stiffness left", pct(k[:, :5]), "| right", pct(k[:, 5:])); print("springs on", int((wp.to_torch(m.jnt_stiffness)[0] > 0).sum()), "joints")
    size = 1e3 * (wp.to_torch(m.geom_size)[:, env.batch.layout.object_geom_id, 0] - .025); print("block thicker per side mm (glove, block's own edges)", pct(size)); print("hand offset per axis: mm %.1f, deg %.2f" % (1e3 * env.perception.config.wrist_bias_position_m, np.degrees(env.perception.config.wrist_bias_rotation_rad) / 3 ** .5), flush=True)
    solref, solimp, frict = wp.to_torch(m.geom_solref), wp.to_torch(m.geom_solimp), wp.to_torch(m.dof_frictionloss); drawn = lambda x: x.shape[0] == n
    print("pads' time constant ms, fingers", pct(1e3 * solref[:, fingers, 0]), "| palms", pct(1e3 * solref[:, palms, 0]), "| palms equal to the fingers", bool((solref[:, palms, 0] == solref[:, fingers[:1], 0]).all()))
    print("skin at the surface, fingers", pct(solimp[:, fingers, 0]), "| palms", pct(solimp[:, palms, 0]), "| depth mm, fingers", pct(1e3 * solimp[:, fingers, 2]), "| palms", pct(1e3 * solimp[:, palms, 2]))
    joints = model.dof_jntid[np.asarray(env.batch.layout.finger_qvel)]; adr = model.jnt_qposadr[joints]; js, qs = wp.to_torch(m.jnt_stiffness)[:, joints].cpu(), wp.to_torch(m.qpos_spring)[:, adr].cpu(); base = torch.as_tensor(model.jnt_stiffness[joints]); on = base > 0
    ratio, shift = js[:, on] / base[on], torch.rad2deg(qs[:, on] - torch.as_tensor(model.qpos_spring[adr])[on]); wide = ratio.amax(0) - ratio.amin(0) > .3
    print("springs that vary", int(wide.sum()), "of", int(on.sum()), "| slope factor", pct(ratio), "| rest angle shift deg", pct(shift))
    kp = wp.to_torch(m.actuator_gainprm)[:, torch.as_tensor(np.asarray(env.batch.layout.actuator_ids).astype(np.int64)), 0]; print("joint friction, command error in deg", pct(torch.rad2deg(frict[:, torch.as_tensor(np.asarray(env.batch.layout.finger_qvel).astype(np.int64))] / kp)))
    com = 1e3 * wp.to_torch(m.body_ipos)[:, env.batch.layout.object_body_id]; print("block's centre of mass mm, x y z", *(pct(com[:, i]) for i in range(3)), "| simple body", int(model.body_simple[env.batch.layout.object_body_id]))
    zero = torch.rad2deg(env.perception.finger_zero(env.perception_state)); side = torch.arange(40, device=dev) % 4 == 1; print("zero error deg, sideways joints", pct(zero[:, side]), "| bending joints", pct(zero[:, ~side]))


settings()
if os.environ.get("ONLY_SETTINGS") == "1": sys.exit()
print("starts from the reference"); fly(False)
print("starts from the file", sys.argv[1], "" if len(sys.argv) < 4 else "kind " + sys.argv[3]); fly(True)
