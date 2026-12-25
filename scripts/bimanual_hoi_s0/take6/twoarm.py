"""See twoarm.sh.  Runs the block task's robot-side tools of ../cube1_wristobs/deploy on a take6 policy."""
import json, runpy, sys
from pathlib import Path

import numpy as np

deploy = Path(__file__).resolve().parents[1] / "cube1_wristobs/deploy"
what, args = sys.argv[1], sys.argv[2:]
sys.path.insert(0, str(deploy))
sys.path.append("/DATA/dexgym/easy3/screen/pylib")  # yaml
if what == "reach":  # the reference itself as the recorded wrist commands, through the real arm controller (deploy/place.py)
    z = np.load(args[0])
    out = Path("artifacts/cube_take6/reach") / Path(args[0]).stem
    out.mkdir(parents=True, exist_ok=True)
    w = z["wrist_ref"]
    np.save(out / "path.npy", np.concatenate((np.arange(len(w))[:, None] / 50, w.reshape(len(w), 14)), 1))
    places = json.loads(args[1])
    sys.argv = ["place.py", args[0], str(out / "path.npy"), str(min(2, len(places))), args[1], *args[2:]]
    source = (deploy / "place.py").read_text().replace("/DATA/dexgym/wristobs/tmp/place/", "/DATA/dexgym/take6/tmp/place/")
    __file__ = str(deploy / "place.py")
    exec(compile(source, __file__, "exec"))  # in this module, so that its workers find its functions
else:
    if what == "places":
        deploy = Path(__file__).resolve().parent
    if what == "check_sim":
        args[-1] = Path(args[-1]).read_text()
    sys.argv = [what, *args]
    if what == "check_sim" and ('"slips"' in args[-1] or '"turn"' in args[-1]):
        # Case field "turn" = [left, right] deg about the wrist's own axes: how the hands really sit on the arms, unknown to controller and policy (sim_align/check_sim_hold.patch, hands sa1).
        # Case field "slips" = [events per s and finger, shortest, longest (s), lowest, highest friction factor]: a finger loses its hold for a moment, on a face as on an edge
        # (chris, 2026-12-25 20:01).  The block task adds it to its own copy of the simulator in the same way (deploy/study_20261225/mkslip.py), there for 20 s, here for 45.
        __file__ = str(deploy / "check_sim.py")
        source, tick = Path(__file__).read_text(), "    def tick(X, fc): tick0(X, fc); feedback(); pictures()\n"
        pads = "    if j.get('tors'):"
        assert source.count(tick) == source.count(pads) == 1
        source = source.replace(pads, """    if j.get('turn') is not None:
        for n, x in zip(('l_wrist', 'r_wrist'), j['turn']): k = p.m.body(n).id; p.m.body_quat[k] = (Rot.from_quat(p.m.body_quat[k][[1, 2, 3, 0]])*Rot.from_rotvec(np.radians(x))).as_quat()[[3, 0, 1, 2]]
""" + pads)
        exec(compile(source.replace(tick, """    if j.get('slips'):
        sr = np.random.default_rng([j['seed'], 99]); rate, d0_, d1_, f0_, f1_ = j['slips']; fing = [[g for g in range(p.m.ngeom) if p.m.geom_priority[g] == 1 and (mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith(f'{x}_finger{i}_')] for x in 'lr' for i in range(1, 6)]; assert all(fing)
        hold0 = [p.m.geom_friction[G, 0].copy() for G in fing]; plan = [sorted((t, t+sr.uniform(d0_, d1_), sr.uniform(f0_, f1_)) for t in sr.uniform(0, 45, sr.poisson(45*rate))) for _ in fing]
    def slips():
        if j.get('slips') and run0[0] is not None:
            for G, h, q in zip(fing, hold0, plan): p.m.geom_friction[G, 0] = h*min([f for a, b, f in q if a <= L.t-run0[0] < b], default=1.)
    def tick(X, fc): slips(); tick0(X, fc); feedback(); pictures()
"""), __file__, "exec"))
    else:
        runpy.run_path(str(deploy / f"{what}.py"), run_name="__main__")
