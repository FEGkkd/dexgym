"""twoarm_gaps.py CASES.json UNTIL OUT.json KEY...: the same two-arm tries (hands, seeds, starts) with one gap to the training taken away at a time; tries end at control UNTIL.
KEY: base (nothing), ideal (all of them), hard_early (hard = the skin alone, early = the thicker fingers alone), box (the block larger instead of the fingers thicker, as the training does it), strength, friction, joint_friction, offset (hand position and finger zero), vision, arm_delay;
for the hands sa1 (2026-12-26) also turn (hands sit straight on the arms), slips (no slipping), pads (no resistance to turning and rolling), no_roll, no_spin (one of the two), half_pads, half_friction (joint friction halved, as the hands mjs had it),
thicker (contact begins 0.57 mm earlier per side, as with mjs)"""
import copy, json, sys
from pathlib import Path

cases, until, out, *keys = sys.argv[1:]
K = json.loads((Path(__file__).resolve().parents[1] / "cube1_wristobs/deploy/measured_hand.json").read_text())
one = "hard_early strength friction joint_friction offset vision arm_delay".split()


def off(j, k):
    if k == "hard_early": j["skin"], j["glove"] = [.1, 3.], [0., 0.]
    elif k == "hard": j["skin"] = [.1, 3.]
    elif k == "early": j["glove"] = [0., 0.]
    elif k == "box": j["size"] = [round(x + 2 * j["glove"][0], 2) for x in j["size"]]; j["glove"] = [0., 0.]
    elif k == "strength": j["hkp"] = [1.] * len(j["hkp"])
    elif k == "friction": j["mu"] = .5; j["by_name"] = {a: [.5, 0] for a in j["by_name"]}
    elif k == "joint_friction": j["hfric"] = [.05] * len(j["hfric"])
    elif k == "offset": j["arm_mm"] = j["correct"]["hands_mm"]; j["zero"] = [round(float(z), 2) for z in K["zero_deg"]]
    elif k == "vision": j["noise"], j["age_ms"] = 0, [30, 31]
    elif k == "arm_delay": j["slow"] = 0.
    elif k in ("turn", "slips"): j.pop(k, None)
    elif k == "pads": j["tors"] = 0
    elif k == "no_roll": j["tors"] = [j["tors"][0], 0.]
    elif k == "no_spin": j["tors"] = [0.0001, j["tors"][1]]
    elif k == "half_pads": j["tors"] = [round(x / 2, 5) for x in j["tors"]]
    elif k == "half_friction": j["hfric"] = [round(x / 2, 2) for x in j["hfric"]]
    elif k == "thicker": j["glove"] = [round(x + .57, 2) for x in j["glove"]]
    elif k != "base": raise SystemExit(f"{k}?")


J = []
for k in keys:
    for case in json.loads(Path(cases).read_text()):
        j = copy.deepcopy(case)
        for x in one if k == "ideal" else [k]:
            off(j, x)
        J.append(dict(j, name=f"{k}__{j['name']}", until=int(until)))
Path(out).write_text(json.dumps(J))
print(len(J), "cases")
