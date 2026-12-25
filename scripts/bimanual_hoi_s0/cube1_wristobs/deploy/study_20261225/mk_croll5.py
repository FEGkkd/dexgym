# croll5.py from croll4.py: the same rollout, but every world gets what the TRAINING would draw for it (ranges from the environment variables of the training run), not a fitted hand.
import os; os.chdir("/DATA/dexgym/wristobs/tmp/m2/c"); s=open("croll4.py").read()
a=s.index("# the same draws in every group"); b=s.index("torch.manual_seed(1); env.rng.manual_seed"); h=s[:a]
h=h.replace("env.command_delay = 0.; env.arm_calibration = None; env.object_push = tuple(spec[\"push\"]) if spec.get(\"push\") else None; env.object_kicks = None","env.object_kicks = None")
mid='''
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train import _start_transfer
from dexgym.tasks.direct.bimanual_hoi_s0.domain import gap_level
q = Perception(); q.scale = q.arm_scale = 1.; q.set_gap(10**6, dev); dom = DomainRandomization(); dom.gap = 1.; env.perception = q; env.domain = dom; tr = _start_transfer((8., 10., .8)); env.contact_transfer = tr; env.perception.contact_transfer = (tr, env.hand_object_geometry)
print("domain", {k: v for k, v in dom.config.to_dict().items() if v is not None}); print("sensing", {k: (v if not isinstance(v, dict) else "..") for k, v in q.config.to_dict().items() if v is not None})
hc0 = q.hand_command; hold_cmd = {}
def hand_command(state, c): z = q.finger_zero(state); read = env._state.finger_q-(0. if z is None else z); band = r(11.46); hold_cmd['load'] = torch.rad2deg(torch.minimum(torch.maximum(c, read-band), read+band)-read); return hc0(state, c)
q.hand_command = hand_command; WB = torch.zeros((n, 2, 3), device=dev); K = {k: torch.zeros(n, device=dev) for k in ('gap_at', 'gap_n', 'swap_n', 'stall_at', 'stall_n')}; opt = lambda g, k, d: g.get(k, spec.get(k, d))
t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
'''
open("croll5.py","w").write('"""croll5.py: '+"training's own random ranges, see mk_croll5.py"+'"""\n'+h[h.index("import os, sys"):]+mid+s[b:])
t=open("croll4.sh").read() if os.path.exists("croll4.sh") else open("../croll4.sh").read()
t=t.replace("croll4.py","croll5.py").replace("new1_z.args","${RUN:-new1_n1}.args").replace("|OBJECT_PUSH|FINGER_STOP","|FINGER_ROOM|ARM_SPEED|LOADED|IMITATION"); open("croll5.sh","w").write(t); print(t[-700:])
import json
for p in ("fc_46000","k8_22000"): json.dump(dict(m=128,seed=11,groups=[dict(name=p,nets=[[0,p]])]),open("tr_%s.json"%p,"w"))
