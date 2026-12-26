"""The object's points in policy and value network (DEXGYM_OBJECT_POINTS): placement, first step unchanged, gradient, checkpoint, robot code."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HEAD = """
import sys, json, copy, numpy as np, torch
import torch.nn.functional as F
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import object_points as op, online_observation as oo
half = np.array([.024, .025, .049]); corner = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
faces = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
P = op.surface_points(corner, faces, 256)
torch.manual_seed(1)
def pose(n, *shape):
    q = torch.randn(n, *shape, 4); return torch.cat((.2 * torch.randn(n, *shape, 3), q / q.norm(dim=-1, keepdim=True)), -1)
def observe(n):
    f = mdp.WRIST_FUTURE_FRAMES
    state = mdp.TrackingState(torch.randn(n, 40), torch.randn(n, 40), pose(n, 2), torch.randn(n, 2, 6), pose(n), torch.randn(n, 6), torch.randn(n, 2, 21, 3),
                              object_in_wrist=pose(n, mdp.CAMERA_HISTORY, 2))
    goal = mdp.TrackingGoal(torch.randn(n, 40), pose(n, 2), pose(n), torch.randn(n, 6), torch.randn(n, 2, 21, 3), preview=(torch.randn(n, f, 40), pose(n, f, 2), pose(n, f)))
    history = mdp.ActionHistory(mdp.Command(torch.randn(n, 40), pose(n, 2)), torch.randn(n, 2, 6), torch.randn(n, 52), torch.randn(n, 52), torch.randn(n, 52 * mdp.WRIST_OLDER_ACTIONS))
    return state, mdp.observation(state, goal, history, torch.tensor([0., 0., -9.8]), include_surface_geometry=False)
def acting(net):  # as after some training
    net.object_points.points.copy_(torch.from_numpy(P)); torch.nn.init.normal_(net.object_points.enter.weight, std=.02); net.object_points.middle.normal_(); net.object_points.scale.uniform_(1., 9.); return net
"""
CASES = {
    "points": """
distance = np.abs(P) - half
assert P.shape == (256, 3) and np.abs(distance.max(1)).max() < 1e-6 and np.array_equal(P, op.surface_points(corner, faces, 256))
for axis in range(3):
    for side in (-1, 1): assert (np.abs(P[:, axis] - side * half[axis]) < 1e-6).sum() > 15
gap = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(256); assert gap.min() > .006, gap.min()
""",
    "placed": """
net = acting(oo.V1GActor()); state, obs = observe(5); assert obs.shape == (5, 1199)
seen = state.object_in_wrist[:, 0]  # the newest measurement, left and right wrist
want = (mdp.rotate(seen[:, :, None, 3:], torch.from_numpy(P).expand(5, 2, 256, 3)) + seen[:, :, None, :3]) / .05
torch.testing.assert_close(net.object_points.placed(obs), want, rtol=0, atol=1e-5)
""",
    "warm_start": """
base = {k: v for k, v in oo.V1GActor(0).state_dict().items()}; critic = {k: v for k, v in oo.V1GCritic().state_dict().items() if not k.startswith("object_points.")}
base["norm.mean"], base["norm.var"] = torch.randn(1199), torch.rand(1199) + .1; critic["norm.mean"] = torch.randn(1199)
old = {}
for name, state, build in (("actor", base, lambda: oo.V1GActor(0)), ("critic", critic, None)):
    if build: plain = build(); plain.load_state_dict(state)
    else: plain = oo.V1GCritic(); plain.object_points = None; plain.load_state_dict(state)
    opt = torch.optim.AdamW(plain.parameters(), lr=1e-4, weight_decay=0.); plain(torch.randn(8, 1199)).square().sum().backward(); opt.step(); old[name] = (plain, opt)
modules = {k: copy.deepcopy(v[0].state_dict()) for k, v in old.items()}; optimizers = {k: copy.deepcopy(v[1].state_dict()) for k, v in old.items()}
live = {"actor": oo.V1GActor(), "critic": oo.V1GCritic()}
try: op.add_object_points(copy.deepcopy(modules), copy.deepcopy(optimizers), live); raise SystemExit("no object yet: must be refused")
except ValueError: pass
for net in live.values(): net.object_points.points.copy_(torch.from_numpy(P))
assert op.add_object_points(modules, optimizers, live) and not op.add_object_points(modules, optimizers, live)
_, obs = observe(64)
for name, net in live.items():
    net.load_state_dict(modules[name]); net.object_points.points.copy_(torch.from_numpy(P)); opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.); opt.load_state_dict(optimizers[name])
    assert torch.equal(net(obs), old[name][0](obs)), name  # the very same numbers
    before = copy.deepcopy(net.state_dict()); net(obs).square().sum().backward(); opt.step(); after = net.state_dict()
    assert after["object_points.enter.weight"].any() and torch.equal(after["object_points.first.weight"], before["object_points.first.weight"])  # zero gradient behind zero weights: one step later
    net(obs).square().sum().backward(); opt.step(); assert not torch.equal(net.state_dict()["object_points.first.weight"], before["object_points.first.weight"])
""",
    "gradient": """
def plain(net, obs):  # all points kept for the backward pass
    p = net.placed(obs); v = F.elu(net.second(F.elu(net.first(p))).amax(-2)); hands = torch.eye(2).expand(len(obs), 2, 2)
    return net.enter((F.elu(net.squeeze(torch.cat((v, hands), -1))).flatten(-2) - net.middle) * net.scale)
net = acting(oo.V1GCritic()).object_points.double(); net.hands = net.hands.double()
_, obs = observe(40); obs = obs.double().requires_grad_(); weight = torch.randn(40, net.enter.out_features).double()
torch.eye_, eye = None, torch.eye; torch.eye = lambda *a, **k: eye(*a, **k).double()
op.ROWS_AT_ONCE = 16
wanted = (obs, *net.parameters()); a, b = net(obs), plain(net, obs); torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)
for x, y in zip(torch.autograd.grad((a * weight).sum(), wanted), torch.autograd.grad((b * weight).sum(), wanted)):
    torch.testing.assert_close(x, y, rtol=1e-7, atol=1e-9)
torch.eye = eye
stacked = torch.stack((obs, obs + .01)); torch.testing.assert_close(net(stacked)[1], net(stacked[1]), rtol=0, atol=1e-12)
""",
    "spread": """
net = oo.V1GActor().object_points; net.points.copy_(torch.from_numpy(P)); state, obs = observe(4000)
net.spread_evenly(obs.mean(0), obs.std(0)); seen = (net.features(obs) - net.middle) * net.scale
assert .6 * op.GAIN < seen.std(0).min() and seen.std(0).max() < 1.6 * op.GAIN and seen.mean(0).abs().max() < .5 * op.GAIN, (seen.std(0), seen.mean(0))
""",
    "saved": """
actor = acting(oo.V1GActor()); actor.norm.mean.normal_(); _, obs = observe(6)
again = oo.V1GActor.from_state_dict(actor.state_dict()); assert torch.equal(actor(obs), again(obs))
assert oo.V1GActor.from_state_dict(oo.V1GActor(0).state_dict()).object_points is None  # a policy without points loads as before
assert oo._saved_architecture(actor.state_dict()) == oo.V1G_ACTOR_ARCHITECTURE != oo.PLAIN_ACTOR_ARCHITECTURE == oo._saved_architecture(oo.V1GActor(0).state_dict())
try: oo.V1GActor.from_state_dict(oo.V1GActor().state_dict()); raise SystemExit("points of zero must be refused")
except ValueError: pass
""",
    "robot": """
sys.path.insert(0, "scripts/bimanual_hoi_s0/cube1_wristobs/deploy")
import pose_core as C; from point_arrays import point_arrays
from types import SimpleNamespace
_, obs = observe(20)
for actor in (acting(oo.V1GActor()), oo.V1GActor(0)):
    actor.norm.mean.normal_(); torch.nn.init.normal_(actor.net[-1].weight, std=.05); net = list(actor.net.state_dict().values()); data, info = {"p_old": np.zeros(1)}, {}
    for k in range(4): data[f"w{k}"], data[f"b{k}"] = net[2 * k].numpy(), net[2 * k + 1].numpy()
    data.update(norm_mean=actor.norm.mean.numpy(), norm_std=actor.norm.std().numpy()); point_arrays(actor, info, data)
    assert info["schema"] == ("pose-policy-1" if actor.object_points is None else "pose-policy-2")
    f = lambda k: data[k].astype(np.float32); p = C.Policy.__new__(C.Policy); p.b = SimpleNamespace(info=json.loads(json.dumps(info)))
    p.nets = [([(f(f"w{k}"), f(f"b{k}")) for k in range(4)], f("norm_mean"), f("norm_std"), {k: f("p_" + k) for k in ("points", "w0", "b0", "w1", "b1", "w2", "b2", "enter", "middle", "scale")} if "p_points" in data else None)]
    assert max(np.abs(p._net(0, o) - w).max() for o, w in zip(obs.numpy(), actor(obs).detach().numpy())) < 3e-6
    data.update(q_ref=np.zeros((3, 40)), info=json.dumps(info | {"observation": 1199, "total": 3, "run": "x", "iteration": 1}))
    np.savez(sys.argv[1], **data); C.Bundle(sys.argv[1])
    data["info"] = json.dumps(json.loads(data["info"]) | {"schema": "pose-policy-1" if actor.object_points is not None else "pose-policy-2"}); np.savez(sys.argv[1], **data)
    try: C.Bundle(sys.argv[1]); raise SystemExit("a wrong version must be refused")
    except ValueError: pass
""",
    "compiled": """
torch.set_num_threads(2); net = acting(oo.V1GActor()); _, obs = observe(32); obs.requires_grad_()
fused = torch.compile(lambda o: net(o), dynamic=False, fullgraph=True, backend="aot_eager")
a, b = net(obs), fused(obs); torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
for x, y in zip(torch.autograd.grad(a.square().sum(), (obs, *net.parameters())), torch.autograd.grad(b.square().sum(), (obs, *net.parameters()))):
    torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-6)
""",
}


def _run(code, tmp_path, **env):
    environment = {k: v for k, v in os.environ.items() if not k.startswith("DEXGYM_")} | {"CUDA_VISIBLE_DEVICES": ""} | env
    return subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(tmp_path / "package.npz")], env=environment, cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("case", CASES)
def test_object_points(case, tmp_path):
    done = _run(HEAD + CASES[case], tmp_path, DEXGYM_WRIST_OBS="1", DEXGYM_CAMERA_OBS="1", DEXGYM_OBJECT_POINTS="256")
    assert done.returncode == 0, done.stderr[-3000:] + done.stdout[-1000:]


def test_off_by_default(tmp_path):
    code = """
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import object_points as op, online_observation as oo
assert op.OBJECT_POINTS == 0 and oo.V1G_ACTOR_ARCHITECTURE is oo.PLAIN_ACTOR_ARCHITECTURE and "object_points" not in oo.V1G_ACTOR_ARCHITECTURE
assert not [k for net in (oo.V1GActor(), oo.V1GCritic()) for k in net.state_dict() if "object_points" in k] and not op.add_object_points({"actor": {}}, {}, {})
"""
    assert (done := _run(code, tmp_path)).returncode == 0, done.stderr[-3000:]
    assert _run("import dexgym.tasks.direct.bimanual_hoi_s0.supermimic.object_points", tmp_path, DEXGYM_OBJECT_POINTS="256").returncode != 0  # needs the wrist-frame observation
