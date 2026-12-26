"""Depth query alone: time per 5120 poses for several scene reductions, with the error against the full query."""
import copy, sys, time
from pathlib import Path
import numpy as np, torch, mujoco
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import compound_depth as C
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
dev = torch.device("cuda:0")
a, model, ref, _ = open_reference(Path("artifacts/object_clips"), "hocap_bottle_v2")
l = Layout(model)
rng = np.random.default_rng(0); f = rng.integers(0, len(ref.q_ref), 5120)
T = lambda x: torch.as_tensor(np.array(x)[f], dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(0)
q, w, o = T(ref.q_ref) + .05 * torch.randn(5120, 40, device=dev, generator=gen), T(ref.wrist_pose_ref), T(ref.object_pose_ref)
def old(model):
    m = copy.deepcopy(model); m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    p = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE; m.geom_contype[p] = m.geom_conaffinity[p] = 0
    return m
def run(name, m, contacts=96, base=None):
    d = C.CompoundDepth(m, torch.nn.Identity(), warp_batch_size=5120, contacts_per_world=contacts).to(dev)
    out = d(q, w, o); torch.cuda.synchronize(); ts = []
    n = d.gpu_scratch[(dev, 5120)][1]
    for _ in range(15):
        t = time.perf_counter(); out = d(q, w, o); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    e = 0 if base is None else (out - base).abs() * 1000
    print(f"RESULT {name}: median {sorted(ts)[7]*1000:.2f} ms min {min(ts)*1000:.2f}; contacts {int(n.nacon.numpy()[0])} pairs {int(n.ncollision.numpy()[0])}"
          + ("" if base is None else f"; error mean {e.mean():.5f} p99 {e.quantile(.99):.4f} max {e.max():.4f} mm"), flush=True)
    d.gpu_scratch.clear(); return out
base = run("before", old(model)); lean = C.depth_query_model(model)
run("hand-object pairs", lean, base=base)
run("hand-object pairs, 24 contacts", lean, 24, base=base)
for it in (12, 6):
    m = copy.deepcopy(lean); m.opt.ccd_iterations = it; run(f"ccd iterations {it} (was {lean.opt.ccd_iterations})", m, base=base)
hand = (m.geom_contype > 0); part = m.geom_conaffinity > 0
v = lambda g: int(m.mesh_vertnum[m.geom_dataid[g]]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else 0
print("RESULT vertices hand", [v(g) for g in np.flatnonzero(hand)], "object", [v(g) for g in np.flatnonzero(part)])
