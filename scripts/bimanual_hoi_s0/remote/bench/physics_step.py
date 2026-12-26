"""Physics alone: time of one 50 Hz control step for 4096 bottle worlds against the buffer sizes."""
import time
from pathlib import Path
import numpy as np, torch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import WarpBatch
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command
from dexgym.tasks.direct.bimanual_hoi_s0.contact_reduce import WarpContactReduction
import dexgym.tasks.direct.bimanual_hoi_s0.sim_batch as SB
dev = torch.device("cuda:0"); N = 4096
a, model, ref, _ = open_reference(Path("artifacts/object_clips"), "hocap_bottle_v2")
print("RESULT solver", model.opt.iterations, model.opt.ls_iterations, model.opt.tolerance, model.opt.solver, model.opt.cone, model.opt.timestep, "substeps", SB.SUBSTEPS, flush=True)
f = np.random.default_rng(0).integers(0, len(ref.q_ref) - 40, N)
T = lambda x, k=0: torch.as_tensor(np.array(x)[f + k], dtype=torch.float32, device=dev)
base = None
import copy
plain = model
for con, jac, tol in ((256, 768, 1e-10), (128, 512, 1e-10), (96, 384, 1e-10), (96, 384, 1e-8), (96, 384, 1e-6)):
    model = copy.deepcopy(plain); model.opt.tolerance = tol
    torch.cuda.empty_cache()
    b = WarpBatch(model, N, dev, contacts_per_world=con, constraints_per_world=jac, capture_physics=True)
    with b.stream():
        b._contacts = WarpContactReduction(b)
        on = torch.ones(N, dtype=torch.bool, device=dev)
        z = torch.zeros(N, 40, device=dev)
        b.reset(on, T(ref.q_ref), z, T(ref.wrist_pose_ref), torch.zeros(N, 2, 6, device=dev), T(ref.object_pose_ref), torch.zeros(N, 6, device=dev))
        ts, nc, ne, over = [], 0, 0, 0
        for k in range(1, 25):
            torch.cuda.synchronize(); t = time.perf_counter()
            s = b.step(Command(T(ref.q_ref, k), T(ref.wrist_pose_ref, k)))
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            nc = max(nc, int(b.data.nacon.numpy()[0])); ne = max(ne, int(b.data.nefc.numpy().max())); over += int(s.overflow.sum())
        end = b.state().object_pose.clone()
    ts = sorted(ts[4:])
    print(f"RESULT buffers {con}/{jac} tol {tol}: median {ts[len(ts)//2]*1000:.1f} ms min {ts[0]*1000:.1f}; mean contacts {nc/N:.0f}, most constraints in a world {ne}, overflow {over}, solver iterations mean {b.data.solver_niter.numpy().mean():.1f} max {b.data.solver_niter.numpy().max()}, "
          f"object end diff mm {0 if base is None else [round(float((end[:,:3]-base[:,:3]).norm(dim=-1).nan_to_num(9).quantile(x))*1000,4) for x in (.5,.9,.99)]}", flush=True)
    base = end if base is None else base
    del b
