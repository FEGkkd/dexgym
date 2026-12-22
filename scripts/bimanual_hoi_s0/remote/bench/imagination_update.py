"""Compare settings of the imagination update of the real learner, then exit without training."""
import os, time
from dataclasses import replace
import torch
import dexgym.tasks.direct.bimanual_hoi_s0.supermimic.compound_depth as C
import dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine as E
import dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train as V


def policy_update(self):
    g = self.task._penetration_geometry
    starts = self.buffer.sample_starts(self.cfg.pi_batch)
    state = self.task.codec.decode(starts["x"])
    after = self.task.codec.decode(starts["x1"])
    m = self.task.decode_memory(starts["m"])
    def depth(n, size):
        C.SUBSTEPS, g.warp_batch_size = n, size
        with torch.no_grad():
            return g.interval(state, after, m["previous_wrist_pose"], after.wrist_pose)
    full = depth(10, 2048)
    for n in (5, 4, 3):
        d = (depth(n, 1024 * n) - full) * 1000
        print(f"RESULT depth {n} poses instead of 10: mm error mean {d.abs().mean():.4f} p99 {d.abs().quantile(.99):.3f} max {d.abs().max():.3f}; "
              f"depth itself mean {full.mean()*1000:.2f} max {full.max()*1000:.1f}", flush=True)
    cfg = self.cfg
    for label, n, size, horizon in (("now", 10, 2048, 32), ("5 poses", 5, 5120, 32), ("4 poses", 4, 4096, 32), ("no depth", 0, 0, 32), ("now again", 10, 2048, 32)):
        C.SUBSTEPS, g.warp_batch_size = max(n, 1), size or 2048
        self.actor_gradient_graph.reset(); torch.cuda.empty_cache()
        keep = self.task.modeled_depth
        if n == 0:
            self.task.modeled_depth = lambda state, *a, **k: state.object_pose[:, :2] * 0.
        self._policy_gradient(starts=starts)
        times = []
        for _ in range(7):
            torch.cuda.synchronize(); t = time.perf_counter(); self._policy_gradient(starts=starts); torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        print(f"RESULT {label}: median {sorted(times)[3]*1000:.0f} ms min {min(times)*1000:.0f}", flush=True)
        self.task.modeled_depth = keep
    os._exit(0)


E.OnlineCubeEngine.policy_update = policy_update
plain = V.config
V.config = lambda *a, **k: replace(plain(*a, **k), buffer_steps=100)  # a small ring: the running trainer needs its memory
torch.cuda.set_per_process_memory_fraction(.2)
V.main()
