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
        C.DEPTH_POSES, g.warp_batch_size = n, size
        with torch.no_grad():
            return g.interval(state, after, m["previous_wrist_pose"], after.wrist_pose)
    full = depth(10, 2048)
    for n in (5, 4):
        d = (depth(n, 1024 * n) - full) * 1000
        print(f"RESULT depth {n} poses instead of 10: mm error mean {d.abs().mean():.4f} p99 {d.abs().quantile(.99):.3f} max {d.abs().max():.3f}; "
              f"depth itself mean {full.mean()*1000:.2f} max {full.max()*1000:.1f}", flush=True)
    def clock(name, f, n=20):
        f(); torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); print(f"RESULT {name}: {(time.perf_counter() - t) / n * 1000:.2f} ms", flush=True)
    clock("one world-model update", self.fit_world_model)
    clock("  its replay sample", lambda: self.buffer.sample(self.cfg.wm_batch, self.cfg.wm_window))
    batch = self.buffer.sample(self.cfg.wm_batch, self.cfg.wm_window)
    clock("  its gradient and optimizer step", lambda: self._fit_world_model_batch(batch))
    clock("  of which the captured graph", self._wm_update_graph.graph.replay)
    clock("one control step of the environment", lambda: self.collect(1))
    # Where one control step of the environment goes (every part synchronised, so the sum is a little pessimistic).
    import collections, importlib
    physical = self.task.physical; env_module = importlib.import_module(type(physical).__module__)
    spent, wrapped = collections.Counter(), []
    for owner, names in ((physical, ("step", "_reset", "_observation", "contact_guidance", "_executed", "_kick_object", "_slip_object")),
                         (physical.batch, ("step", "_solve", "_contacts", "reset")), (env_module, ("reward", "advance", "decode_action", "object_errors")),
                         (physical.perception, ("sent_finger", "sent_wrist", "advance", "reset")), (physical.reset_sampler, ("observe", "sample")),
                         (self.task, ("read", "encode_memory")), (self.env, ("step",)), (self.buffer, ("append", "add", "push", "write"))):
        for name in names:
            if owner is not None and callable(getattr(owner, name, None)):
                label = f"{type(owner).__name__}.{name}"
                original = getattr(owner, name)
                def run(*a, _f=original, _l=label, **k):
                    torch.cuda.synchronize(); t = time.perf_counter(); out = _f(*a, **k)
                    torch.cuda.synchronize(); spent[_l] += time.perf_counter() - t; return out
                setattr(owner, name, run)
                wrapped.append((owner, name, original))
    self.collect(2); spent.clear()
    torch.cuda.synchronize(); t = time.perf_counter(); self.collect(10); torch.cuda.synchronize()
    print(f"RESULT collect {(time.perf_counter() - t) * 100:.1f} ms per control step; parts", {k: round(v * 100, 1) for k, v in spent.most_common()}, "ms", flush=True)
    if os.environ.get("ONLY_ENV"): raise SystemExit
    for owner, name, original in wrapped: setattr(owner, name, original)  # a captured graph may not synchronise
    for label, n, size, horizon in (("5 poses", 5, 5120, 32), ("no depth", 0, 0, 32), ("5 poses again", 5, 5120, 32)):
        C.DEPTH_POSES, g.warp_batch_size = max(n, 1), size or 2048
        self.actor_gradient_graph.reset(); torch.cuda.empty_cache()
        keep = self.task.modeled_depth
        if n == 0:
            self.task.modeled_depth = lambda state, *a, **k: state.object_pose[:, :2] * 0.
        self._policy_gradient(starts=starts)
        times = []
        for _ in range(7):
            torch.cuda.synchronize(); t = time.perf_counter(); self._policy_gradient(starts=starts); torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        t = time.perf_counter()
        if label == "5 poses":
            for _ in range(20): self.fit_world_model()
            torch.cuda.synchronize(); print(f"RESULT ten world-model updates {(time.perf_counter() - t) / 2 * 1000:.0f} ms", flush=True)
        print(f"RESULT {label}: median {sorted(times)[3]*1000:.0f} ms min {min(times)*1000:.0f}", flush=True)
        self.task.modeled_depth = keep
    os._exit(0)


E.OnlineCubeEngine.policy_update = policy_update
plain = V.config
V.config = lambda *a, **k: replace(plain(*a, **k), buffer_steps=100)  # a small ring: the running trainer needs its memory
torch.cuda.set_per_process_memory_fraction(.2)
V.main()
