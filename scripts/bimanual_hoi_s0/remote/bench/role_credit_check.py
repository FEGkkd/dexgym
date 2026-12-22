"""Role credit on the real learner: full credit equals the plain gradient; how the routed one differs; time. Then exit."""
import os, time
from dataclasses import replace
import torch
import dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine as E
import dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train as V


def policy_update(self):
    starts = self.buffer.sample_starts(self.cfg.pi_batch)
    ref = self.task.physical.ref
    credit = ref["object_credit"].clone()
    def grads(routed, eager=True):
        E.ROLE_CREDIT = routed
        stats, g, _ = self._policy_gradient(eager=eager, starts=starts)
        return {k: v.item() for k, v in stats.items() if v.numel() == 1}, torch.cat([x.flatten() for x in g]).clone()
    _, plain = grads(False)
    _, repeat = grads(False)
    ref["object_credit"].fill_(1.)
    _, full = grads(True)
    ref["object_credit"].copy_(credit)
    stats, routed = grads(True)
    gap = lambda a: ((a - plain).norm() / plain.norm()).item()
    print(f"RESULT relative difference to the plain gradient: repeated {gap(repeat):.2e}, full credit {gap(full):.2e}, routed {gap(routed):.2e}", flush=True)
    print("RESULT", {k: round(v, 5) for k, v in stats.items() if "pull" in k or "norm" in k}, flush=True)
    for routed in (False, True):
        self.actor_gradient_graph.reset(); torch.cuda.empty_cache(); grads(routed, eager=False); times = []
        for _ in range(7):
            torch.cuda.synchronize(); t = time.perf_counter(); s, g = grads(routed, eager=False); torch.cuda.synchronize(); times.append(time.perf_counter() - t)
        print(f"RESULT captured, role credit {routed}: {sorted(times)[3]*1000:.0f} ms; difference to eager plain {gap(g):.2e}", flush=True)
    os._exit(0)


E.OnlineCubeEngine.policy_update = policy_update
plain = V.config
V.config = lambda *a, **k: replace(plain(*a, **k), buffer_steps=100)
torch.cuda.set_per_process_memory_fraction(.3)
V.main()
