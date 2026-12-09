"""Time stages in the original CUDA graph and log one sampled update per iteration."""

from contextlib import contextmanager
from copy import deepcopy
import runpy
import sys

import torch
from torch import nn

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import wm_update_graph
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import online_training

STAGES = ("forward_and_loss", "backward", "clip_and_check", "adam")
BaseGraph = wm_update_graph.WorldModelUpdateGraph
BaseBreakdown = online_training.WorldModelBreakdown


class TimedGraph(BaseGraph):
    def capture(self, batch):
        rates = tuple(group["lr"] for group in self.optimizer.param_groups)
        if self.graph is not None and self._rates == rates:
            return
        if self.graph is not None:
            self.reset()

        # External events create timestamp nodes inside a single replay graph.
        # Pre-record once to allocate the event handles outside graph capture.
        self.stage_events = tuple(
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(len(STAGES) + 1)
        )
        for event in self.stage_events:
            event.record()

        def mark_optimizer_end(optimizer, args, kwargs):
            self.stage_events[-1].record()

        hook = self.optimizer.register_step_post_hook(mark_optimizer_end)
        try:
            super().capture(batch)
        finally:
            hook.remove()

    def _compute(self, inputs):
        if not torch.cuda.is_current_stream_capturing():
            return super()._compute(inputs)

        # Keep the original compute/clip/check ordering from BaseGraph._compute.
        events = self.stage_events
        events[0].record()
        loss, metrics = self.forward(inputs)
        events[1].record()
        gradients = torch.autograd.grad(loss, self.parameters)
        events[2].record()
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            parameter.grad = gradient
        norm = nn.utils.clip_grad_norm_(self.parameters, 1.0)
        torch._assert_async(torch.isfinite(loss.detach()) & torch.isfinite(norm), "Nonfinite wm update")
        events[3].record()
        return {name: value.detach() for name, value in metrics.items()}, gradients, norm.detach()

    def stage_ms(self):
        events = self.stage_events
        phases = {name: events[index].elapsed_time(events[index + 1])
                  for index, name in enumerate(STAGES)}
        return dict(phases, captured_graph=events[0].elapsed_time(events[-1]))


def event_witness():
    """Validate captured timestamps and exact numerical parity on a fixed batch."""
    torch.manual_seed(49)
    device = torch.device("cuda")
    seeds = nn.Sequential(nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512)).to(device)
    models = (deepcopy(seeds), deepcopy(seeds))
    optimizers = tuple(torch.optim.Adam(model.parameters(), lr=0.001, fused=True, capturable=True)
                       for model in models)
    graphs = []

    def loss_fn(net):
        def forward(inputs):
            loss = net(inputs["x"]).square().mean()
            return loss, {"wm_loss": loss.detach()}
        return forward

    for model, optimizer, graph_class in zip(models, optimizers, (BaseGraph, TimedGraph), strict=True):
        graphs.append(graph_class(loss_fn(model), optimizer, model.parameters()))
    for _ in range(4):
        batch = {"x": torch.randn(128, 512, device=device)}
        a, b = (graph(batch) for graph in graphs)
        torch.cuda.current_stream().synchronize()
        assert torch.equal(a[0]["wm_loss"], b[0]["wm_loss"])
        assert torch.equal(a[1], b[1])
        phases = graphs[-1].stage_ms()
        assert all(value > 0 for value in phases.values()), phases
        assert abs(sum(phases[name] for name in STAGES) - phases["captured_graph"]) < 0.005, phases
        for left, right in zip(*[model.parameters() for model in models], strict=True):
            assert torch.equal(left, right)
            assert torch.equal(left.grad, right.grad)
            for field in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(optimizers[0].state[left][field], optimizers[1].state[right][field])
    print({"device": torch.cuda.get_device_name(), "torch": torch.__version__,
           "exact_updates": 4, "timing_unit": "ms", "last_update": phases}, flush=True)


def instrument_training():
    instance = None

    class ActiveGraph(TimedGraph):
        def __init__(self, *args, **kwargs):
            nonlocal instance
            super().__init__(*args, **kwargs)
            instance = self

    class SampledBreakdown(BaseBreakdown):
        def reset(self):
            super().reset()
            self.sample = None

        @contextmanager
        def measure_update(self, device):
            with super().measure_update(device):
                yield
            # The original stage timer already waits for the device here.
            # Read only the first of ten replays each iteration.
            if self._updates == 1:
                if instance is None or instance.graph is None:
                    raise RuntimeError("Stage profiling requires the WM update CUDA graph")
                self.sample = dict(instance.stage_ms(),
                                   outer_update_cuda=1000 * self._cuda_seconds["update"])

        def metrics(self, wm_seconds):
            result = super().metrics(wm_seconds)
            if self.sample is not None:
                result["graph_stages_ms"] = self.sample
            return result

    wm_update_graph.WorldModelUpdateGraph = ActiveGraph
    online_training.WorldModelBreakdown = SampledBreakdown
    runpy.run_module("dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train",
                     run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--event-witness"]:
        event_witness()
    else:
        instrument_training()
