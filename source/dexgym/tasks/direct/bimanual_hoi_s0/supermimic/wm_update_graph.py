"""Capture one compiled FP32 world-model update for the Cube1 D0 learner."""

import torch
from torch import nn


class WorldModelUpdateGraph:
    """Replay loss, backward, clipping and fused Adam against a fresh fixed-size batch.

    The compiled loss callable takes a dictionary of CUDA tensors and returns
    a scalar loss and a dictionary of metrics. The learner owns sampling,
    update counts and the optimizer's host learning rate.
    """

    def __init__(self, forward, optimizer, parameters):
        self.optimizer = optimizer
        self.parameters = tuple(parameters)
        if not self.parameters or not isinstance(optimizer, torch.optim.Adam):
            raise ValueError("The world-model update graph requires fused Adam")
        self.device = self.parameters[0].device
        if self.device.type != "cuda" or any(
            p.device != self.device or p.dtype != torch.float32 for p in self.parameters
        ):
            raise ValueError("The world-model update graph requires FP32 parameters on one CUDA device")
        if {id(p) for p in self.parameters} != {
            id(p) for group in optimizer.param_groups for p in group["params"]
        }:
            raise ValueError("The world-model optimizer must own exactly the captured parameters")
        self.forward = forward
        self.reset()

    def reset(self):
        """Invalidate captured addresses before replacing optimizer state."""
        self.graph = None
        self._inputs = None
        self._metrics = None
        self._gradients = None
        self._norm = None
        self._pending_state = None
        self._rates = None

    def _compute(self, inputs):
        loss, metrics = self.forward(inputs)
        gradients = torch.autograd.grad(loss, self.parameters)
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            parameter.grad = gradient
        norm = nn.utils.clip_grad_norm_(self.parameters, 1.0)
        torch._assert_async(torch.isfinite(loss.detach()) & torch.isfinite(norm), "Nonfinite wm update")
        return {name: value.detach() for name, value in metrics.items()}, gradients, norm.detach()

    def capture(self, batch):
        """Warm and record an update without performing an optimizer step."""
        groups = self.optimizer.param_groups
        rates = tuple(group["lr"] for group in groups)
        if self.graph is not None:
            if rates == self._rates:
                return
            # A host scalar is part of the original fused Adam kernel launch.
            self.reset()
        if any(not group.get("fused") or not group.get("capturable") for group in groups):
            raise ValueError("The world-model update graph requires fused=True and capturable=True")
        if any(value.device != self.device for value in batch.values()):
            raise ValueError("The world-model replay batch must share the model's CUDA device")

        previous_gradients = tuple(p.grad for p in self.parameters)
        previous_state = {}
        pending_state = {}
        with torch.cuda.device(self.device), torch.random.fork_rng(devices=[self.device.index]):
            inputs = {name: value.detach().clone() for name, value in batch.items()}
            caller = torch.cuda.current_stream(self.device)
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(caller)
            try:
                with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
                    with torch.cuda.stream(side):
                        # AOTAutograd associates forward and backward work with the
                        # stream where it ran. Warm both on the capture stream.
                        for _ in range(3):
                            self._compute(inputs)
                        # Load the fused Adam kernel without touching live parameters or moments.
                        probe = nn.Parameter(torch.zeros(1, device=self.device, dtype=torch.float32))
                        probe.grad = torch.zeros_like(probe)
                        torch.optim.Adam([probe], fused=True).step()
                        # Adam initializes its moments lazily. Their zero fills must stay outside
                        # capture so a replay never resets moments or step counters.
                        for group in groups:
                            for parameter in group["params"]:
                                state = self.optimizer.state.get(parameter)
                                if state:
                                    continue
                                previous_state[parameter] = state
                                state = {
                                    "step": torch.zeros((), device=self.device, dtype=torch.float32),
                                    "exp_avg": torch.zeros_like(parameter),
                                    "exp_avg_sq": torch.zeros_like(parameter),
                                }
                                if group["amsgrad"]:
                                    state["max_exp_avg_sq"] = torch.zeros_like(parameter)
                                pending_state[parameter] = state
                                self.optimizer.state[parameter] = state
                    caller.wait_stream(side)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                        metrics, gradients, norm = self._compute(inputs)
                        self.optimizer.step()
            finally:
                for parameter, previous in previous_state.items():
                    if previous is None:
                        self.optimizer.state.pop(parameter, None)
                    else:
                        self.optimizer.state[parameter] = previous
                for parameter, gradient in zip(self.parameters, previous_gradients, strict=True):
                    parameter.grad = gradient

        self._inputs = inputs
        self._metrics = metrics
        self._gradients = gradients
        self._norm = norm
        self._pending_state = pending_state
        self._rates = rates
        self.graph = graph

    @torch.no_grad()
    def __call__(self, batch):
        self.capture(batch)
        if self._inputs.keys() != batch.keys():
            raise ValueError("The world-model replay batch keys changed after CUDA capture")
        for name, dest in self._inputs.items():
            src = batch[name]
            if (src.shape, src.dtype, src.device) != (dest.shape, dest.dtype, dest.device):
                raise ValueError(f"World-model replay tensor {name!r} changed shape, dtype or device")
            dest.copy_(src)

        if self._pending_state:
            self.optimizer.state.update(self._pending_state)
            self._pending_state.clear()
        for parameter, gradient in zip(self.parameters, self._gradients, strict=True):
            parameter.grad = gradient
        with torch.cuda.device(self.device):
            self.graph.replay()
        return {name: value.clone() for name, value in self._metrics.items()}, self._norm.clone()
