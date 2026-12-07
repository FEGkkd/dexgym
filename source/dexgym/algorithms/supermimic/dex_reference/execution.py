"""Optional CUDA execution for the shared learner's world-model gradient step."""

import torch


class WorldModelGradientGraph:
    """Capture pure loss/gradient work. Parameter and optimizer updates stay outside."""

    def __init__(self, engine, *, names=("wm", "fail_head")):
        self.engine = engine
        self.names = names
        self.device = torch.device(engine.device)
        if self.device.type != "cuda":
            raise ValueError("World model gradient graph requires CUDA")
        self.reset()

    def reset(self):
        self.graph = None
        self.spec = None
        self.inputs = None
        self.outputs = None

    def _compute(self, inputs):
        with torch.enable_grad():
            losses, stats = self.engine.world_model_losses(inputs)
            gradients = tuple(
                torch.autograd.grad(loss, tuple(self.engine.modules()[name].parameters()))
                for name, loss in zip(self.names, losses, strict=True)
            )
        return stats, gradients

    def _signature(self, inputs):
        shapes = tuple((name, value.shape, value.dtype, value.device) for name, value in inputs.items())
        storages = tuple(
            value.data_ptr()
            for name in self.names
            for module in (self.engine.modules()[name],)
            for value in (*module.parameters(), *module.buffers())
        )
        return shapes, storages, self.engine.cfg, self.engine.task.reward_config

    def _capture(self):
        device = self.device
        caller = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device)
        side.wait_stream(caller)
        rng = torch.cuda.get_rng_state(device)
        try:
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._compute(self.inputs)
            caller.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.outputs = self._compute(self.inputs)
            self.graph = graph
        finally:
            torch.cuda.set_rng_state(rng, device)

    def __call__(self, inputs):
        signature = self._signature(inputs)
        if signature != self.spec:
            self.reset()
            self.inputs = {name: value.detach().clone() for name, value in inputs.items()}
            try:
                self._capture()
            except Exception:
                self.reset()
                raise
            self.spec = signature
        else:
            for name, value in inputs.items():
                self.inputs[name].copy_(value)
        self.graph.replay()
        stats, gradients = self.outputs
        # The output of a graph is overwritten by the next replay. The caller
        # retains metrics beyond this step. Optimizers consume gradients now.
        return {name: value.clone() for name, value in stats.items()}, gradients
