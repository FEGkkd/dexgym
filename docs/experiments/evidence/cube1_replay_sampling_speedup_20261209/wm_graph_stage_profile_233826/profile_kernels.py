"""Trace CUDA kernels from one warmed-up Cube1 world-model update."""

from contextlib import contextmanager
import os
import runpy

import torch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import online_training

Base = online_training.WorldModelBreakdown


class TraceBreakdown(Base):
    def __init__(self):
        self.iteration = 0
        super().__init__()

    def reset(self):
        super().reset()
        self.iteration += 1

    @contextmanager
    def measure_update(self, device):
        if self.iteration != 13 or self._updates != 0:
            with super().measure_update(device):
                yield
            return

        # Capture exactly one update from the existing WM graph. This arm is
        # deliberately separate from the minimally instrumented timing pair.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
            with super().measure_update(device):
                yield
        trace.export_chrome_trace(os.environ["DEXGYM_WM_NODE_TRACE"])


if __name__ == "__main__":
    online_training.WorldModelBreakdown = TraceBreakdown
    runpy.run_module("dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train",
                     run_name="__main__", alter_sys=True)
