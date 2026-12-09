"""Opt-in timing for the online world-model replay and update stages."""

from contextlib import contextmanager
from time import perf_counter_ns

import torch


class WorldModelBreakdown:
    """Sum disjoint host intervals and report CUDA stream spans separately."""

    def __init__(self):
        self._events = None
        self.reset()

    def reset(self):
        self._elapsed_ns = dict(cpu_index=0, cpu_gather_mask=0, pin_h2d=0, update=0)
        self._cuda_seconds = {}
        self._updates = 0

    def mark_cpu_index(self, started_ns):
        self._elapsed_ns["cpu_index"] += perf_counter_ns() - started_ns

    def mark_cpu_gather_mask(self, started_ns):
        self._elapsed_ns["cpu_gather_mask"] += perf_counter_ns() - started_ns

    def measure_pin_h2d(self, device):
        return self._measure(device, "pin_h2d")

    @contextmanager
    def measure_update(self, device):
        with self._measure(device, "update"):
            yield
        self._updates += 1

    @contextmanager
    def _measure(self, device, phase):
        started_ns = perf_counter_ns()
        end = None
        if device.type == "cuda":
            if self._events is None:
                self._events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start, end = self._events
            stream = torch.cuda.current_stream(device)
            start.record(stream)
        yield
        if end is not None:
            end.record(stream)
            end.synchronize()
        self._elapsed_ns[phase] += perf_counter_ns() - started_ns
        if end is not None:
            # The stream may be idle during host pinning, compilation or launch.
            # Event spans overlap the wall timers and are diagnostic only.
            self._cuda_seconds[phase] = self._cuda_seconds.get(phase, 0.) + start.elapsed_time(end) / 1_000

    def metrics(self, wm_seconds):
        result = {f"{name}_seconds": elapsed / 1_000_000_000 for name, elapsed in self._elapsed_ns.items()}
        accounted = sum(result.values())
        result.update(
            updates=self._updates,
            accounted_seconds=accounted,
            unattributed_seconds=wm_seconds - accounted,
            coverage_fraction=accounted / wm_seconds,
        )
        if self._cuda_seconds:
            result["cuda_event_seconds"] = dict(self._cuda_seconds)
        return result
