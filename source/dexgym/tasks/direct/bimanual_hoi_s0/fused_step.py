"""The tensor arithmetic around the physics solver, fused by TorchInductor (DEXGYM_FUSED_STEP=1).

One control step of all environments used to start several thousand small kernels besides the solver's: decoding, arm and finger model,
sensing, reward, termination, observation.  Here each of those functions is compiled once and called with the same arguments.  Same
arithmetic; only the rounding of the last digits differs.  Everything that draws from the random generator or resets worlds stays as it was.
"""

import os
from dataclasses import fields, is_dataclass

import torch

FUSED_STEP = os.environ.get("DEXGYM_FUSED_STEP") == "1"
INTERVAL_GRAPH = os.environ.get("DEXGYM_INTERVAL_GRAPH", "1") == "1"  # with DEXGYM_FUSED_STEP


def take_apart(value, tensors):
    """A nested structure of dataclasses, tuples and dicts as a flat tensor list and a description that can rebuild it."""
    if isinstance(value, torch.Tensor):
        tensors.append(value)
        return "tensor", len(tensors) - 1
    if is_dataclass(value) and not isinstance(value, type) and any(
            isinstance(getattr(value, f.name), (torch.Tensor, tuple, dict)) or is_dataclass(getattr(value, f.name)) for f in fields(value)):
        return "class", type(value), tuple((f.name, take_apart(getattr(value, f.name), tensors)) for f in fields(value))
    if isinstance(value, tuple):
        return "tuple", tuple(take_apart(item, tensors) for item in value)
    if isinstance(value, dict):
        return "dict", tuple((key, take_apart(item, tensors)) for key, item in value.items())
    return "constant", value


def rebuild(plan, tensors):
    kind = plan[0]
    if kind == "tensor":
        return tensors[plan[1]]
    if kind == "class":
        return plan[1](**{name: rebuild(part, tensors) for name, part in plan[2]})
    if kind == "tuple":
        return tuple(rebuild(part, tensors) for part in plan[1])
    if kind == "dict":
        return {key: rebuild(part, tensors) for key, part in plan[1]}
    return plan[1]


def collect_tensors(value, plan, tensors):
    """The tensors of `value` in the order of `plan`."""
    kind = plan[0]
    if kind == "tensor":
        tensors.append(value)
    elif kind == "class":
        for name, part in plan[2]:
            collect_tensors(getattr(value, name), part, tensors)
    elif kind == "tuple":
        for item, part in zip(value, plan[1]):
            collect_tensors(item, part, tensors)
    elif kind == "dict":
        for key, part in plan[1]:
            collect_tensors(value[key], part, tensors)


class Fused:
    """A pure function of tensors and constants, compiled on the first call for each argument layout."""

    def __init__(self, function, *, backend="inductor"):
        self.function, self.backend, self.versions = function, backend, {}
        self.checks = None  # a dict here: compare every call with the original and keep the largest differences

    def _version(self, plan, arguments):
        measured = []
        result = take_apart(self.function(*arguments), measured)
        function = self.function

        def flat(*tensors):
            out = []
            collect_tensors(function(*rebuild(plan, tensors)), result, out)
            return tuple(out)

        options = {"triton.cudagraphs": False} if self.backend == "inductor" else None
        return torch.compile(flat, dynamic=False, fullgraph=True, backend=self.backend, options=options), result

    def __call__(self, *arguments):
        tensors = []
        plan = take_apart(arguments, tensors)
        key = repr(plan)
        if key not in self.versions:
            self.versions[key] = self._version(plan, arguments)
        compiled, result = self.versions[key]
        outputs = compiled(*tensors)
        if self.checks is not None:
            original = []
            take_apart(self.function(*arguments), original)
            for index, (a, b) in enumerate(zip(outputs, original, strict=True)):
                if a.is_floating_point():
                    difference = float((torch.nan_to_num(a) - torch.nan_to_num(b)).abs().max())
                    difference = difference if bool((a.isfinite() == b.isfinite()).all()) else float("inf")
                else:
                    difference = float((a != b).sum())
                self.checks[index] = max(self.checks.get(index, 0.), difference)
        return rebuild(result, outputs)


class StepParts:
    """The compiled parts of TrackingEnv.step and TrackingEnv._observation."""

    names = ("decode", "carry_out", "judge", "remember", "observe")

    def __init__(self, env, *, backend="inductor"):
        from .perception import _channel_keys

        _channel_keys(env.device)  # made before the compiler asks for it
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        for name in self.names:
            setattr(self, name, Fused(getattr(env, "_part_" + name), backend=backend))
        if INTERVAL_GRAPH:
            from .interval_graph import IntervalGraph, wrist_path

            env.batch.interval = IntervalGraph(env.batch, Fused(wrist_path, backend=backend))
