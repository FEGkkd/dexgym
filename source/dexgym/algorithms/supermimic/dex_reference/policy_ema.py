"""Optional exponential moving average for the executed actor policy."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn


def _matching_tensors(kind, shadow, live):
    shadow, live = dict(shadow), dict(live)
    if shadow.keys() != live.keys():
        raise ValueError(f"EMA {kind} names differ between shadow and live actors")
    for name, target in shadow.items():
        source = live[name]
        if (target.shape, target.device, target.dtype, target.layout) != (
            source.shape, source.device, source.dtype, source.layout
        ):
            raise ValueError(f"EMA {kind} {name!r} has incompatible tensor metadata")
    return [(target, live[name]) for name, target in shadow.items()]


class PolicyEMA(nn.Module):
    """Evaluation copy updated once per successful live actor optimizer step.

    The parameter average is independent of the live optimizer. Copying buffers
    keeps observation normalization in sync and retains their integer counts.
    Load checkpoints before capturing an update graph. Capture uses the restored
    decay and the existing parameter and buffer storage addresses.
    """

    def __init__(self, live: nn.Module, *, decay: float = 0.995):
        super().__init__()
        self._decay_value = float(decay)
        if not 0 <= self._decay_value < 1:
            raise ValueError("Policy EMA decay must be in [0, 1)")
        self.actor = deepcopy(live).requires_grad_(False)
        parameter = next(self.actor.parameters(), None)
        if parameter is None:
            raise ValueError("Policy EMA requires an actor with parameters")
        self.register_buffer("_decay", torch.tensor(self._decay_value, dtype=torch.float64, device=parameter.device))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long, device=parameter.device))
        self.eval()

    @property
    def decay(self) -> float:
        return self._decay_value

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, *args, **kwargs):
        return self.actor(*args, **kwargs)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._decay_value = float(self._decay)
        if not 0 <= self._decay_value < 1:
            raise ValueError("Policy EMA checkpoint decay must be in [0, 1)")

    @torch.no_grad()
    def update(self, live: nn.Module) -> None:
        """Update in place without reading any device value from Python."""
        parameters = _matching_tensors("parameter", self.actor.named_parameters(), live.named_parameters())
        buffers = _matching_tensors("buffer", self.actor.named_buffers(), live.named_buffers())
        if any(not target.is_floating_point() or target.layout != torch.strided for target, _ in parameters):
            raise ValueError("Policy EMA requires dense floating-point actor parameters")

        by_device_dtype = {}
        for target, source in parameters:
            targets, sources = by_device_dtype.setdefault((target.device, target.dtype), ([], []))
            targets.append(target)
            sources.append(source)
        for targets, sources in by_device_dtype.values():
            torch._foreach_lerp_(targets, sources, 1.0 - self._decay_value)
        for target, source in buffers:
            target.copy_(source)
        self.num_updates.add_(1)
