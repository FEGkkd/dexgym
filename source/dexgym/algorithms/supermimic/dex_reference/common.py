# Ported from CumulusAlpha/Dex-Supermimic @ 2becb738.
"""MLP and running normalization adapted from the existing SuperMimic implementation.
Original adaptation: Chong Zhang / ETH Zurich (MIT); see SuperMimic README.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.max_count, self.eps = max_count, eps
        self._host_count = 0.0  # host-side mirror of ``count`` (avoids a device sync per update)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._host_count = float(self.count)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if self._host_count is None:
            self._host_count = float(self.count)
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] == 0 or self._host_count >= self.max_count:
            return
        x = x[torch.isfinite(x).all(-1)]
        x = x[: max(0, int(self.max_count - self._host_count))]
        if not x.shape[0]:
            return
        n = x.shape[0]
        self._host_count += n
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var.copy_((self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot)
        self.count.copy_(tot)

    @torch.no_grad()
    def update_masked(self, x: torch.Tensor, valid: torch.Tensor):
        """Fixed-size equivalent of update(x[valid]), including capped count."""
        x = x.reshape(-1, x.shape[-1]).float()
        valid = valid.reshape(-1) & torch.isfinite(x).all(-1)
        included = valid & (valid.cumsum(0) <= self.max_count - self.count)
        n = included.sum()
        safe = torch.where(included[:, None], x, 0.0)
        mean = safe.sum(0) / n.clamp_min(1)
        centered = torch.where(included[:, None], safe - mean, 0.0)
        var = centered.square().sum(0) / n.clamp_min(1)
        total = self.count + n
        delta = mean - self.mean
        weight = n / total.clamp_min(1)
        new_mean = self.mean + delta * weight
        new_var = (1 - weight) * self.var + weight * var + weight * (1 - weight) * delta.square()
        self.mean.copy_(torch.where(n > 0, new_mean, self.mean))
        self.var.copy_(torch.where(n > 0, new_var, self.var))
        self.count.copy_(total)
        self._host_count = None

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


class EmpiricalNorm(nn.Module):
    """Exact rsl-rl empirical normalization used by the upstream Wuji PPO recipe."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(dim).unsqueeze(0))
        self.register_buffer("_var", torch.ones(dim).unsqueeze(0))
        self.register_buffer("_std", torch.ones(dim).unsqueeze(0))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    @torch.jit.unused
    @torch.no_grad()
    def update(self, x):
        count_x = x.shape[0]
        self.count += count_x
        rate = count_x / self.count
        var_x = x.var(0, unbiased=False, keepdim=True)
        mean_x = x.mean(0, keepdim=True)
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        torch.sqrt(self._var, out=self._std)

    def forward(self, x):
        return (x - self._mean) / (self._std + self.eps)
