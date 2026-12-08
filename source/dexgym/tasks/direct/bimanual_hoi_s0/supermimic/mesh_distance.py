"""Differentiable query of the object's contact surface (``sim_batch.surface_geom_id``) in body metres."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MeshSignedDistance(nn.Module):
    """Trilinear interpolation of the same signed mesh query used by physical observations."""

    def __init__(self, surface, *, spacing_m=.001, padding_m=.025):
        super().__init__()
        lower = surface.bounds[0] - padding_m
        upper = surface.bounds[1] + padding_m
        counts = np.ceil((upper - lower) / spacing_m).astype(int) + 1
        axes = [
            torch.linspace(lo, hi, int(count), device=surface.device, dtype=torch.float32)
            for lo, hi, count in zip(lower, upper, counts, strict=True)
        ]
        z, y, x = torch.meshgrid(*reversed(axes), indexing="ij")
        with torch.no_grad():
            grid = surface.signed_distances_local(torch.stack((x, y, z), dim=-1))
        if not torch.isfinite(grid).all() or not (grid.min() < 0 < grid.max()):
            raise ValueError("The compiled visual mesh did not produce a finite signed distance field")
        self.register_buffer("values", grid[None, None].contiguous())
        self.register_buffer("lower", torch.as_tensor(lower, device=surface.device, dtype=grid.dtype))
        self.register_buffer("upper", torch.as_tensor(upper, device=surface.device, dtype=grid.dtype))

    def forward(self, points):
        points = points.to(self.values.dtype)
        clipped = points.clamp(min=self.lower, max=self.upper)
        grid = (2 * (clipped - self.lower) / (self.upper - self.lower) - 1).reshape(1, -1, 1, 1, 3)
        sampled = F.grid_sample(self.values, grid, mode="bilinear", align_corners=True)
        outside = torch.linalg.vector_norm(points - clipped, dim=-1)
        return sampled.reshape(points.shape[:-1]) + outside
