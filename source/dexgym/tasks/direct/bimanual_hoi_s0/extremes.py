"""Smallest and largest element with a gradient that is safe to compile.

The gradient of amin/amax compares every element with the result and divides by the number of matches. TorchInductor may compute the
elements a second time inside the backward kernel, with other fused multiply-adds than in the forward one; then nothing matches and the
gradient is 0/0 (seen on the 5090 in up to 17 % of the imagined rows). min/max over one dimension remember the position instead.
Values are identical; uncompiled code keeps amin/amax, bit for bit.
"""

import torch


def smallest(value, dim=-1):
    return value.min(dim).values if torch.compiler.is_compiling() else value.amin(dim)


def largest(value, dim=-1):
    if not torch.compiler.is_compiling():
        return value.amax(dim)
    if isinstance(dim, tuple):
        if dim != (-2, -1):
            raise ValueError("Only the last two dimensions together")
        value, dim = value.flatten(-2), -1
    return value.max(dim).values
