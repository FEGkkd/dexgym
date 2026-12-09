"""Opt-in elementwise lowering for the profiled three-component contractions."""

import os

_ENVIRONMENT = "DEXGYM_WM_SMALL_MATMUL"
_enabled = os.environ.get(_ENVIRONMENT) == "1"


def configure_small_matmul(enabled):
    """Select the path before the learner, compiler, or evaluator is built."""
    global _enabled
    _enabled = bool(enabled)
    # Native evaluation can spawn Python worker processes.
    os.environ[_ENVIRONMENT] = "1" if _enabled else "0"


def small_matmul(left, right):
    if not _enabled:
        return left @ right
    return (
        left[..., :, 0:1] * right[..., 0:1, :]
        + left[..., :, 1:2] * right[..., 1:2, :]
        + left[..., :, 2:3] * right[..., 2:3, :]
    )
