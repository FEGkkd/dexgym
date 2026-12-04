"""Invertible 92D hand-object targets on the existing physical state."""

import torch

from ...mdp import exp_so3, log_so3
from ...physics.wrist_control import CONTROL_DT
from ..codec import (
    STATE_SLICES, STRUCTURED_VELOCITY_WEIGHT, HybridStateCodec, _analytic_wrist_state,
    integrate_rotation, matrix_to_quat, quat_to_matrix, rotation_delta,
)


GROUPS = (
    ("finger_position", 40, .002),
    ("finger_velocity", 40, .05),
    ("object_position", 3, .001),
    ("object_rotation", 3, .01),
    ("object_linear_velocity", 3, .04),
    ("object_angular_velocity", 3, .20),
)
GROUP_WIDTHS = tuple(width for _, width, _ in GROUPS)
GROUP_NAMES = tuple(label for label, _, _ in GROUPS)
INTEGRATORS = {"semi_implicit": 1., "substep": STRUCTURED_VELOCITY_WEIGHT}


def _apply(rotation, vector):
    return (rotation @ vector.unsqueeze(-1)).squeeze(-1)


def _fields(x):
    values = (
        x[..., STATE_SLICES[name]]
        for name in ("finger_q", "finger_qd", "object_position", "object_rotation",
                     "object_linear_velocity", "object_angular_velocity")
    )
    q, qd, p, rotation, v, w = values
    return q, qd, p, rotation.unflatten(-1, (3, 3)), v, w


class DeltaCodec:
    """Choose world Delta, local Delta, or local semi-implicit residual targets."""

    def __init__(self, variant, velocity_integrator="semi_implicit"):
        if variant not in ("baseline", "d0", "d1") or velocity_integrator not in INTEGRATORS:
            raise ValueError("Unknown basic dynamics model or velocity integrator")
        self.variant = variant
        self.velocity_integrator = velocity_integrator
        self.velocity_weight = INTEGRATORS[velocity_integrator]

    def _motion(self, velocity, change):
        return CONTROL_DT * (velocity + self.velocity_weight * change)

    @staticmethod
    def state_error(start, following):
        """Physical world error used for all model loss scales and comparisons."""
        q, qd, p, r, v, w = _fields(start)
        q1, qd1, p1, r1, v1, w1 = _fields(following)
        return torch.cat((q1 - q, qd1 - qd, p1 - p, rotation_delta(r, r1), v1 - v, w1 - w), -1)

    def target(self, start, following):
        if self.variant == "baseline":
            return self.state_error(start, following)
        q, qd, p, r, v, w = _fields(start)
        q1, qd1, p1, r1, v1, w1 = _fields(following)
        rt = r.transpose(-2, -1)
        dq, dqd = q1 - q, qd1 - qd
        dp, dv, dw = p1 - p, v1 - v, w1 - w
        if self.variant == "d1":
            dq = dq - self._motion(qd, dqd)
            dp = dp - self._motion(v, dv)
            nominal = integrate_rotation(r, self._motion(w, dw))
            angle = _apply(rt, rotation_delta(nominal, r1))
        else:
            # Body increment so R(t+1) = R(t) Exp(delta).
            angle = log_so3(matrix_to_quat(rt @ r1))
        return torch.cat((dq, dqd, _apply(rt, dp), angle, _apply(rt, dv), _apply(rt, dw)), -1)

    def integrate(self, start, delta, issued, previous_wrist):
        # The legacy wrist predictor reads only this 134D + 24D prefix.
        wrist_context = torch.cat((start, previous_wrist), -1)
        if self.variant == "baseline":
            return HybridStateCodec.integrate_issued(start, delta, issued, wrist_context)
        q, qd, p, r, v, w = _fields(start)
        dq, dqd, dp, angle, dv, dw = delta.split(GROUP_WIDTHS, dim=-1)
        dp, dv, dw = _apply(r, dp), _apply(r, dv), _apply(r, dw)
        if self.variant == "d1":
            dq = dq + self._motion(qd, dqd)
            dp = dp + self._motion(v, dv)
            nominal = integrate_rotation(r, self._motion(w, dw))
            rotation = integrate_rotation(nominal, _apply(r, angle))
        else:
            rotation = r @ quat_to_matrix(exp_so3(angle))
        wrist = _analytic_wrist_state(issued, wrist_context)
        return torch.cat((q + dq, qd + dqd, wrist, p + dp, rotation.flatten(-2), v + dv, w + dw), -1)
