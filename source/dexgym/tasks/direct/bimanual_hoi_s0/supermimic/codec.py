"""Physical state and issued-command coordinates for Cube1 dynamics.

Only measured states and commands enter these codecs. Poses use world XYZ/XYZW
at the environment boundary and row-major rotation matrices in model inputs.
SO(3) increments are shortest-arc world-frame rotation vectors.
"""

from itertools import accumulate, pairwise

import torch

from ..mdp import Command, TrackingState, exp_so3, log_so3, trajectory_twist
from ..physics.wrist_control import CONTROL_DT, SUBSTEPS


STATE_DIM = 134
DELTA_DIM = 116
COMMAND_DIM = 64
HYBRID_DELTA_DIM = 92
# Semi-implicit integration uses the updated velocity at each of N substeps.
# For linearly varying velocity the coefficient is sum(k/N) / N, k=1..N.
STRUCTURED_VELOCITY_WEIGHT = (SUBSTEPS + 1) / (2 * SUBSTEPS)

# q, qdot, wrist translation, wrist rotation, wrist linear/angular velocity,
# object translation, object rotation, object linear/angular velocity.
_STATE_WIDTHS = (40, 40, 6, 18, 6, 6, 3, 9, 3, 3)
_DELTA_WIDTHS = (40, 40, 6, 6, 6, 6, 3, 3, 3, 3)
_FIELDS = ("finger_q", "finger_qd", "wrist_position", "wrist_rotation", "wrist_linear_velocity",
           "wrist_angular_velocity", "object_position", "object_rotation", "object_linear_velocity",
           "object_angular_velocity")


def _column_slices(widths):
    edges = pairwise(accumulate(widths, initial=0))
    return {key: slice(start, end) for key, (start, end) in zip(_FIELDS, edges, strict=True)}


STATE_SLICES = _column_slices(_STATE_WIDTHS)
DELTA_SLICES = _column_slices(_DELTA_WIDTHS)


def quat_to_matrix(q):
    """Convert XYZW unit quaternions to active rotation matrices."""
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(torch.finfo(q.dtype).eps)
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y.square() + z.square()), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x.square() + z.square()), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x.square() + y.square()),
    ), dim=-1).unflatten(-1, (3, 3))


def matrix_to_quat(matrix):
    """Recover XYZW quaternions using the largest-component branch.

    The branch avoids division by a near-zero trace at rotations near pi.
    All intermediate roots are bounded away from zero for finite backprop.
    """
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = matrix.flatten(-2).unbind(-1)
    ww = 1 + m00 + m11 + m22
    xx = 1 + m00 - m11 - m22
    yy = 1 - m00 + m11 - m22
    zz = 1 - m00 - m11 + m22
    wx, wy, wz = m21 - m12, m02 - m20, m10 - m01
    xy, xz, yz = m10 + m01, m20 + m02, m21 + m12
    squares = torch.stack((ww, xx, yy, zz), dim=-1)
    rows = torch.stack((
        torch.stack((wx, wy, wz, ww), dim=-1),
        torch.stack((xx, xy, xz, wx), dim=-1),
        torch.stack((xy, yy, yz, wy), dim=-1),
        torch.stack((xz, yz, zz, wz), dim=-1),
    ), dim=-2)
    index = squares.argmax(-1, keepdim=True)
    q = rows.gather(-2, index.unsqueeze(-1).expand(*index.shape, 4)).squeeze(-2)
    magnitude = 2 * squares.gather(-1, index).clamp_min(torch.finfo(matrix.dtype).eps).sqrt()
    q = q / magnitude
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(torch.finfo(q.dtype).eps)
    return torch.where(q[..., 3:] < 0, -q, q)


def rotation_delta(before, after):
    return log_so3(matrix_to_quat(after @ before.transpose(-2, -1)))


def integrate_rotation(matrix, vector):
    return quat_to_matrix(exp_so3(vector)) @ matrix


def _integrate_wrist_delta(state_fields, delta_fields):
    wrist = integrate_rotation(state_fields[3].unflatten(-1, (2, 3, 3)),
                               delta_fields[3].unflatten(-1, (2, 3))).flatten(-3)
    return torch.cat((state_fields[2] + delta_fields[2], wrist,
                      state_fields[4] + delta_fields[4], state_fields[5] + delta_fields[5]), dim=-1)


def predict_wrist_endpoint(previous_issued, issued):
    """Analytic no-reaction prediction for the prescribed wrist trajectory.

    The final physics substep integrates the last prescribed sample and can
    change the measured wrist state. This baseline needs independent parity
    before substituting for measured wrist dynamics.
    """
    return issued, trajectory_twist(previous_issued, issued)


class StateCodec:
    """134D physical state, 116D tangent increment, no reference or task memory."""

    state_dim = STATE_DIM
    delta_dim = DELTA_DIM
    prediction_dim = DELTA_DIM

    def __init__(self, geometry=None):
        self.geometry = geometry

    @staticmethod
    def encode(state):
        """Encode the physical portion of a V1-D TrackingState."""
        return torch.cat((
            state.finger_q, state.finger_qd,
            state.wrist_pose[..., :3].flatten(-2), quat_to_matrix(state.wrist_pose[..., 3:]).flatten(-3),
            state.wrist_twist[..., :3].flatten(-2), state.wrist_twist[..., 3:].flatten(-2),
            state.object_pose[..., :3], quat_to_matrix(state.object_pose[..., 3:]).flatten(-2),
            state.object_twist[..., :3], state.object_twist[..., 3:],
        ), dim=-1)

    def decode(self, encoded):
        """Decode and recompute geometry from the predicted physical state."""
        if self.geometry is None:
            raise ValueError("StateCodec.decode requires the compiled hand-object geometry")
        q, qd, wp, wr, wl, wa, op, orot, ol, oa = encoded.split(_STATE_WIDTHS, dim=-1)
        wrist = torch.cat((wp.unflatten(-1, (2, 3)), matrix_to_quat(wr.unflatten(-1, (2, 3, 3)))), dim=-1)
        obj = torch.cat((op, matrix_to_quat(orot.unflatten(-1, (3, 3)))), dim=-1)
        points, distance = self.geometry(q, wrist, obj)
        return TrackingState(q, qd, wrist, torch.cat((wl.unflatten(-1, (2, 3)), wa.unflatten(-1, (2, 3))), dim=-1),
                             obj, torch.cat((ol, oa), dim=-1), points, distance)

    @staticmethod
    def difference(start, end):
        """Return the tangent displacement that takes start to end."""
        a = start.split(_STATE_WIDTHS, dim=-1)
        b = end.split(_STATE_WIDTHS, dim=-1)
        wrist = rotation_delta(a[3].unflatten(-1, (2, 3, 3)), b[3].unflatten(-1, (2, 3, 3))).flatten(-2)
        obj = rotation_delta(a[7].unflatten(-1, (3, 3)), b[7].unflatten(-1, (3, 3)))
        return torch.cat((
            b[0] - a[0], b[1] - a[1], b[2] - a[2], wrist, b[4] - a[4], b[5] - a[5],
            b[6] - a[6], obj, b[8] - a[8], b[9] - a[9],
        ), dim=-1)

    @staticmethod
    def integrate(start, delta):
        """Integrate a tangent displacement while preserving SO(3)."""
        a = start.split(_STATE_WIDTHS, dim=-1)
        d = delta.split(_DELTA_WIDTHS, dim=-1)
        obj = integrate_rotation(a[7].unflatten(-1, (3, 3)), d[7]).flatten(-2)
        return torch.cat((
            a[0] + d[0], a[1] + d[1], _integrate_wrist_delta(a, d),
            a[6] + d[6], obj, a[8] + d[8], a[9] + d[9],
        ), dim=-1)


class CommandCodec:
    """40 issued joint positions and two world poses, never raw actor actions."""

    command_dim = COMMAND_DIM

    @staticmethod
    def encode(command):
        wrist = command.wrist_pose
        return torch.cat((command.finger_q, wrist[..., :3].flatten(-2),
                          quat_to_matrix(wrist[..., 3:]).flatten(-3)), dim=-1)

    @staticmethod
    def decode(encoded):
        q, position, matrix = encoded.split((40, 6, 18), dim=-1)
        wrist = torch.cat((position.unflatten(-1, (2, 3)),
                           matrix_to_quat(matrix.unflatten(-1, (2, 3, 3)))), dim=-1)
        return Command(q, wrist)


def _issued_wrist_pose(encoded):
    position, rotation = encoded.split((6, 18), dim=-1)
    return torch.cat((position.unflatten(-1, (2, 3)),
                      matrix_to_quat(rotation.unflatten(-1, (2, 3, 3)))), dim=-1)


def _analytic_wrist_state(issued, dynamics):
    previous = _issued_wrist_pose(dynamics[..., STATE_DIM:STATE_DIM + COMMAND_DIM - 40])
    current = _issued_wrist_pose(issued[..., 40:])
    _, twist = predict_wrist_endpoint(previous, current)
    # These positions and matrices already encode the issued world poses.
    return torch.cat((issued[..., 40:], twist[..., :3].flatten(-2), twist[..., 3:].flatten(-2)), dim=-1)


def wrist_endpoint_errors(observed, issued, dynamics):
    """Return per-wrist SI errors against measured post-solve 134D state.

    The caller sets its valid replay mask. Dynamics contains current physical
    state followed by the previous issued command's 24 wrist components.
    """
    position, matrix, linear, angular = _analytic_wrist_state(issued, dynamics).split((6, 18, 6, 6), dim=-1)

    def magnitude(value, name):
        difference = value - observed[..., STATE_SLICES[name]]
        return torch.linalg.vector_norm(difference.unflatten(-1, (2, 3)), dim=-1)

    rotation = rotation_delta(matrix.unflatten(-1, (2, 3, 3)),
                              observed[..., STATE_SLICES["wrist_rotation"]].unflatten(-1, (2, 3, 3)))
    return {
        "position_m": magnitude(position, "wrist_position"),
        "rotation_rad": torch.linalg.vector_norm(rotation, dim=-1),
        "linear_velocity_m_s": magnitude(linear, "wrist_linear_velocity"),
        "angular_velocity_rad_s": magnitude(angular, "wrist_angular_velocity"),
    }


class HybridStateCodec(StateCodec):
    """Optional 92D learned delta with measured wrists retained in replay."""

    prediction_dim = HYBRID_DELTA_DIM

    @staticmethod
    def prediction_components(full_delta):
        return torch.cat((full_delta[..., :80], full_delta[..., 104:]), dim=-1)

    @staticmethod
    def integrate_issued(start, learned_delta, issued, dynamics):
        """Take one step using only learned finger/object deltas and issued poses."""
        q, qd, position, angle, linear, angular = learned_delta.split((40, 40, 3, 3, 3, 3), dim=-1)
        wr = _analytic_wrist_state(issued, dynamics)
        obj = integrate_rotation(start[..., STATE_SLICES["object_rotation"]].unflatten(-1, (3, 3)), angle)
        return torch.cat((
            start[..., STATE_SLICES["finger_q"]] + q,
            start[..., STATE_SLICES["finger_qd"]] + qd,
            wr,
            start[..., STATE_SLICES["object_position"]] + position,
            obj.flatten(-2),
            start[..., STATE_SLICES["object_linear_velocity"]] + linear,
            start[..., STATE_SLICES["object_angular_velocity"]] + angular,
        ), dim=-1)


def _integrated_displacement(velocity, velocity_change):
    """Sum semi-implicit substep displacements under a linear velocity ramp."""
    return CONTROL_DT * (velocity + STRUCTURED_VELOCITY_WEIGHT * velocity_change)


def _structured_fingers_and_object(state_fields, learned_delta):
    q_error, qd_delta, p_error, rotation_error, v_delta, w_delta = learned_delta.split((40, 40, 3, 3, 3, 3), dim=-1)
    q, qd, *_, position, rotation, linear, angular = state_fields
    fingers = torch.cat((q + _integrated_displacement(qd, qd_delta) + q_error, qd + qd_delta), dim=-1)
    # Both simulator adapters express angular velocity in world coordinates.
    # Left composition applies the integrated world rotation, then the residual.
    expected_rotation = integrate_rotation(rotation.unflatten(-1, (3, 3)), _integrated_displacement(angular, w_delta))
    corrected_rotation = integrate_rotation(expected_rotation, rotation_error)
    obj = torch.cat((position + _integrated_displacement(linear, v_delta) + p_error,
                     corrected_rotation.flatten(-2), linear + v_delta, angular + w_delta), dim=-1)
    return fingers, obj


class StructuredStateCodec(StateCodec):
    """WM-B: preserve 134D state, with learned residuals around finger and object integration.

    The nominal integrator approximates velocities as linear over a control
    interval. Contacts can violate the approximation, so position and rotation
    retain their own heads. Wrists keep the full learned delta in this variant.
    """

    @staticmethod
    def prediction_difference(start, end):
        """Encode supervised structured targets, separate from physical scoring."""
        a = start.split(_STATE_WIDTHS, dim=-1)
        b = end.split(_STATE_WIDTHS, dim=-1)
        d = StateCodec.difference(start, end).split(_DELTA_WIDTHS, dim=-1)
        nominal_rotation = integrate_rotation(a[7].unflatten(-1, (3, 3)), _integrated_displacement(a[9], d[9]))
        rotation_residual = rotation_delta(nominal_rotation, b[7].unflatten(-1, (3, 3)))
        return torch.cat((
            d[0] - _integrated_displacement(a[1], d[1]), d[1], *d[2:6],
            d[6] - _integrated_displacement(a[8], d[8]), rotation_residual, d[8], d[9],
        ), dim=-1)

    @staticmethod
    def integrate_issued(start, delta, _issued, _dynamics):
        """Integrate learned structured coordinates, preserving the physical codec API."""
        a = start.split(_STATE_WIDTHS, dim=-1)
        d = delta.split(_DELTA_WIDTHS, dim=-1)
        fingers, obj = _structured_fingers_and_object(a, HybridStateCodec.prediction_components(delta))
        return torch.cat((fingers, _integrate_wrist_delta(a, d), obj), dim=-1)


class HybridStructuredStateCodec(HybridStateCodec):
    """WM-C: structured finger/object prediction with issued-motion wrists."""

    prediction_difference = staticmethod(StructuredStateCodec.prediction_difference)

    @staticmethod
    def integrate_issued(start, learned_delta, issued, dynamics):
        fingers, obj = _structured_fingers_and_object(start.split(_STATE_WIDTHS, dim=-1), learned_delta)
        return torch.cat((fingers, _analytic_wrist_state(issued, dynamics), obj), dim=-1)
