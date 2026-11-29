"""The formal 508-channel causal frame and arm continuability utility."""
from dataclasses import replace

import torch
from torch import nn

from ..v1.task import DT, HISTORY, JOINTS
from ..v1.task.geometry import error6, pose9
from ..v1.task.observation import _join, _masked
from ..v1.task.reward import Reward
from .task import DirectResidualTask


FRAME_DIM = 508
OBS_DIM = FRAME_DIM * HISTORY


class CompactObservation(nn.Module):
    frame_dim = FRAME_DIM

    def forward(self, feedback, target, memory):
        actual, goal = feedback.geometry, target.geometry
        visible = feedback.valid.all(-1) & feedback.age_known
        nominal_ok = target.nominal_valid[:, 0] & target.permitted
        # The derivative is unavailable directly after any reset/discontinuity.
        derivative_ok = target.nominal_valid[:, 1] & memory.previous_valid & nominal_ok
        issued_ok = visible & memory.servo_valid
        wrist_p = goal.geometry_mask.wrist_position
        wrist_r = goal.geometry_mask.wrist_orientation
        local = goal.geometry_mask.local
        tip = local[..., -1] & feedback.geometry_mask.local[..., -1] & visible[:, None, None]
        pose = pose9(goal.wrist / .1, goal.rotation)
        err = error6(actual.wrist / .1, actual.rotation, goal.wrist / .1, goal.rotation)
        frame = _join((
            _masked(goal.local / .1, local),
            _masked(pose[..., :3], wrist_p),
            _masked(pose[..., 3:], wrist_r),
            _masked(feedback.q, visible),
            _masked(feedback.qd / 5., visible),
            _masked((target.nominal - feedback.q) / .1, visible & nominal_ok),
            _masked(target.nominal_velocity / 5., derivative_ok),
            _masked((memory.issued - feedback.q) / .1, issued_ok),
            _masked(err[..., :3], wrist_p & visible[:, None]),
            _masked(err[..., 3:], wrist_r & visible[:, None]),
            _masked((goal.local[..., -1, :] - actual.local[..., -1, :]) / .1, tip),
            local, wrist_p, wrist_r, target.stream_valid,
            _masked(target.age_seconds / .05, target.age_known),
            target.age_known, visible, visible & nominal_ok & derivative_ok & memory.servo_valid,
        ))
        if frame.shape[-1] != FRAME_DIM:
            raise RuntimeError(f"Compact actor frame should have {FRAME_DIM} features, found {frame.shape[-1]}")
        return frame.to(feedback.q.dtype)


class ArmContinuability:
    """Measure soft independent-axis and J6/J7 constraint-face approach risk."""

    def __init__(self, guard, *, warning_deg=10., margin_weight=.02, risk_weight=.02):
        self.lower, self.upper = guard.bounds[:14].T
        self.max_rate = guard.max_step[:14] / DT
        self.warning_band = guard.bounds.new_tensor(warning_deg * torch.pi / 180)
        self.coupling = guard.coupling
        self.coupling_limit = guard.coupling_limit
        self.margin_weight = margin_weight
        self.risk_weight = risk_weight
        signs = guard.bounds.new_tensor(((-1., -1.), (-1., 1.), (1., -1.), (1., 1.)))
        self.faces = signs * self.coupling
        self.face_norm = self.faces.norm(dim=-1)
        self.face_speed_limit = (self.faces.abs()[None] * self.max_rate.reshape(2, 7)[:, None, 5:]).sum(-1)

    @staticmethod
    def combine(values):
        return .7 * values.amax(-1) + .3 * values.mean(-1)

    def __call__(self, state, issued, servo, nominal_velocity):
        q = state[:, :14]
        qd = state[:, JOINTS:JOINTS + 14]
        # A short directional trend from measured velocity and legal Servo intent.
        # This is a simulation warning score and does not assume a braking distance.
        demand = ((issued[:, :14] - servo[:, :14]) / DT).clamp(-self.max_rate, self.max_rate)
        trend = .8 * qd + .15 * demand + .05 * nominal_velocity[:, :14].clamp(-self.max_rate, self.max_rate)
        trend = torch.where(qd.abs() > 1e-4, trend, .20 * trend)
        axis_lower = (1 - (q - self.lower) / self.warning_band).clamp(0, 1).square()
        axis_upper = (1 - (self.upper - q) / self.warning_band).clamp(0, 1).square()
        axis_margin = torch.maximum(axis_lower, axis_upper)
        axis_risk = axis_lower * (-trend / self.max_rate).clamp(0, 1) + axis_upper * (trend / self.max_rate).clamp(0, 1)
        pos_pair = q.reshape(-1, 2, 7)[..., 5:]
        trend_pair = trend.reshape(-1, 2, 7)[..., 5:]
        slack = (self.coupling_limit - pos_pair @ self.faces.T) / self.face_norm
        face_margin = (1 - slack / self.warning_band).clamp(0, 1).square()
        face_risk = face_margin * ((trend_pair @ self.faces.T) / self.face_speed_limit).clamp(0, 1)
        margin = self.combine(torch.cat((axis_margin, face_margin.flatten(1)), -1))
        risk = self.combine(torch.cat((axis_risk, face_risk.flatten(1)), -1))
        return margin, risk

    def add(self, base, state, issued, servo, nominal_velocity, allowed):
        margin, risk = self(state, issued, servo, nominal_velocity)
        margin = torch.where(allowed, margin, 0.)
        risk = torch.where(allowed, risk, 0.)
        result = (base.value - self.margin_weight * margin - self.risk_weight * risk).clamp(0, 1)
        return Reward(torch.where(allowed, result, 0.), base.terms,
                      {**base.penalties, "arm_margin": margin, "directional_limit_risk": risk})


class FormalResidualTask(DirectResidualTask):
    observation_type = CompactObservation

    def __init__(self, robot, backend, guard, *, calibration, mode="B54"):
        super().__init__(robot, backend, guard, calibration=calibration, mode=mode)
        self.continuability = ArmContinuability(guard)

    def step(self, action, *, truncated=None):
        result = super().step(action, truncated=truncated)
        base = Reward(result.reward, result.reward_terms, result.costs)
        total = self.continuability.add(base, result.x1_pre_reset, result.c, result.s_next,
                                       result.goal.nominal_velocity, result.valid)
        return replace(result, reward=total.value, costs=total.penalties)
