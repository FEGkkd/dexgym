"""Differentiable standalone MuJoCo free-joint dynamics, with measured asset inertia."""
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch
from torch import nn

from ..codec import quat_to_matrix
from ...mdp import exp_so3


@dataclass(frozen=True)
class RigidBodySpec:
    name: str
    mass: float
    principal_inertia: tuple
    inertial_quat_wxyz: tuple
    com_body: tuple
    gravity: tuple
    damping: tuple
    timestep: float
    integrator: str
    gravcomp: float
    armature: tuple
    frictionloss: tuple
    stiffness: float
    fluid_density: float
    fluid_viscosity: float

    @classmethod
    def from_model(cls, model, body_name="cube1"):
        body = model.body(body_name).id
        joint = int(model.body_jntadr[body])
        if (model.body_parentid[body] != 0 or model.body_jntnum[body] != 1
                or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE
                or np.any(model.body_parentid[1:] == body)):
            raise ValueError("Expected a single free joint on an independent body without children")
        dofs = slice(model.jnt_dofadr[joint], model.jnt_dofadr[joint] + 6)
        spec = cls(
            body_name, float(model.body_mass[body]), tuple(map(float, model.body_inertia[body])),
            tuple(map(float, model.body_iquat[body])), tuple(map(float, model.body_ipos[body])),
            tuple(map(float, model.opt.gravity)), tuple(map(float, model.dof_damping[dofs])),
            float(model.opt.timestep), mujoco.mjtIntegrator(int(model.opt.integrator)).name,
            float(model.body_gravcomp[body]), tuple(map(float, model.dof_armature[dofs])),
            tuple(map(float, model.dof_frictionloss[dofs])), float(model.jnt_stiffness[joint]),
            float(model.opt.density), float(model.opt.viscosity),
        )
        if (any(spec.armature) or any(spec.frictionloss) or spec.stiffness or spec.fluid_density
                or spec.fluid_viscosity or spec.integrator not in {"mjINT_IMPLICITFAST", "mjINT_IMPLICIT"}
                or spec.mass <= 0 or min(spec.principal_inertia) <= 0 or not np.isclose(spec.timestep, .002)):
            raise ValueError(f"Unsupported free-body dynamics for the 500 Hz task: {spec}")
        return spec

    def audit(self):
        return {**asdict(self), "step_s": self.timestep, "control_substeps": 10,
                "torque_point": "object COM", "loads_axes": "world",
                "state_position_velocity_point": "free-joint body origin",
                "freejoint_qvel": "world-origin linear, body-local angular",
                "packed_angular_velocity": "world axes",
                "integration": "semi-implicit pose using new velocity; standalone implicit gyro derivative",
                "compiled_mujoco_version": mujoco.__version__}


def _apply(m, x):
    return (m @ x.unsqueeze(-1)).squeeze(-1)


def _skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))


def _solve3(m, rhs):
    # Fixed 3x3 adjugate; no CUDA synchronization for singularity polling.
    a, b, c = m.unbind(-1)
    bc, ca, ab = torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)
    det = (a * bc).sum(-1)
    return torch.stack([(k * rhs).sum(-1) for k in (bc, ca, ab)], -1) / det[..., None]


class RigidBodyDynamics(nn.Module):
    """Integrate 10 physical steps. Each of K input wrenches is constant for 10/K solves."""

    def __init__(self, spec: RigidBodySpec):
        super().__init__()
        self.spec = spec
        self.dt = spec.timestep
        self.centered_undamped = not any(spec.com_body) and not any(spec.damping)
        self.axial = spec.principal_inertia[0] == spec.principal_inertia[1]
        self.identity_axes = spec.inertial_quat_wxyz == (1., 0., 0., 0.)
        values = lambda v: torch.tensor(v, dtype=torch.float64)
        self.register_buffer("principal", values(spec.principal_inertia))
        quat = values([*spec.inertial_quat_wxyz[1:], spec.inertial_quat_wxyz[0]])
        axes = quat_to_matrix(quat)
        self.register_buffer("axes", axes)
        self.register_buffer("com", values(spec.com_body))
        self.register_buffer("damping", values(spec.damping))
        self.register_buffer("gravity", values(spec.gravity))
        self.register_buffer("inertia_body", (axes * self.principal.unsqueeze(0)) @ axes.T)

    def _centered_angular(self, w, torque, inertia):
        wx, wy, wz = w.unbind(-1)
        x, y, z = inertia.unbind(-1)
        coeff = torch.stack(((z-y)/x, (x-z)/y, (y-x)/z))
        h = self.dt
        rhs = h * (torque / inertia - coeff * torch.stack((wy*wz, wx*wz, wx*wy), -1))
        if self.axial:
            dx, dy, dz = rhs.unbind(-1)
            a, b = h*coeff[0]*wz, h*coeff[1]*wz
            dx = dx - h*coeff[0]*wy*dz
            dy = dy - h*coeff[1]*wx*dz
            den = 1 - a*b
            return w + torch.stack(((dx-a*dy)/den, (dy-b*dx)/den, dz), -1)
        # d(omega x I omega)/domega = [omega]x I - [I omega]x.
        bias_jacobian = (_skew(w)*inertia - _skew(w*inertia)) / inertia.unsqueeze(-1)
        return w + _solve3(torch.eye(3, device=w.device, dtype=w.dtype) + h*bias_jacobian, rhs)

    def _general_step(self, state, wrench, gravity):
        # Offset COM and arbitrary joint-axis damping couple the origin and rotational DOFs.
        p, r, v, ww = torch.split(state, [3, 9, 3, 3], -1)
        r = r.unflatten(-1, (3, 3))
        rt = r.transpose(-1, -2)
        w = _apply(rt, ww)
        c = self.com.to(w).expand_as(w)
        ci, wi = _skew(c), _skew(w)
        I = self.inertia_body.to(w)
        m, h = self.spec.mass, self.dt
        force = wrench[..., :3] + m * gravity * (1-self.spec.gravcomp)
        tq = _apply(rt, wrench[..., 3:]) + torch.linalg.cross(c, _apply(rt, force))
        centripetal = torch.linalg.cross(w, torch.linalg.cross(w, c))
        lin_bias = m*_apply(r, centripetal)
        ang_bias = torch.linalg.cross(w, _apply(I, w)) + m*torch.linalg.cross(c, centripetal)
        derivative = -_skew(torch.linalg.cross(w, c)) - wi@ci
        jac_w = wi@I - _skew(_apply(I, w)) + m*ci@derivative
        eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(r)
        linear = torch.cat((m*eye, -m*r@ci + h*m*r@derivative), -1)
        angular = torch.cat((m*ci@rt, I - m*ci@ci + h*jac_w), -1)
        d = self.damping.to(w)
        lhs = torch.cat((linear, angular), -2) + h*torch.diag(d)
        velocity = torch.cat((v,w), -1)
        rhs = torch.cat((force-lin_bias, tq-ang_bias), -1) - d*velocity
        sol, _ = torch.linalg.solve_ex(lhs, rhs.unsqueeze(-1), check_errors=False)
        v, w = (velocity + h*sol.squeeze(-1)).split(3,-1)
        r = r @ quat_to_matrix(exp_so3(h*w))
        return torch.cat((p+h*v, r.flatten(-2), v, _apply(r,w)), -1)

    def _advance(self, state, net, gravity, repeats):
        if not self.centered_undamped:
            for segment in net.unbind(-2):
                for _ in range(repeats):
                    state = self._general_step(state, segment, gravity)
            return state
        p, r, v, ww = state.split((3,9,3,3), -1)
        r = r.unflatten(-1,(3,3))
        axes = self.axes.to(r)
        if not self.identity_axes:
            r = r @ axes
        w = _apply(r.transpose(-1,-2), ww)
        inertia = self.principal.to(w)
        h = self.dt
        for segment in net.unbind(-2):
            force, torque = segment.split(3,-1)
            a = force/self.spec.mass + gravity*(1-self.spec.gravcomp)
            # Sum exactly the physical-grid semi-implicit translations in this constant force bin.
            p = p + (h*repeats)*v + (.5*h*h*repeats*(repeats+1))*a
            v = v + (h*repeats)*a
            for _ in range(repeats):
                w = self._centered_angular(w, _apply(r.transpose(-1,-2), torque), inertia)
                r = r @ quat_to_matrix(exp_so3(h*w))
        ww = _apply(r,w)
        if not self.identity_axes:
            r = r @ axes.T
        return torch.cat((p,r.flatten(-2),v,ww), -1)

    def _input(self, state, gravity):
        if state.shape[-1] not in (18,134):
            raise ValueError("Expected an encoded 134D physical state or its 18D object tail")
        state = state[..., -18:]
        state = state if state.dtype == torch.float64 else state.float()
        return state, self.gravity.to(state) if gravity is None else gravity.to(state)

    def substep(self, object_state, net_wrench, gravity=None):
        state,g = self._input(object_state, gravity)
        if net_wrench.shape != (*state.shape[:-1],6):
            raise ValueError("One 6D external wrench about COM is required per object")
        with torch.autocast(state.device.type, enabled=False):
            return self._advance(state, net_wrench.to(state).unsqueeze(-2), g, 1)

    def forward(self, object_state, hand_wrench, gravity=None, residual_wrench=None):
        """Map current object state and K mean per-hand world F/tau bins to the 20 ms endpoint."""
        state,g = self._input(object_state, gravity)
        if (hand_wrench.shape[:-3] != state.shape[:-1] or hand_wrench.shape[-2:] != (2,6)
                or hand_wrench.shape[-3] not in (1,2,5,10)):
            raise ValueError("Expected aligned world-frame hand wrenches [..., K, 2, 6], K=1/2/5/10")
        with torch.autocast(state.device.type, enabled=False):
            net = hand_wrench.to(state).sum(-2)
            if residual_wrench is not None:
                if residual_wrench.shape != net.shape:
                    raise ValueError("Residual wrench must have shape [...,K,6]")
                net = net + residual_wrench.to(state)
            return self._advance(state, net, g, 10//net.shape[-2])

    def momentum(self, object_state):
        """Return physical COM linear momentum and world angular momentum about COM."""
        state, _ = self._input(object_state, None)
        with torch.autocast(state.device.type, enabled=False):
            _, r, v, w = state.split((3, 9, 3, 3), -1)
            r = r.unflatten(-1, (3, 3))
            offset = _apply(r, self.com.to(state))
            vcom = v + torch.linalg.cross(w, offset)
            spin = _apply(r, _apply(self.inertia_body.to(state), _apply(r.transpose(-1, -2), w)))
            return self.spec.mass*vcom, spin

    def momenta(self, object_state):
        return torch.cat(self.momentum(object_state), -1)
