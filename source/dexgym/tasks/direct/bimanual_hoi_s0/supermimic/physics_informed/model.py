"""World-model ablations with optional per-hand physical wrench supervision."""

import math

import torch
from torch import nn

from dexgym.algorithms.supermimic.dex_reference.networks import WorldModel

from ..codec import COMMAND_DIM, HYBRID_DELTA_DIM, STATE_DIM, HybridStateCodec, _analytic_wrist_state
from ..contact_geometry import CONTACT_DYNAMICS_DIM, CONTACT_GEOMETRY_MODE, enable_contact_geometry
from .features import WRENCH_FEATURE_DIM, WrenchFeatures


VARIANTS = ("a", "b", "c0", "c1")
SEGMENTS = (1, 2, 5, 10)
FINGER_DIM = 80
PREVIOUS_WRIST_DIM = 24


def _bounded_wrench(vector, limits):
    chunks = vector.unflatten(-1, (2, 3))
    norm_squared = chunks.square().sum(dim=-1, keepdim=True)
    return (chunks * (1. + norm_squared / limits.square()).rsqrt()).flatten(-2)


class PhysicsInformedWorldModel(WorldModel):
    """Preserve the shared two-output rollout API and expose labelled auxiliary outputs."""

    def __init__(self, baseline, variant, segments, dynamics, com_local, *, wrench_limits, residual_limits):
        nn.Module.__init__(self)
        self.variant = variant
        self.segments = segments
        self.codec = baseline.codec
        self.contact_dim = baseline.contact_dim
        self.control_error_features = baseline.control_error_features
        self.amp = False
        self.delta_dim = HYBRID_DELTA_DIM if variant == "b" else FINGER_DIM
        self.norm = baseline.norm
        self.delta_norm = baseline.delta_norm
        self.register_buffer("error_floor", baseline.error_floor)
        trunk = list(baseline.net.children())
        last = trunk[-1]
        if variant != "b":
            # Preserve the pretrained Finger and legacy digit-contact heads.
            output = nn.Linear(last.in_features, FINGER_DIM + self.contact_dim).to(last.weight)
            with torch.no_grad():
                output.weight.copy_(torch.cat((last.weight[:FINGER_DIM], last.weight[HYBRID_DELTA_DIM:])))
                output.bias.copy_(torch.cat((last.bias[:FINGER_DIM], last.bias[HYBRID_DELTA_DIM:])))
            trunk[-1] = output
        self.net = nn.Sequential(*trunk)
        self.rigid_body = dynamics
        self.wrench_features = WrenchFeatures(self.codec.geometry, com_local)
        self.wrench_head = nn.Linear(last.in_features + WRENCH_FEATURE_DIM, self.segments * 2 * 7)
        self.residual_head = nn.Linear(last.in_features + WRENCH_FEATURE_DIM, self.segments * 6) if variant == "c1" else None
        self.register_buffer("wrench_limits", torch.tensor(wrench_limits, dtype=torch.float32).reshape(2, 1))
        self.register_buffer("residual_limits", torch.tensor(residual_limits, dtype=torch.float32).reshape(2, 1))
        self.register_buffer("wrench_units", torch.tensor([1., 1., 1., .03, .03, .03], dtype=torch.float32))
        nn.init.zeros_(self.wrench_head.weight)
        nn.init.zeros_(self.wrench_head.bias)
        with torch.no_grad():
            self.wrench_head.bias.reshape(self.segments, 2, 7)[..., 6] = -3.
        if self.residual_head is not None:
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)

    def _outputs(self, state, issued, dynamics, *, auxiliary):
        features = self.norm(self.inputs(dynamics, issued))
        for layer in tuple(self.net.children())[:-1]:
            features = layer(features)
        encoded = self.net[-1](features)
        delta, contact = encoded.split((self.delta_dim, self.contact_dim), -1)
        scale, mean = self.delta_norm.std(), self.delta_norm.mean
        if self.variant == "b":
            scale = self.codec.prediction_components(scale)
            mean = self.codec.prediction_components(mean)
        else:
            scale, mean = scale[:FINGER_DIM], mean[:FINGER_DIM]
        delta = delta * scale + mean
        if self.variant == "b" and not auxiliary:
            return self.codec.integrate_issued(state, delta, issued, dynamics), contact, None
        hand_features = torch.cat((features, self.wrench_features(state, issued, dynamics)), -1)
        load, contact_logits = self.wrench_head(hand_features).unflatten(-1, (self.segments, 2, 7)).split((6, 1), -1)
        wrench = _bounded_wrench(load * self.wrench_units, self.wrench_limits)
        residual = wrench.new_zeros((*wrench.shape[:-2], 6))
        if self.residual_head is not None:
            result = self.residual_head(hand_features).unflatten(-1, (self.segments, 6))
            residual = _bounded_wrench(result * self.wrench_units, self.residual_limits)
        if self.variant == "b":
            following = self.codec.integrate_issued(state, delta, issued, dynamics)
        else:
            gravity = dynamics[..., STATE_DIM + PREVIOUS_WRIST_DIM:STATE_DIM + PREVIOUS_WRIST_DIM + 3]
            wrist = _analytic_wrist_state(issued, dynamics)
            obj = self.rigid_body(state, wrench, gravity=gravity,
                                  residual_wrench=residual if self.residual_head is not None else None)
            following = torch.cat((state[..., :FINGER_DIM] + delta, wrist, obj), -1)
        return following, contact, dict(wrench=wrench, residual_wrench=residual,
                                        wrench_contact_logits=contact_logits.squeeze(-1))

    def forward(self, state, issued, dynamics):
        with torch.autocast(device_type=state.device.type, enabled=False):
            following, contact, _ = self._outputs(state.float(), issued.float(), dynamics.float(), auxiliary=False)
        return following, contact

    def forward_with_aux(self, state, issued, dynamics):
        with torch.autocast(device_type=state.device.type, enabled=False):
            return self._outputs(state.float(), issued.float(), dynamics.float(), auxiliary=True)


def _replace_finger_output(engine, previous, current):
    """Migrate retained optimizer rows by name, keeping step and moment history."""
    indices = torch.cat((torch.arange(FINGER_DIM, device=previous.weight.device),
                         torch.arange(HYBRID_DELTA_DIM, previous.out_features, device=previous.weight.device)))
    for old, new in ((previous.weight, current.weight), (previous.bias, current.bias)):
        holders = [(optimizer, group, slot) for optimizer in engine.optimizers_for("wm")
                   for group in optimizer.param_groups for slot, param in enumerate(group["params"]) if param is old]
        if len(holders) != 1:
            raise ValueError("Each replaced Delta parameter must belong to exactly one optimizer")
        optimizer, group, slot = holders[0]
        state = optimizer.state.pop(old, None)
        group["params"][slot] = new
        if state is not None:
            optimizer.state[new] = {name: value.index_select(0, indices.to(value.device))
                                    if torch.is_tensor(value) and value.shape == old.shape else value
                                    for name, value in state.items()}


def install_physics_informed_model(engine, variant, *, segments=5, spec=None, wrench_limits=(80., 4.),
                                   residual_limits=(.20, .005)):
    """Upgrade an E.1 model after loading its checkpoint, or preserve the Delta baseline."""
    variant = variant.lower()
    if variant not in VARIANTS or segments not in SEGMENTS:
        raise ValueError("Use a/b/c0/c1 and one of 1/2/5/10 contact-wrench segments")
    if (len(wrench_limits) != 2 or len(residual_limits) != 2
            or not all(math.isfinite(value) and value > 0. for value in (*wrench_limits, *residual_limits))):
        raise ValueError("Wrench and residual limits must be finite and positive")
    baseline = engine.wm
    if isinstance(baseline, PhysicsInformedWorldModel):
        if baseline.variant != variant or baseline.segments != segments:
            raise ValueError("Install a different world model on a fresh Engine")
        return baseline
    if getattr(engine.task, "contact_geometry_mode", None) != CONTACT_GEOMETRY_MODE:
        enable_contact_geometry(engine)
    baseline.amp = False
    if variant == "a":
        return baseline
    if (not isinstance(baseline.codec, HybridStateCodec) or hasattr(baseline.codec, "prediction_difference")
            or baseline.delta_dim != HYBRID_DELTA_DIM or baseline.norm.mean.numel() != CONTACT_DYNAMICS_DIM + COMMAND_DIM):
        raise ValueError("V1-E.2 requires the direct 92D Delta model with the preserved E.1 geometry inputs")
    physical = engine.task.physical
    com_local = physical.model.body_ipos[physical.batch.layout.object_body_id]
    dynamics = None
    if variant != "b":
        from .rigid_body_dynamics import RigidBodyDynamics, RigidBodySpec

        spec = RigidBodySpec.from_model(physical.model, body_name="cube1") if spec is None else spec
        dynamics = RigidBodyDynamics(spec)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(engine.cfg.seed + 7101)
        model = PhysicsInformedWorldModel(baseline, variant, segments, dynamics, com_local,
                                         wrench_limits=wrench_limits, residual_limits=residual_limits).to(engine.device)
    if variant != "b":
        _replace_finger_output(engine, baseline.net[-1], model.net[-1])
    params = list(model.wrench_head.parameters())
    if model.residual_head is not None:
        params.extend(model.residual_head.parameters())
    engine.optimizers["wm"].param_groups[0]["params"].extend(params)
    graph = getattr(engine, "wm_gradient_graph", None)
    if graph is not None:
        graph.reset()
    engine.wm = model
    engine.step_wm = torch.compile(model) if engine.cfg.compile else model
    return model
