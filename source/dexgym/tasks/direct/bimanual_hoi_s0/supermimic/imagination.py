"""The imagined rollout of the policy update with every control interval fused by TorchInductor (DEXGYM_FUSED_IMAGINATION=1).

Same arithmetic as OnlineCubeEngine._actor_gradient. There one imagined interval runs as a few thousand separate small GPU
kernels (sensing, observation, command, world model, reward, counters) on only 1024 rows, so the time goes into starting
kernels. Here one interval is a single compiled function, called horizon times; the policy CUDA graph then records the fused
kernels. Rounding differs in the last digits, nothing else does.
"""

import os

import torch

from ..mdp import ROLE_CREDIT, Command, DecodedAction, TrackingState, observation
from ..perception import _channel_keys
from .compound_depth import CompoundDepth
from .online_observation import V1GCritic
from .task_adapter import domain_columns, unpack_history

FUSED = os.environ.get("DEXGYM_FUSED_IMAGINATION") == "1"
# DEXGYM_ADJOINT_CLIP=3: between imagined intervals, limit every sample's gradient to this multiple of the batch's typical one.
ADJOINT_CLIP = float(os.environ.get("DEXGYM_ADJOINT_CLIP", 0))
STATE_FIELDS = ("finger_q", "finger_qd", "wrist_pose", "wrist_twist", "object_pose", "object_twist", "hand_points", "surface_distance")


def own(values):
    """Separate contiguous copies: a slice of a wider tensor has another stride and would be compiled again."""
    return tuple(value.clone(memory_format=torch.contiguous_format) for value in values)


class _LimitGradient(torch.autograd.Function):
    """Identity.  Backward: a sample's gradient with respect to all it carries into the next interval is scaled down to at most `k` times
    the median over the samples that have one (ended samples have none and do not count).  After MimicNow's adjoint clipping."""

    @staticmethod
    def forward(ctx, k, *values):
        ctx.k = k
        return tuple(value.view_as(value) for value in values)

    @staticmethod
    def backward(ctx, *gradients):
        rows = len(gradients[0])
        norm = sum(g.reshape(rows, -1).square().sum(-1) for g in gradients).sqrt()
        # The median by hand: sort and gather never read a value back, so a CUDA graph can record them.
        active = norm > 0
        middle = (active.sum() - 1).clamp_min(0) // 2
        limit = ctx.k * torch.where(active, norm, torch.inf).sort().values.gather(0, middle[None])
        scale = torch.where(norm > limit, limit / norm.clamp_min(1e-30), 1.)
        return (None, *(g * scale.view(rows, *([1] * (g.ndim - 1))) for g in gradients))


def limit_gradient(k, *groups):
    """`groups`: tuples of tensors; those that carry a gradient pass through _LimitGradient together."""
    flat = [value for group in groups for value in group]
    carried = [i for i, value in enumerate(flat) if value.requires_grad]
    if carried:
        for i, value in zip(carried, _LimitGradient.apply(k, *(flat[i] for i in carried)), strict=True):
            flat[i] = value
    flat = iter(flat)
    return tuple(tuple(next(flat) for _ in group) for group in groups)


class FusedImagination:
    def __init__(self, engine, *, backend="inductor"):
        cfg, task = engine.cfg, engine.task
        if (cfg.failure_head or getattr(engine.buffer, "assisted", False) or task.physical.perception is None
                or not isinstance(engine.critic, V1GCritic)):
            raise ValueError("Fused imagination covers the sensed wrist-frame task without failure head and assistance")
        self.engine = engine
        _channel_keys(engine.device)  # made before the compiler asks for it
        self.gradient_limit = ADJOINT_CLIP
        self.keys = None  # order of the running-state tensors, fixed by the first rollout
        self.tracked = None  # which running-state tensors carry a gradient once the rollout is under way
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        if ROLE_CREDIT:  # two backward passes through one rollout: the compiled backward must not reuse the memory of saved tensors
            torch._functorch.config.donated_buffer = False
        options = {"triton.cudagraphs": False} if backend == "inductor" else None
        for name in ("policy", "dynamics", "depth_poses", "judge", "observe"):
            setattr(self, name, torch.compile(getattr(self, "_" + name), dynamic=False, fullgraph=True, backend=backend, options=options))

    def _observe(self, state, memory, sim):
        task = self.engine.task
        state, memory = TrackingState(*state), dict(zip(self.keys, memory, strict=True))
        sensed = task.physical.perception.perceive(state, memory["perception"], memory["steps"])
        return observation(sensed, task.current_goal(memory), unpack_history(memory), sim[:, :3], domain=domain_columns(sim))

    # One control interval in three compiled pieces: a single one needs minutes to compile, its cost grows faster than its size.

    def _policy(self, state, memory, sim, probe):
        engine, task = self.engine, self.engine.task
        perception = task.physical.perception
        state, memory = TrackingState(*state), dict(zip(self.keys, memory, strict=True))
        goal = task.current_goal(memory)
        sensed = perception.perceive(state, memory["perception"], memory["steps"])
        obs = observation(sensed, goal, unpack_history(memory), sim[:, :3], domain=domain_columns(sim))
        action = engine.actor.simulation_action(obs) + probe  # zeros; their gradient is the action's
        decoded = task.decode(action, memory, goal=goal)
        sent = Command(perception.hand_command(memory["perception"], decoded.issued.finger_q),
                       perception.sent_wrist(memory["perception"], state.wrist_pose, decoded.issued.wrist_pose, tracking=state))
        return obs, task.commands.encode(sent), (
            decoded.raw_action, decoded.bounded_action, decoded.requested.finger_q, decoded.requested.wrist_pose,
            decoded.issued.finger_q, decoded.issued.wrist_pose, decoded.issued_wrist_twist, decoded.command_infeasible)

    def _dynamics(self, x, command, aux, sim, alive):
        x1 = torch.where(alive[:, None], self.engine.wm(x, command, aux, sim), x)
        following = self.engine.task.codec.decode(x1)
        return x1, own(getattr(following, name) for name in STATE_FIELDS)

    def _depth_poses(self, state, following, memory, issued_wrist):
        """What to ask the collision query of an object that is not a single box."""
        previous_wrist = dict(zip(self.keys, memory, strict=True))["previous_wrist_pose"]
        return self.engine.task._penetration_geometry.interval_poses(
            TrackingState(*state), TrackingState(*following), previous_wrist, issued_wrist)

    def _judge(self, x1, state, following, memory, decoded, alive, survival, records):
        task = self.engine.task
        perception = task.physical.perception
        state, following = TrackingState(*state), TrackingState(*following)
        memory = dict(zip(self.keys, memory, strict=True))
        raw, bounded, q, wrist, issued_q, issued_wrist, twist, infeasible = decoded
        decoded = DecodedAction(raw, bounded, Command(q, wrist), Command(issued_q, issued_wrist), twist, infeasible,
                                task.physical.config.action)
        outcome = task.evaluate_transition(x1, memory, decoded, state=following, goal=task.current_goal(memory), previous=state,
                                           depth_records=records)
        terminated = outcome.transition.terminated | ~alive
        truncated = outcome.transition.truncated & ~terminated
        discount = (~terminated).to(x1.dtype)
        reward = torch.where(alive, outcome.scores.total, 0.)
        credited = ()
        if ROLE_CREDIT:  # the reward of the hands' own motion, and how much each hand has to do with the object
            hands = task.reward_config.hand_weight * outcome.scores.hand_tracking - outcome.scores.regularization
            coming = (memory["cursor"] + 1).clamp_max(task.physical.limit(memory["cursor"]) - 1)
            credited = torch.where(alive, hands, 0.), task.physical.ref["object_credit"][coming]
        advanced = task.advance_memory(x1, memory, raw, None, outcome, None)
        advanced["perception"] = perception.advance(memory["perception"], following, advanced["steps"], issued_q, issued_wrist)
        memory = {key: torch.where(alive.view(-1, *([1] * (value.ndim - 1))), advanced[key], value)
                  for key, value in memory.items()}
        return (own(memory[key] for key in self.keys), *own((task.auxiliary(memory),)), ~terminated & ~truncated,
                survival * discount * (~truncated), reward, discount, truncated, credited)

    def step(self, x, state, memory, aux, sim, alive, survival, probe, *, compiled=True):
        policy, dynamics, poses, judge = ((self.policy, self.dynamics, self.depth_poses, self.judge) if compiled else
                                          (self._policy, self._dynamics, self._depth_poses, self._judge))
        obs, command, decoded = policy(state, memory, sim, probe)
        x1, following = dynamics(x, command, aux, sim, alive)
        depth, records = self.engine.task._penetration_geometry, None
        if isinstance(depth, CompoundDepth):  # MuJoCo Warp, no gradient: between the compiled pieces
            with torch.no_grad():
                records = depth.query(*(value.detach().contiguous() for value in poses(state, following, memory, decoded[5])))
        return x1, following, *judge(x1, state, following, memory, decoded, alive, survival, records), obs

    def _track(self, x, state, memory, aux, sim, alive, survival):
        """The gradient reaches the delayed and filtered quantities only after a few intervals, and the compiler makes a new
        version of the step each time one more tensor carries it. An uncompiled rollout finds the final set; marking those
        tensors from the first interval on leaves one version. Nothing asks for the gradient of the starting values."""
        for _ in range(self.engine.cfg.horizon):
            probe = x.new_zeros((len(x), self.engine.task.action_dim), requires_grad=True)
            x, state, memory, aux, alive, survival, *_ = self.step(
                x, state, memory, aux, sim, alive, survival, probe, compiled=False)
        return tuple(tuple(value.requires_grad for value in values) for values in ((x, aux, survival), state, memory))

    def rollout(self, x, encoded_memory, aux, sim):
        """Every per-step tensor of _actor_gradient, stacked over the horizon, and the probes that carry the action gradient."""
        task, horizon = self.engine.task, self.engine.cfg.horizon
        memory = task.decode_memory(encoded_memory)
        self.keys = tuple(memory)
        alive = memory["cursor"] < task.physical.limit(memory["cursor"]) - 1
        survival = alive.to(x.dtype)
        first = task.codec.decode(x)
        state = tuple(getattr(first, name) for name in STATE_FIELDS)
        # Distinct contiguous buffers: the compiled step then sees the same layout at every interval.
        memory, state, (x, aux, survival) = own(memory[key] for key in self.keys), own(state), own((x, aux, survival))
        if self.tracked is None:
            self.tracked = self._track(x, state, memory, aux, sim, alive, survival)
        for values, tracked in zip(((x, aux, survival), state, memory), self.tracked, strict=True):
            for value, needed in zip(values, tracked, strict=True):
                value.requires_grad_(needed)
        probes = [x.new_zeros((len(x), task.action_dim), requires_grad=True) for _ in range(horizon)]
        features, rewards, masks, discounts, truncations, starts, credits = [], [], [], [], [], [], []
        for probe in probes:
            masks.append(alive)
            starts.append(survival)
            x, state, memory, aux, alive, survival, reward, discount, truncated, credited, obs = self.step(
                x, state, memory, aux, sim, alive, survival, probe)
            if self.gradient_limit:
                (x, aux, survival), state, memory = limit_gradient(self.gradient_limit, (x, aux, survival), state, memory)
            features.append(obs)
            rewards.append(reward)
            discounts.append(discount)
            truncations.append(truncated)
            credits.append(credited)
        features.append(self.observe(state, memory, sim))
        return (*map(torch.stack, (features, rewards, discounts, truncations, starts, masks)), survival, probes,
                tuple(map(torch.stack, zip(*credits))))

    def actor_gradient(self, x, encoded_memory, aux, sim, bootstrap_weight, use_failure, recalibration, zero_action_weight=None):
        if zero_action_weight is not None:
            raise ValueError("Fused imagination has no zero-action study")
        from .online_engine import lambda_targets

        engine, cfg = self.engine, self.engine.cfg
        features, rewards, discounts, truncations, starts, alive_mask, survival, probes, credited = self.rollout(x, encoded_memory, aux, sim)
        seen, features = features, engine.critic.simulation_input(features)
        values = engine.limit_value(engine.target_critic(features)) * recalibration
        gamma = engine.horizon_discounts
        objective = (gamma * starts * rewards).sum(0)
        timeout_value = (cfg.gamma * gamma * starts * discounts * truncations * values[1:]).sum(0)
        horizon_value = (cfg.gamma**cfg.horizon) * survival * values[-1]
        loss = -(objective + bootstrap_weight * (timeout_value + horizon_value)).mean()
        params = tuple(engine.actor.parameters())
        if ROLE_CREDIT:  # as in _actor_gradient: the object's result teaches a hand only as far as that hand has part in it
            hands, credit = credited
            own_loss = -(gamma * starts.detach() * hands).sum(0).mean()
            everything = torch.stack(torch.autograd.grad(loss, probes, retain_graph=True))
            alone = torch.stack(torch.autograd.grad(own_loss, probes))
            credit = credit[..., engine.action_owners]
            routed = credit * everything + (1. - credit) * alone
            again = engine.actor.simulation_action(seen[:-1].detach().flatten(0, 1))
            gradients = (*torch.autograd.grad(again, params, routed.flatten(0, 1)), *routed)
        else:
            gradients = torch.autograd.grad(loss, (*params, *probes))
        act_grad = torch.stack(gradients[len(params):]).detach()
        act_denom = alive_mask.sum().clamp_min(1) * act_grad.shape[-1]
        stats = dict(
            actor_loss=loss.detach(),
            imagined_return=objective.detach().mean(),
            imagined_survival=survival.detach().mean(),
            imag_active_intervals=alive_mask.sum(),
            imagined_transitions=alive_mask.new_full((), alive_mask.numel(), dtype=torch.long),
            action_gradient_nonzero_fraction=((act_grad.abs() > 1e-12) & alive_mask[..., None]).sum() / act_denom,
            left_finger_gradient_norm=act_grad[..., :20].norm(),
            right_finger_gradient_norm=act_grad[..., 20:40].norm(),
            wrist_action_gradient_norm=act_grad[..., 40:].norm(),
            actor_bootstrap_weight=bootstrap_weight.detach(),
        )
        if ROLE_CREDIT:
            idle = (credit == 0) & alive_mask[..., None]
            stats["idle_hand_object_pull"] = ((everything - alone).square() * idle).sum().sqrt()
            stats["idle_hand_own_pull"] = (alone.square() * idle).sum().sqrt()
        targets = lambda_targets(rewards.detach(), discounts.detach(), truncations, values[1:].detach(), cfg.gamma, cfg.lam)
        return stats, engine.anchored(gradients[:len(params)], seen[:-1], alive_mask, stats), (features[:-1].detach(), engine.limit_value(targets), starts.detach())
