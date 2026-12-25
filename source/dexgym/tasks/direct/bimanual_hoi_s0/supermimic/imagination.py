"""The imagined rollout of the policy update with every control interval fused by TorchInductor (DEXGYM_FUSED_IMAGINATION=1).

Same arithmetic as OnlineCubeEngine._actor_gradient. There one imagined interval runs as a few thousand separate small GPU
kernels (sensing, observation, command, world model, reward, counters) on only 1024 rows, so the time goes into starting
kernels. Here one interval is a single compiled function, called horizon times; the policy CUDA graph then records the fused
kernels. Rounding differs in the last digits, nothing else does.
"""

import os

import torch

from ..mdp import ROLE_CREDIT, Command, TrackingState, observation
from .online_observation import V1GCritic
from .task_adapter import domain_columns, unpack_history

FUSED = os.environ.get("DEXGYM_FUSED_IMAGINATION") == "1"
STATE_FIELDS = ("finger_q", "finger_qd", "wrist_pose", "wrist_twist", "object_pose", "object_twist", "hand_points", "surface_distance")


class FusedImagination:
    def __init__(self, engine, *, backend="inductor"):
        cfg, task = engine.cfg, engine.task
        if (ROLE_CREDIT or cfg.failure_head or getattr(engine.buffer, "assisted", False) or task.physical.perception is None
                or not isinstance(engine.critic, V1GCritic)):
            raise ValueError("Fused imagination covers the sensed wrist-frame task without role credit, failure head and assistance")
        self.engine = engine
        self.keys = None  # order of the running-state tensors, fixed by the first rollout
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        options = {"triton.cudagraphs": False} if backend == "inductor" else None
        self.step = torch.compile(self._step, dynamic=False, fullgraph=True, backend=backend, options=options)
        self.observe = torch.compile(self._observe, dynamic=False, fullgraph=True, backend=backend, options=options)

    def _observe(self, state, memory, sim):
        task = self.engine.task
        state, memory = TrackingState(*state), dict(zip(self.keys, memory, strict=True))
        sensed = task.physical.perception.perceive(state, memory["perception"], memory["steps"])
        return observation(sensed, task.current_goal(memory), unpack_history(memory), sim[:, :3], domain=domain_columns(sim))

    def _step(self, x, state, memory, aux, sim, alive, survival, probe):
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
        command = task.commands.encode(sent)
        x1 = torch.where(alive[:, None], engine.wm(x, command, aux, sim), x)
        following = task.codec.decode(x1)
        outcome = task.evaluate_transition(x1, memory, decoded, state=following, goal=goal, previous=state)
        terminated = outcome.transition.terminated | ~alive
        truncated = outcome.transition.truncated & ~terminated
        discount = (~terminated).to(x.dtype)
        reward = torch.where(alive, outcome.scores.total, 0.)
        advanced = task.advance_memory(x1, memory, action, command, outcome, None)
        advanced["perception"] = perception.advance(memory["perception"], following, advanced["steps"],
                                                    decoded.issued.finger_q, decoded.issued.wrist_pose)
        memory = {key: torch.where(alive.view(-1, *([1] * (value.ndim - 1))), advanced[key], value)
                  for key, value in memory.items()}
        return (x1, tuple(getattr(following, name) for name in STATE_FIELDS), tuple(memory[key] for key in self.keys),
                task.auxiliary(memory), ~terminated & ~truncated, survival * discount * (~truncated),
                obs, reward, discount, truncated)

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
        memory = tuple(memory[key].contiguous().clone() for key in self.keys)
        state = tuple(value.contiguous().clone() for value in state)
        aux = aux.contiguous().clone()
        probes = [x.new_zeros((len(x), task.action_dim), requires_grad=True) for _ in range(horizon)]
        features, rewards, masks, discounts, truncations, starts = [], [], [], [], [], []
        for probe in probes:
            masks.append(alive)
            starts.append(survival)
            x, state, memory, aux, alive, survival, obs, reward, discount, truncated = self.step(
                x, state, memory, aux, sim, alive, survival, probe)
            features.append(obs)
            rewards.append(reward)
            discounts.append(discount)
            truncations.append(truncated)
        features.append(self.observe(state, memory, sim))
        return (*map(torch.stack, (features, rewards, discounts, truncations, starts, masks)), survival, probes)

    def actor_gradient(self, x, encoded_memory, aux, sim, bootstrap_weight, use_failure, recalibration, zero_action_weight=None):
        if zero_action_weight is not None:
            raise ValueError("Fused imagination has no zero-action study")
        from .online_engine import lambda_targets

        engine, cfg = self.engine, self.engine.cfg
        features, rewards, discounts, truncations, starts, alive_mask, survival, probes = self.rollout(x, encoded_memory, aux, sim)
        features = engine.critic.simulation_input(features)
        values = engine.limit_value(engine.critic(features)) * recalibration
        gamma = engine.horizon_discounts
        objective = (gamma * starts * rewards).sum(0)
        timeout_value = (cfg.gamma * gamma * starts * discounts * truncations * values[1:]).sum(0)
        horizon_value = (cfg.gamma**cfg.horizon) * survival * values[-1]
        loss = -(objective + bootstrap_weight * (timeout_value + horizon_value)).mean()
        params = tuple(engine.actor.parameters())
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
        targets = lambda_targets(rewards.detach(), discounts.detach(), truncations, values[1:].detach(), cfg.gamma, cfg.lam)
        return stats, gradients[:len(params)], (features[:-1].detach(), engine.limit_value(targets), starts.detach())
