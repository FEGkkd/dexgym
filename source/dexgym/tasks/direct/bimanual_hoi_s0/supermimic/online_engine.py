"""From-scratch Cube1 collection, D0 imagination and shared SuperMimic optimization."""

import copy
import math
import os
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from dexgym.algorithms.supermimic.dex_reference.engine import SuperMimicEngine
from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph
from dexgym.algorithms.supermimic.dex_reference.networks import Critic, FailureHead

from ..assets.object_assets import graph_object
from ..domain import gap_level
from ..mdp import OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE, ROLE_CREDIT, Command, bound_action, observation
from .hand_branches import ACTION_OWNERS
from .online_observation import (
    V1G_ACTOR_LR, V1G_INPUT_DIM, OnlineActor, V1GActor, V1GCritic, migrate_actor_optimizer,
    migrate_actor_state, module_digest,
)
from .task_adapter import domain_columns
from .replay import PhysicalReplayEnv
from .online_task_version import critic_recalibration_fraction
from .weight_average import WeightAverage
from .task_adapter import CubeTask, unpack_history


def lambda_targets(rewards, discounts, truncated, next_values, gamma, lam):
    """True terminations have zero discount. Timeouts bootstrap without another rollout step."""
    tail = next_values[-1]
    result = []
    for step in reversed(range(len(rewards))):
        next_value = next_values[step]
        continuation = torch.where(truncated[step], next_value, tail)
        tail = rewards[step] + gamma * discounts[step] * ((1 - lam) * next_value + lam * continuation)
        result.append(tail)
    return torch.stack(result[::-1])


# DEXGYM_ACTOR_LR_RAMP="SCALE,FIRST,LAST": see _ramp_actor_lr.
ACTOR_LR_RAMP = tuple(float(x) for x in os.environ.get("DEXGYM_ACTOR_LR_RAMP", "").split(",") if x)
# DEXGYM_TARGET_CRITIC=0.98: values for the policy and for the critic's own targets come from a running average of the critic, moved by the
# rest after every iteration (needs DEXGYM_FUSED_IMAGINATION=1).
TARGET_CRITIC = float(os.environ.get("DEXGYM_TARGET_CRITIC", 0))
# DEXGYM_AVERAGED_ACTOR=0.995: also keep this running average of the actor's weights and save it as checkpoint_N.averaged.actor.pt.
AVERAGED_ACTOR = float(os.environ.get("DEXGYM_AVERAGED_ACTOR", 0))
# DEXGYM_ACTOR_ANCHOR="FILE.actor.pt,WEIGHT": a run that goes on from a good policy to repair one place stays near it everywhere else.  Every imagined control
# costs WEIGHT times the squared distance (summed over the 52 actions) between this policy's action and the one of the policy in FILE.  Why (take6, 2026-12-26):
# without it the policy drifts at a constant pace, fastest at the turn at 4 s (squared distance there .20, .67, 1.02 after 500, 2000, 3000 iterations of r22), the
# training reward stays flat and the exam loses 4, 10, 17 of 20 tries at that turn.
ACTOR_ANCHOR = os.environ.get("DEXGYM_ACTOR_ANCHOR") or None
if ACTOR_ANCHOR is not None:
    ACTOR_ANCHOR = (ACTOR_ANCHOR.rpartition(",")[0], float(ACTOR_ANCHOR.rpartition(",")[2]))
    if not ACTOR_ANCHOR[0] or not ACTOR_ANCHOR[1] > 0.:
        raise ValueError('DEXGYM_ACTOR_ANCHOR="FILE.actor.pt,WEIGHT" needs a policy file and a weight above 0')


def anchor_pull(actor, anchor, weight, seen, alive):
    """Gradient of the anchor's cost with respect to the actor's parameters, and the mean squared distance.  seen: (time, batch, observation), the cost is summed over time and averaged over the batch as the policy's loss is."""
    flat = seen.detach().flatten(0, 1)
    action = actor.simulation_action(flat)
    with torch.no_grad():
        gap = (action - anchor.simulation_action(flat)) * alive.flatten()[:, None]
        distance = gap.square().sum() / alive.sum().clamp_min(1)
    return torch.autograd.grad(action, tuple(actor.parameters()), 2. * weight * gap / seen.shape[1]), distance


class _PolicyGradientGraph:
    """Policy CUDA work only. Capture never updates weights, optimizers or RNG."""

    def __init__(self, engine, compute, *, uses_reward=False):
        self.engine = engine
        self.compute = compute
        self.uses_reward = uses_reward
        self.reset()

    def reset(self):
        self.graph = self.signature = self.inputs = self.outputs = None

    def __call__(self, inputs):
        engine = self.engine
        signature = (
            tuple((value.shape, value.dtype, value.device) for value in inputs),
            tuple(tensor.data_ptr() for module in engine.modules().values()
                  for tensor in (*module.parameters(), *module.buffers())),
            engine.cfg,
            engine.task.physical.config.reward if self.uses_reward else None,
            engine.task.physical.config.action,
            engine.task.physical.config.horizon,
        )
        if signature != self.signature:
            self.reset()
            self.inputs = tuple(value.detach().clone() for value in inputs)
            caller = torch.cuda.current_stream(engine.device)
            side = torch.cuda.Stream(engine.device)
            side.wait_stream(caller)
            try:
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self.compute(*self.inputs)
                caller.wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    self.outputs = self.compute(*self.inputs)
            except Exception:
                self.reset()
                raise
            self.graph = graph
            self.signature = signature
        else:
            for saved, value in zip(self.inputs, inputs, strict=True):
                saved.copy_(value)
        self.graph.replay()
        return self.outputs


class OnlineCubeEngine(SuperMimicEngine):
    """Use the shared actor, critic, failure head and optimizers with D0 next states."""

    def __init__(self, physical_env, cfg, log_dir, *, world_model, replay, backend="eager",
                 exploration_seed=None, critic_calibration_steps=100, actor_observation_dim=OBSERVATION_DIM,
                 v1g=False, study_variant="e1"):
        self.env = PhysicalReplayEnv(physical_env)
        self.task = CubeTask(physical_env, engine_env=self.env)
        self.v1g = v1g
        self.study_variant = study_variant
        self.task.task_id = ("bimanual_hoi_s0_remote_controller_supermimic_v1g" if v1g
                             else "bimanual_hoi_s0_cube1_supermimic_v1f")
        self.task.freeze_actor_norm = False
        self.cfg = cfg
        self.device = self.task.device
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if backend not in {"eager", "cuda_graph"} or (backend == "cuda_graph" and self.device.type != "cuda"):
            raise ValueError("Expected eager execution or CUDA graph on a CUDA device")
        self.backend = backend
        self.task_version = "Task-R0"
        self.grouped_exploration = None
        self.freeze_policy_normalizers = False
        if v1g:
            from .v1g_contract import (
                EXPLORATION_ACTION_NOISE, STUDY_TASKS, TASK_VERSION, study_exploration,
            )

            if cfg.actor_lr != V1G_ACTOR_LR or cfg.action_noise != EXPLORATION_ACTION_NOISE:
                raise ValueError("V1-G requires its fixed actor learning rate and collection exploration")
            self.task_version = STUDY_TASKS.get(study_variant, TASK_VERSION)
            self.actor = V1GActor().to(self.device)
            self.action_owners = ACTION_OWNERS.to(self.device)
            action_scale = physical_env.config.action
            std = study_exploration(study_variant)
            self.grouped_exploration = self.actor.net[-1].bias.new_tensor(
                [std["finger_std_rad"] / action_scale.finger_rad] * 40
                + [std["wrist_translation_std_m_per_axis"] / action_scale.translation_m] * 6
                + [std["wrist_rotation_std_rad_per_axis"] / action_scale.rotation_rad] * 6
            )
        else:
            self.actor = OnlineActor(actor_observation_dim).to(self.device)
        self.critic = (V1GCritic() if v1g else Critic(self.task.context_dim, amp=False)).to(self.device)
        self.critic_calibration_source = None
        self.fail_head = FailureHead(self.task.command_dim, self.task.state_dim).to(self.device)
        with torch.no_grad():
            self.fail_head.net[-1].bias.fill_(-4.0)
            self.critic.net[-1].bias.zero_()
        self.target_critic, self.target_critic_ready = self.critic, False  # not ready: also after loading a checkpoint
        if TARGET_CRITIC:
            if os.environ.get("DEXGYM_FUSED_IMAGINATION") != "1":
                raise ValueError("DEXGYM_TARGET_CRITIC needs DEXGYM_FUSED_IMAGINATION=1")
            self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.policy_ema = None
        self.wm = world_model.to(self.device)
        self.buffer = replay
        self.optimizers, self.muon_optimizers = self.make_optimizers()
        if cfg.actor_lr is not None:
            for optimizer in self.optimizers_for("actor"):
                for group in optimizer.param_groups:
                    group["lr"] = cfg.actor_lr
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(cfg.seed + 17 if exploration_seed is None else exploration_seed)
        self.critic_calibration_steps = critic_calibration_steps
        self.reward_calibration_start_policy_update = None
        self.obs = self.env.reset()[0]["policy"]
        self.real_critic_batch = None
        self.iteration = self.sim_steps = 0
        self.wm_updates = self.policy_updates = self.critic_updates = 0
        self.actor_average = WeightAverage.from_environment()
        self.solver_substeps = torch.zeros((), device=self.device, dtype=torch.long)
        self.horizon_discounts = torch.tensor([cfg.gamma**step for step in range(cfg.horizon)],
                                              device=self.device, dtype=torch.float32).unsqueeze(-1)
        self.started_at = time.perf_counter()
        self.wall_offset = 0.0
        self.last_gradients = {}
        graph = backend == "cuda_graph"
        self.wm_update_names = ("wm", "fail_head") if cfg.failure_head else ("wm",)
        self.wm_loss_keys = ("wm_loss", "failure_loss")[:len(self.wm_update_names)]
        self.wm_gradient_graph = WorldModelGradientGraph(self, names=self.wm_update_names) if graph else None
        from .imagination import FUSED, FusedImagination

        from ..fused_step import FUSED_STEP, StepParts

        if FUSED_STEP and self.device.type == "cuda":
            self.task.physical.fused = StepParts(self.task.physical)
        self.averaged_actor = None  # DEXGYM_AVERAGED_ACTOR
        self.anchor = None
        if ACTOR_ANCHOR is not None:
            from .online_observation import load_v1g_actor

            self.anchor = load_v1g_actor(ACTOR_ANCHOR[0])[0].to(self.device).eval().requires_grad_(False)
        actor_gradient = FusedImagination(self).actor_gradient if FUSED else self._actor_gradient
        self.actor_gradient_graph = _PolicyGradientGraph(self, actor_gradient, uses_reward=True) if graph else None
        self.critic_gradient_graph = _PolicyGradientGraph(self, self._critic_gradient) if graph else None
        self.compiled_world_model = False
        self._wm_update_graph = None

    def use_compiled_world_model(self):
        """Fuse the FP32 WM rollout loss with TorchInductor.

        The loss terms, precision and optimizer path are unchanged; the many small per-step
        geometry, codec and keypoint kernels are fused. Inductor's backward cannot be recorded
        inside the explicit WM gradient graph (it touches the legacy stream), so the compiled
        loss replaces that one graph. The actor and critic graphs are kept: compiling the
        actor imagination measured no gain.
        """
        if self.compiled_world_model:
            return
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        self.world_model_losses = torch.compile(self.world_model_losses, dynamic=False)
        self.wm_gradient_graph = None
        self.compiled_world_model = True

    def _single_world_model_loss(self, batch):
        (loss,), stats = self.world_model_losses(batch)
        return loss, stats

    def use_world_model_update_graph(self):
        """Capture the compiled Cube1 WM loss, gradient clipping and fused Adam step."""
        if self._wm_update_graph is not None:
            return
        if (self.device.type != "cuda" or not self.compiled_world_model
                or not self.v1g or not graph_object(self.task.physical.reference.object_asset_id)
                or self.wm_update_names != ("wm",)):
            raise ValueError("The WM update graph requires the CUDA Cube1 learner with a single compiled WM loss")
        (optimizer,) = self.optimizers_for("wm")
        if not isinstance(optimizer, torch.optim.Adam) or any(
                not group.get("fused") for group in optimizer.param_groups):
            raise ValueError("The WM update graph requires the existing fused Adam optimizer")
        for group in optimizer.param_groups:
            group["capturable"] = True
        from .wm_update_graph import WorldModelUpdateGraph

        self._wm_update_graph = WorldModelUpdateGraph(self._single_world_model_loss, optimizer,
                                                     tuple(self.wm.parameters()))

    @torch.no_grad()
    def collect(self, steps):
        if steps < 1:
            raise ValueError("Collection requires at least one physical control interval")
        stats = []
        real_critic_rows = deque(maxlen=self.cfg.wm_window)
        physical = self.task.physical
        competence = getattr(self, "competence", None)
        phased = competence is not None and competence.config.phase_levels
        ramp = None if phased else getattr(self, "robustness_ramp", None)
        if ramp is not None:
            # New episodes start with the curriculum's current noise and randomization level.
            first, last = ramp
            level = min(1., max(0., (self.iteration - first) / max(1, last - first)))
            # Physics randomization runs at full range from the prefill on, so the frozen world-model
            # normalizers see its context spread; only the sensing perturbations follow the ramp.
            if physical.perception is not None:
                physical.perception.scale = level
        arm = None if phased else getattr(self, "arm_ramp", None)
        if arm is not None and physical.perception is not None:
            first, last = arm
            # The modeled arm tightens from a nearly instantaneous wrist to the real limits.
            physical.perception.arm_scale = min(1., max(.05, (self.iteration - first) / max(1, last - first)))
        if physical.perception is not None:
            physical.perception.set_gap(self.iteration, self.device)
        if getattr(physical, "domain", None) is not None:
            physical.domain.gap = gap_level(self.iteration)
        if phased:
            competence.iteration = self.iteration
            if competence.config.late_wm_batches and float(competence.levels.mean()) >= .95:
                self.wm_batches_override = competence.config.late_wm_batches
        elif competence is not None and competence.config.gate_disturbance and physical.perception is not None:
            physical.perception.scale, physical.perception.arm_scale = competence.advance_level(self.iteration)
            if competence.level >= 1. and competence.config.late_wm_batches:
                self.wm_batches_override = competence.config.late_wm_batches
        for _ in range(steps):
            x, memory, aux = self.task.read()
            context = physical.sim_context
            packed_memory = self.task.encode_memory(memory)
            current = self.obs
            observed = torch.isfinite(current).all(-1) & torch.isfinite(x).all(-1)
            observed &= torch.isfinite(packed_memory).all(-1)
            actor_input = self.actor.simulation_input(current)
            critic_input = actor_input if self.v1g else current
            if not self.freeze_policy_normalizers:
                self.actor.norm.update_masked(actor_input, observed)
                self.critic.norm.update_masked(critic_input, observed)
            action = self.actor(torch.where(observed[:, None], actor_input, 0.))
            if self.cfg.action_noise:
                noise = torch.randn(action.shape, generator=self.generator, device=self.device)
                std = self.cfg.action_noise if self.grouped_exploration is None else self.grouped_exploration
                action = bound_action(action + std * noise.clamp(-2., 2.))
            observations, reward, terminated, truncated, info = self.env.step(action)
            cap = self.env.transition
            fields = cap["replay_fields"]
            command_error = (cap["u"] - cap["c"]).abs().amax(-1)
            matched = torch.isfinite(command_error) & (command_error <= 2e-5)
            valid = cap["valid"] & observed & matched & torch.isfinite(reward)
            done = terminated | truncated
            finite_terminal = torch.isfinite(info["terminal_observation"]).all(-1)
            self.obs = observations["policy"]
            applied = ({"support_wrench": self.task.physical.applied_training_wrench}
                       if getattr(self.buffer, "assisted", False) else {})
            if getattr(self.buffer, "domain", False):
                applied["sim"] = context
            # The critic still learns from the real returns of pushed steps; the world model would only learn noise.
            unmodelled = getattr(self.task.physical, "unmodelled", None)
            predictable = valid if unmodelled is None else valid & ~unmodelled
            self.buffer.add(dict(
                x=x, x1=cap["x1"], u=cap["c"], aux=aux, m=packed_memory, reward=reward,
                done=done, terminated=terminated, truncated=truncated, valid=predictable,
                safety_failure=cap["safety_failure"], episode_id=fields["episode_id"],
                reference_cursor=fields["reference_cursor"], next_reference_cursor=fields["next_reference_cursor"],
                imagination_valid=predictable & ~fields["command_infeasible"] & ~cap["safety_failure"],
                **applied,
            ))
            terminal = info["terminal_observation"]
            real_critic_rows.append((
                critic_input, self.critic.simulation_input(terminal) if self.v1g else terminal,
                reward, terminated, done, fields["episode_id"],
                valid & finite_terminal,
            ))
            self.sim_steps += self.env.num_envs
            self.solver_substeps += fields["physical_substeps"].sum()
            contact = fields["contact_fraction"].unflatten(-1, (2, 6)).gt(0.).any(-1)
            bounded = fields["bounded_action"]
            wrist_residual = bounded[:, 40:].unflatten(-1, (2, 2, 3)).norm(dim=-1)
            stats.append(dict(
                reward=reward.mean(),
                valid_fraction=valid.float().mean(),
                physical_valid_transitions=valid.sum(),
                physical_full_intervals=cap["full_step"].sum(),
                physical_solver_substeps=fields["physical_substeps"].sum(),
                command_mismatch=(~matched).sum(),
                command_infeasible=fields["command_infeasible"].sum(),
                numerical_failure=fields["numerical_failure"].sum(),
                solver_overflow=fields["solver_overflow"].sum(),
                partial_interval=fields["partial_interval"].sum(),
                reference_end=fields["reference_end"].sum(),
                task_failure=fields["task_failure"].sum(),
                hand_object_penetration_failures=fields["hand_object_penetration_failure"].sum(),
                truncated=truncated.sum(),
                drop_rate=cap["drop"].float().mean(),
                object_tracking_reward=fields["object_tracking_reward"].mean(),
                hand_tracking_reward=fields["hand_tracking_reward"].mean(),
                action_regularization=fields["action_regularization"].mean(),
                action_saturation=bounded.abs().ge(.9999).float().mean(),
                wrist_translation_saturation=wrist_residual[:, 0].ge(.9999).float().mean(),
                wrist_rotation_saturation=wrist_residual[:, 1].ge(.9999).float().mean(),
                contact_left=contact[:, 0].float().mean(),
                contact_right=contact[:, 1].float().mean(),
                contact_both=contact.all(-1).float().mean(),
                max_object_penetration_m=torch.nan_to_num(cap["depth"], nan=0.).max(),
            ))
        # The actual terminal observation is captured before auto-reset. Keep only the most
        # recent return segments on the device for value calibration.
        self.real_critic_batch = tuple(torch.stack(values) for values in zip(*real_critic_rows, strict=True))
        result = {}
        for name, value in stats[0].items():
            series = torch.stack([row[name] for row in stats])
            if name.startswith("max_"):
                result[name] = series.max()
            else:
                result[name] = series.mean() if value.is_floating_point() else series.sum()
        return result

    def _apply(self, name, loss, gradients):
        parameters = tuple(self.modules()[name].parameters())
        for parameter, gradient in zip(parameters, gradients, strict=True):
            # The fused optimizers need the memory order of the parameter; einsum gradients can come transposed.
            parameter.grad = gradient if gradient.stride() == parameter.stride() else gradient.contiguous()
        norm = nn.utils.clip_grad_norm_(parameters, 1.)
        torch._assert_async(torch.isfinite(loss.detach()) & torch.isfinite(norm), f"Nonfinite {name} update")
        for optimizer in self.optimizers_for(name):
            optimizer.step()
        self.last_gradients[name] = norm.detach()
        return norm.detach()

    def world_model_losses(self, batch):
        from .online_dynamics import d0_losses

        failure = self.fail_head if self.cfg.failure_head else None
        return d0_losses(self.wm, failure, batch, self.task.simulator_context)

    def _world_model_gradient(self, batch):
        losses, stats = self.world_model_losses(batch)
        gradients = tuple(
            torch.autograd.grad(loss, tuple(self.modules()[name].parameters()))
            for name, loss in zip(self.wm_update_names, losses, strict=True)
        )
        return losses, stats, gradients

    @staticmethod
    def _world_model_graph_inputs(batch):
        # Pass only fields consumed by D0. Replay still samples and counts
        # the same complete window, advancing the same RNG as the baseline.
        fields = ("x", "x1", "u", "aux", "mask", "full_step", "env", "sim", "gravity_z", "support_wrench")
        return {name: batch[name] for name in fields if name in batch}

    def fit_world_model(self, *, timing=None):
        if timing is None:
            batch = self.buffer.sample(self.cfg.wm_batch, self.cfg.wm_window)
            return self._fit_world_model_batch(batch)
        batch = self.buffer.sample(self.cfg.wm_batch, self.cfg.wm_window, timing=timing)
        with timing.measure_update(self.device):
            return self._fit_world_model_batch(batch)

    def _fit_world_model_batch(self, batch):
        if self._wm_update_graph is not None:
            stats, norm = self._wm_update_graph(self._world_model_graph_inputs(batch))
            self.last_gradients["wm"] = norm
            self.wm_updates += 1
            return stats
        if self.wm_gradient_graph is None:
            losses, stats, gradients = self._world_model_gradient(batch)
        else:
            stats, gradients = self.wm_gradient_graph(batch)
            losses = tuple(stats[key] for key in self.wm_loss_keys)
        for name, loss, values in zip(self.wm_update_names, losses, gradients, strict=True):
            self._apply(name, loss, values)
        self.wm_updates += 1
        return {name: value.detach().clone() for name, value in stats.items()}

    def _actor_gradient(self, x, encoded_memory, aux, sim, bootstrap_weight, use_failure, recalibration,
                        zero_action_weight=None):
        cfg, task = self.cfg, self.task
        memory = task.decode_memory(encoded_memory)
        features, actions, rewards = [], [], []
        own_rewards, credits = [], []  # role credit: rewards of the hands' own motion, object credit of each hand
        masks, discounts, truncations, starts = [], [], [], []
        alive = memory["cursor"] < task.physical.limit(memory["cursor"]) - 1
        survival = alive.to(x.dtype)
        domain = domain_columns(sim)
        state = task.codec.decode(x)
        perception = task.physical.perception if "perception" in memory else None
        sensed = ((lambda state, memory: state) if perception is None else
                  (lambda state, memory: perception.perceive(state, memory["perception"], memory["steps"])))
        for _ in range(cfg.horizon):
            goal = task.current_goal(memory)
            obs = observation(sensed(state, memory), goal, unpack_history(memory), sim[:, :3], domain=domain)
            action = self.actor.simulation_action(obs)
            decoded = task.decode(action, memory, goal=goal)
            sent = decoded.issued
            if perception is not None:
                sent = Command(perception.hand_command(memory["perception"], sent.finger_q),
                               perception.sent_wrist(memory["perception"], state.wrist_pose,
                                                     sent.wrist_pose, tracking=state))
            command = task.commands.encode(sent)
            command_context = sim
            if getattr(self.buffer, "assisted", False):
                cursor = (memory["cursor"] + 1).clamp_max(task.physical.limit(memory["cursor"]) - 1)
                wrench = task.physical.assisted_wrench(state, goal, cursor)
                command_context = torch.cat((sim, torch.where(decoded.command_infeasible[:, None], 0., wrench)), dim=-1)
            predicted = self.wm(x, command, aux, command_context)
            x1 = torch.where(alive[:, None], predicted, x)
            previous, state = state, task.codec.decode(x1)
            outcome = task.evaluate_transition(x1, memory, decoded, state=state, goal=goal, previous=previous)
            terminated = outcome.transition.terminated | ~alive
            truncated = outcome.transition.truncated & ~terminated
            discount = (~terminated).to(x.dtype)
            if cfg.failure_head:
                failure = self.fail_head(self.fail_head.features(x, command)).sigmoid()
                discount = discount * (1. - failure.clamp(max=cfg.failure_clip) * use_failure)
            features.append(obs)
            actions.append(action)
            rewards.append(torch.where(alive, outcome.scores.total, 0.))
            if ROLE_CREDIT:
                own = task.reward_config.hand_weight * outcome.scores.hand_tracking - outcome.scores.regularization
                own_rewards.append(torch.where(alive, own, 0.))
                following = (memory["cursor"] + 1).clamp_max(task.physical.limit(memory["cursor"]) - 1)
                credits.append(task.physical.ref["object_credit"][following])
            masks.append(alive)
            discounts.append(discount)
            truncations.append(truncated)
            starts.append(survival)
            advanced = task.advance_memory(x1, memory, action, command, outcome, None)
            if perception is not None:
                advanced["perception"] = perception.advance(memory["perception"], state, advanced["steps"],
                                                            decoded.issued.finger_q, decoded.issued.wrist_pose)
            memory = {
                key: torch.where(alive.view(-1, *([1] * (value.ndim - 1))), advanced[key], value)
                for key, value in memory.items()
            }
            aux = task.auxiliary(memory)
            x = x1
            alive = ~terminated & ~truncated
            survival = survival * discount * (~truncated)
        features.append(observation(sensed(state, memory), task.current_goal(memory), unpack_history(memory),
                                    sim[:, :3], domain=domain))
        features = seen = torch.stack(features)
        if isinstance(self.critic, V1GCritic):
            features = self.critic.simulation_input(features)
        values = self.limit_value(self.critic(features)) * recalibration
        rewards = torch.stack(rewards)
        discounts, truncations, starts = map(torch.stack, (discounts, truncations, starts))
        gamma = self.horizon_discounts
        objective = (gamma * starts * rewards).sum(0)
        timeout_value = (cfg.gamma * gamma * starts * discounts * truncations * values[1:]).sum(0)
        horizon_value = (cfg.gamma**cfg.horizon) * survival * values[-1]
        loss = -(objective + bootstrap_weight * (timeout_value + horizon_value)).mean()
        alive_mask = torch.stack(masks)
        if zero_action_weight is not None:
            action_l2 = (torch.stack(actions).square().mean(-1) * alive_mask).sum() / alive_mask.sum().clamp_min(1)
            loss = loss + zero_action_weight * action_l2
        params = tuple(self.actor.parameters())
        if ROLE_CREDIT:
            own_loss = -(gamma * starts.detach() * torch.stack(own_rewards)).sum(0).mean()
            everything = torch.stack(torch.autograd.grad(loss, actions, retain_graph=True))
            own = torch.stack(torch.autograd.grad(own_loss, actions))
            credit = torch.stack(credits)[..., self.action_owners]
            routed = credit * everything + (1. - credit) * own
            again = self.actor.simulation_action(seen[:-1].detach().flatten(0, 1))
            gradients = (*torch.autograd.grad(again, params, routed.flatten(0, 1)), *routed)
        else:
            gradients = torch.autograd.grad(loss, (*params, *actions))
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
        if ROLE_CREDIT:  # how hard the object's result pulled at hands that have no part in it, before the routing
            idle = (credit == 0) & alive_mask[..., None]
            stats["idle_hand_object_pull"] = ((everything - own).square() * idle).sum().sqrt()
            stats["idle_hand_own_pull"] = (own.square() * idle).sum().sqrt()
        if zero_action_weight is not None:
            stats.update(zero_action_l2=action_l2.detach(), zero_action_weight=zero_action_weight.detach())
        targets = lambda_targets(
            rewards.detach(), discounts.detach(), truncations, values[1:].detach(), cfg.gamma, cfg.lam,
        )
        critic_data = features[:-1].detach(), self.limit_value(targets), starts.detach()
        return stats, self.anchored(gradients[:len(params)], seen[:-1], alive_mask, stats), critic_data

    def anchored(self, gradients, seen, alive, stats):
        """The policy's gradients with the pull of DEXGYM_ACTOR_ANCHOR added; its distance goes into the statistics."""
        if self.anchor is None:
            return gradients
        pull, stats["actor_anchor_distance"] = anchor_pull(self.actor, self.anchor, ACTOR_ANCHOR[1], seen, alive)
        return tuple(a + b for a, b in zip(gradients, pull, strict=True))

    @torch.no_grad()
    def _real_targets(self, size):
        if self.real_critic_batch is None:
            raise RuntimeError("One real physical collection is required before policy updating")
        obs, terminal_obs, reward, terminated, done, episode, valid = self.real_critic_batch
        ids = torch.randint(obs.shape[1], (size,), device=self.device, generator=self.generator)
        obs, terminal_obs = obs[:, ids], terminal_obs[:, ids]
        reward, terminated, done, episode, valid = (
            tensor[:, ids] for tensor in (reward, terminated, done, episode, valid)
        )
        obs = torch.where(valid[..., None], obs, 0.)
        terminal_obs = torch.where(valid[..., None], terminal_obs, 0.)
        reward = torch.where(valid, reward, 0.)
        next_value = self.limit_value(self.target_critic(terminal_obs)) * critic_recalibration_fraction(self)
        # Continue along a measured transition only if the lane retained its episode.
        continued = (episode[1:] == episode[:-1]) & valid[1:] & ~done[:-1]
        cut = torch.cat((~continued, torch.ones_like(valid[-1:])), dim=0)
        targets = self.limit_value(lambda_targets(
            reward, (~terminated).to(reward.dtype), cut, next_value, self.cfg.gamma, self.cfg.lam,
        ))
        mask = valid & torch.isfinite(targets)
        return obs[0], torch.where(mask[0], targets[0], 0.), mask[0].to(reward.dtype)

    def _critic_gradient(self, features, targets, weight, real_features, real_targets, real_weight):
        estimate = self.critic(features)
        real_estimate = self.critic(real_features)
        imagined_loss = ((estimate - targets).square() * weight).sum() / weight.sum().clamp_min(1.)
        real_losses = torch.where(real_weight > 0, (real_estimate - real_targets).square(), 0.)
        real_loss = real_losses.sum() / real_weight.sum().clamp_min(1.)
        loss = imagined_loss + .25 * real_loss
        grads = torch.autograd.grad(loss, tuple(self.critic.parameters()))
        return dict(critic_loss=loss.detach(), imagined_value_loss=imagined_loss.detach(),
                    real_value_loss=real_loss.detach(), real_value_target_mean=real_targets.detach().mean(),
                    real_value_mean=real_estimate.detach().mean()), grads

    @torch.no_grad()
    def set_study_gravity(self, iteration):
        ramp = self.buffer.gravity_ramp
        if ramp is None:
            raise RuntimeError("Gravity updates need the registered study curriculum")
        physical = self.task.physical
        expected_controls = ramp.prefill_controls + iteration * ramp.controls_per_iteration
        # At prefill or restore the existing physics state is initialized separately.
        if iteration > 0 and self.buffer.steps_added not in (expected_controls, expected_controls - ramp.controls_per_iteration):
            raise ValueError("Replay clock is inconsistent with the physical gravity schedule")
        self.study_gravity_scale = ramp.scale(iteration)
        with physical.batch.stream():
            physical.batch.set_gravity(self.study_gravity_scale)
            self.task.simulator_context[:, :3].copy_(physical.batch.gravity())
            self.obs = physical._observation()
            self.env._observation = self.obs

    def _policy_gradient(self, *, eager=False, starts=None):
        if starts is None:
            starts = self.buffer.sample_starts(self.cfg.pi_batch)
        x = starts["x"]
        fraction = min(1., self.policy_updates / max(1, self.critic_calibration_steps))
        from .study_gravity import sampled_context

        args = (x, starts["m"], starts["aux"], sampled_context(starts, self.task.simulator_context),
                x.new_tensor(self.cfg.actor_bootstrap_weight * fraction),
                x.new_tensor(float(self.cfg.failure_head and self.iteration >=
                                   self.cfg.wm_only_iters + self.cfg.failure_warmup_iters)),
                x.new_tensor(critic_recalibration_fraction(self)))
        if self.study_variant == "e2c":
            active_updates = self.policy_updates
            args += (x.new_tensor(max(.1, 1. - .9 * active_updates / 2999.)),)
        frozen = self.wm, self.fail_head, self.critic
        parameters = tuple(p for module in frozen for p in module.parameters() if p.requires_grad)
        for parameter in parameters:
            parameter.requires_grad_(False)
        try:
            compute = self.actor_gradient_graph
            return self._actor_gradient(*args) if compute is None or eager else compute(args)
        finally:
            for parameter in parameters:
                parameter.requires_grad_(True)

    def probe_policy_gradients(self):
        """Run H16 forward/backward without changing actor, critic or optimizer weights."""
        stats, grads, _ = self._policy_gradient(eager=True)
        norm = torch.linalg.vector_norm(torch.stack([g.norm().detach() for g in grads]))
        torch._assert_async(torch.isfinite(norm) & torch.isfinite(stats["actor_loss"]),
                            "Nonfinite H16 gradient probe")
        return dict(stats, actor_parameter_gradient_norm=norm)

    def verify_graph_parity(self):
        """Compare the configured gradient graphs with eager math on matched real replay."""
        if self.wm_gradient_graph is None:
            raise ValueError("CUDA graphs are unavailable for this run")

        def compare(eager, graph):
            maxima = []
            for a, b in zip(eager, graph, strict=True):
                torch.testing.assert_close(a, b, rtol=3e-4, atol=3e-6)
                maxima.append((a - b).abs().max())
            return torch.stack(maxima).max()

        batch = self.buffer.sample(self.cfg.wm_batch, self.cfg.wm_window)
        _, eager_wm, grad_wm = self._world_model_gradient(batch)
        graph_wm, captured_wm = self.wm_gradient_graph(batch)
        reports = {
            "wm_loss_max_difference": compare(
                tuple(eager_wm[key] for key in self.wm_loss_keys),
                tuple(graph_wm[key] for key in self.wm_loss_keys),
            ),
            "wm_gradient_max_difference": compare(
                tuple(tensor for group in grad_wm for tensor in group),
                tuple(tensor for group in captured_wm for tensor in group),
            ),
        }
        starts = self.buffer.sample_starts(self.cfg.pi_batch)
        eager_actor, grad_actor, data = self._policy_gradient(eager=True, starts=starts)
        graph_actor, captured_actor, captured_data = self._policy_gradient(starts=starts)
        reports.update(
            actor_loss_difference=compare((eager_actor["actor_loss"],), (graph_actor["actor_loss"],)),
            actor_gradient_max_difference=compare(grad_actor, captured_actor),
            critic_input_max_difference=compare(data, captured_data),
        )
        count = self.cfg.pi_batch * self.cfg.horizon // self.cfg.critic_minibatches
        args = tuple(value.flatten(0, 1)[:count].contiguous() for value in data) + self._real_targets(self.cfg.pi_batch)
        eager_critic, grad_critic = self._critic_gradient(*args)
        graph_critic, captured_critic = self.critic_gradient_graph(args)
        reports.update(
            critic_loss_difference=compare((eager_critic["critic_loss"],), (graph_critic["critic_loss"],)),
            critic_gradient_max_difference=compare(grad_critic, captured_critic),
        )
        return reports

    def _ramp_actor_lr(self):
        """DEXGYM_ACTOR_LR_RAMP="SCALE,FIRST,LAST": SCALE times the run's learning rate until iteration FIRST, down to once at LAST (cosine)."""
        scale, first, last = ACTOR_LR_RAMP
        done = min(1., max(0., (self.iteration - first) / max(1., last - first)))
        factor = 1. + (scale - 1.) * .5 * (1. + math.cos(math.pi * done))
        for optimizer in self.optimizers_for("actor"):
            for group in optimizer.param_groups:
                base = group.setdefault("ramp_base_lr", group["lr"])
                group["lr"] = base * factor
        return torch.tensor(base * factor, device=self.device)

    @torch.no_grad()
    def _follow_critic(self):
        """The averaged critic: weights follow slowly, the input normalizer and other buffers are the current ones."""
        torch._foreach_lerp_(list(self.target_critic.parameters()), [p.detach() for p in self.critic.parameters()],
                             1. - TARGET_CRITIC if self.target_critic_ready else 1.)
        self.target_critic_ready = True
        for target, current in zip(self.target_critic.buffers(), self.critic.buffers(), strict=True):
            target.copy_(current)

    @torch.no_grad()
    def _average_actor(self):
        """Running average of the actor's weights (normalizer and other buffers: the current ones), saved beside every checkpoint.
        Training itself never uses it."""
        actor = self.modules()["actor"]
        parameters = [p.detach() for p in actor.parameters()]
        if self.averaged_actor is None:
            self.averaged_actor = [p.clone() for p in parameters]
        torch._foreach_lerp_(self.averaged_actor, parameters, max(1. - AVERAGED_ACTOR, 1. / (1. + self.policy_updates)))

    def averaged_actor_state(self):
        state = {name: tensor.detach().cpu().clone() for name, tensor in self.modules()["actor"].state_dict().items()}
        for (name, _), value in zip(self.modules()["actor"].named_parameters(), self.averaged_actor, strict=True):
            state[name] = value.cpu().clone()
        return state

    def policy_update(self):
        if self.iteration <= self.cfg.wm_only_iters:
            raise ValueError("Actor and critic are frozen during the WM-only phase")
        if self.real_critic_batch is None:
            raise RuntimeError("Collect a real segment under the active reward before updating the actor")
        start_time = self.profile_time()
        if TARGET_CRITIC:
            self._follow_critic()
        stats, grads, critic_data = self._policy_gradient()
        stats = {name: value.clone() for name, value in stats.items()}
        bias_before = self.actor.net[-1].bias.detach().clone()
        if ACTOR_LR_RAMP:
            stats["actor_learning_rate"] = self._ramp_actor_lr()
        stats["actor_parameter_gradient_norm"] = self._apply("actor", stats["actor_loss"], grads)
        stats["actor_parameter_change"] = (self.actor.net[-1].bias.detach() - bias_before).abs().max()
        if self.actor_average is not None:
            self.actor_average.update(self.actor)
        self.policy_updates += 1
        if AVERAGED_ACTOR:
            self._average_actor()
        critic_start = self.profile_time()
        features, targets, weight = (value.flatten(0, 1) for value in critic_data)
        count = len(targets)
        minibatches = self.cfg.critic_minibatches
        if count % minibatches:
            raise ValueError("Use a policy batch whose full imagination divides the critic minibatches")
        real = self._real_targets(self.cfg.pi_batch)
        totals = None
        for _ in range(self.cfg.critic_epochs):
            order = torch.randperm(count, device=self.device, generator=self.generator)
            for indices in order.chunk(minibatches):
                args = (features[indices], targets[indices], weight[indices], *real)
                compute = self.critic_gradient_graph
                metrics, grads = self._critic_gradient(*args) if compute is None else compute(args)
                norm = self._apply("critic", metrics["critic_loss"], grads)
                totals = ({name: value.clone() for name, value in metrics.items()} if totals is None
                          else {name: totals[name] + value for name, value in metrics.items()})
                self.critic_updates += 1
        stats.update({name: value / (self.cfg.critic_epochs * minibatches) for name, value in totals.items()})
        stats["critic_parameter_gradient_norm"] = norm
        if self.cfg.profile_training:
            stats["actor_seconds"] = critic_start - start_time
            stats["critic_seconds"] = self.profile_time() - critic_start
        return stats

    def state_dict(self):
        """Learner and collector metadata. The runner owns physics and replay persistence."""
        return dict(
            schema=1, task_id=self.task.task_id, config=self.cfg.to_dict(),
            modules={name: module.state_dict() for name, module in self.modules().items()},
            optimizers={name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
            muon_optimizers={name: optimizer.state_dict() for name, optimizer in self.muon_optimizers.items()},
            collector_rng=self.generator.get_state(), obs=self.obs, real_critic_batch=self.real_critic_batch,
            critic_calibration_steps=self.critic_calibration_steps,
            critic_calibration_source=self.critic_calibration_source,
            reward_calibration_start_policy_update=self.reward_calibration_start_policy_update,
            task_version=self.task_version,
            episode=self.env._episode, auto_reset=self.env._auto_reset, behavior=self.env.behavior_id,
            common_step=self.env.common_step_counter, iteration=self.iteration, sim_steps=self.sim_steps,
            wm_updates=self.wm_updates, policy_updates=self.policy_updates, critic_updates=self.critic_updates,
            solver_substeps=self.solver_substeps,
            wall_seconds=self.wall_offset + time.perf_counter() - self.started_at,
        )

    def load_state_dict(self, state, *, migrate_actor_observation=False):
        if state["schema"] != 1 or state["task_id"] != self.task.task_id:
            raise ValueError("Expected a matching from-scratch online learner checkpoint")
        modules, optimizers = state["modules"], state["optimizers"]
        if self.v1g and (migrate_actor_observation or state["task_version"] != self.task_version
                         or state["config"] != self.cfg.to_dict()
                         or state.get("reward_calibration_start_policy_update") is not None
                         or any(group["lr"] != V1G_ACTOR_LR for group in optimizers["actor"]["param_groups"])):
            raise ValueError("Expected the exact V1-G learner configuration and actor optimizer")
        if migrate_actor_observation:
            if self.actor.observation_dim != OBSERVATION_DIM_WITHOUT_SURFACE:
                raise ValueError("Actor migration requires the observation layout without surface distances")
            modules = dict(modules) | {"actor": migrate_actor_state(modules["actor"])}
            optimizers = dict(optimizers) | {"actor": migrate_actor_optimizer(optimizers["actor"])}
        self.critic_calibration_source = state.get("critic_calibration_source")
        calibrated = None
        if (self.v1g and V1G_INPUT_DIM != OBSERVATION_DIM
                and modules["critic"]["net.0.weight"].shape[-1] == OBSERVATION_DIM):
            source = modules["critic"]
            sidecar = self.log_dir / f"critic745_{state['iteration']:05d}.pt"
            if sidecar.is_file():
                calibrated = torch.load(sidecar, map_location="cpu", weights_only=True)
                if (calibrated["schema"] != "v1g_critic745_native_mc_v1"
                        or calibrated["iteration"] != state["iteration"]
                        or calibrated["source_actor_digest"] != module_digest(modules["actor"])
                        or calibrated["source_critic_digest"] != module_digest(source)
                        or calibrated["reference_sha256"] != self.task.physical.reference.sha256
                        or calibrated["reward_config"] != asdict(self.task.reward_config)):
                    raise ValueError("Calibrated Critic and source learner identities differ")
                critic_state = calibrated["critic"]
                self.critic_calibration_source = {"iteration": state["iteration"], "file": sidecar.name,
                                                 "critic_digest": module_digest(critic_state)}
            else:
                critic_state = migrate_actor_state(source)
            modules = dict(modules) | {"critic": critic_state}
            optimizers = dict(optimizers) | {"critic": migrate_actor_optimizer(optimizers["critic"])}
        for graph in (self.wm_gradient_graph, self.actor_gradient_graph, self.critic_gradient_graph,
                      self._wm_update_graph):
            if graph is not None:
                graph.reset()
        for name, module in self.modules().items():
            module.load_state_dict(modules[name])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(optimizers[name])
        # Fused Adam keeps its step and moments on CUDA in either mode. The
        # saved capturable bit is an execution detail of the source run.
        if self.v1g and graph_object(self.task.physical.reference.object_asset_id):
            for group in self.optimizers["wm"].param_groups:
                if group.get("fused"):
                    group["capturable"] = self._wm_update_graph is not None
        for name, optimizer in self.muon_optimizers.items():
            optimizer.load_state_dict(state["muon_optimizers"][name])
        if calibrated is not None:
            for optimizer in self.optimizers_for("critic"):
                optimizer.state.clear()
        self.generator.set_state(state["collector_rng"].cpu())
        self.obs = state["obs"].to(self.device)
        self.env._observation = self.obs
        real = state["real_critic_batch"]
        self.real_critic_batch = None if real is None else tuple(value.to(self.device) for value in real)
        if self.v1g and self.real_critic_batch is not None:
            obs, terminal, *labels = self.real_critic_batch
            self.real_critic_batch = (self.critic.simulation_input(obs), self.critic.simulation_input(terminal), *labels)
        self.env._episode.copy_(state["episode"])
        self.env._auto_reset.copy_(state["auto_reset"])
        self.env.behavior_id.copy_(state["behavior"])
        self.env.common_step_counter = state["common_step"]
        self.critic_calibration_steps = state["critic_calibration_steps"]
        for name in ("iteration", "sim_steps", "wm_updates", "policy_updates", "critic_updates"):
            setattr(self, name, state[name])
        self.solver_substeps.copy_(state["solver_substeps"])
        self.wall_offset = state["wall_seconds"]
        self.reward_calibration_start_policy_update = state.get("reward_calibration_start_policy_update")
        self.task_version = state.get("task_version", "Task-R0")
        self.started_at = time.perf_counter()
