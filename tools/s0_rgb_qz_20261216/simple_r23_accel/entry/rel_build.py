"""A13 online SuperMimic with an eager, gradient-limited relation objective."""
import json
import math
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from build import (
    DomainRandomization, EnvConfig, FilteredActionScales, OnlineCubeEngine,
    OnlineDynamics, Perception, REWARD_CONFIG, Reference, TERMINATION_CONFIG,
    TrackingEnv, config, data, replay,
)
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command, observation
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import lambda_targets
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1GCritic
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.task_adapter import domain_columns, unpack_history
import os
from relation import RelationPolicy
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.small_matmul import configure_small_matmul  # WM_ACCEL

dual = Path(__file__).resolve().parents[1] / "data_dual"
MAX_AUX_RATIO = 0.30


class RelationEngine(OnlineCubeEngine):
    def _actor_gradient(self, *args, **kwargs):
        self.actor.aux_terms = []
        try:
            return self._imagine(*args, **kwargs)
        finally:
            self.actor.aux_mask = self.actor.aux_terms = None
            self.actor._paired = self.actor.pair_mse = None

    def _combined_gradient(self, rl, actions):
        """Two VJPs, one optimizer step. The coefficient is a detached scalar."""
        actor = self.actor
        losses = actor.aux_loss()
        if losses is None or losses.shape != (len(actor.aux_names),):
            raise RuntimeError("Expected one masked auxiliary loss per named objective")
        params = tuple(actor.parameters())
        aux = losses.sum()
        ga = torch.autograd.grad(aux, params, retain_graph=True, allow_unused=True)
        gradients = torch.autograd.grad(rl, (*params, *actions), allow_unused=True)
        gr = gradients[:len(params)]
        act_grad = torch.stack(gradients[len(params):]).detach()

        # Readout parameters are supervised only. All other visual parameters
        # count once. The actor has no comparison or direct pose input.
        visual = {p for m in (actor.goal, actor.robot) for p in m.parameters()}

        def visual_norm(grads):
            norms = [g.norm() for p, g in zip(params, grads) if p in visual and g is not None]
            if not norms:
                raise RuntimeError("Disconnected visual objective")
            return torch.linalg.vector_norm(torch.stack(norms))

        nr, na = visual_norm(gr), visual_norm(ga)
        weight = torch.minimum(nr.new_tensor(actor.aux_weight), MAX_AUX_RATIO * nr / na.clamp_min(1e-12))
        ratio = na / nr.clamp_min(1e-12)
        stats = dict(actor_loss_rl=rl.detach(), aux_loss=aux.detach(),
                     rl_visual_norm=nr, aux_visual_norm=na, aux_grad_ratio=actor.aux_weight * ratio,
                     aux_weight_eff=weight, aux_grad_ratio_eff=weight * ratio)
        stats.update(pair_count=actor.pair_count, pair_mse=actor.pair_mse.detach())
        stats.update(zip(actor.aux_names, losses.detach().unbind(), strict=True))
        combined = []
        for (name, p), r, a in zip(actor.named_parameters(), gr, ga, strict=True):
            if r is None and a is None:
                raise RuntimeError(f"Disconnected actor parameter {name}")
            if name.startswith("net.") and a is not None:
                torch._assert_async((a == 0).all(), "Auxiliary target gradient reached the action head")
            if name.startswith("readout.") and r is not None:
                raise RuntimeError("Readout must stay outside the action path")
            combined.append(r if a is None else weight * a if r is None else r + weight * a)
        return rl.detach() + weight * aux.detach(), tuple(combined), act_grad, stats

    # Keep the online engine's termination, bootstrapping and critic targets
    # unchanged. The only changes are the live mask and gradient combination.
    def _imagine(self, x, encoded_memory, aux, sim, bootstrap_weight, use_failure, recalibration,
                        zero_action_weight=None):
        cfg, task = self.cfg, self.task
        memory = task.decode_memory(encoded_memory)
        features, actions, rewards = [], [], []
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
            self.actor.aux_mask = alive
            action = self.actor(self.actor.encode(state, goal, unpack_history(memory), memory["cursor"]))
            decoded = task.decode(action, memory, goal=goal)
            sent = decoded.issued
            if perception is not None:
                sent = Command(perception.sent_finger(memory["perception"], sent.finger_q),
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
            masks.append(alive)
            discounts.append(discount)
            truncations.append(truncated)
            starts.append(survival)
            advanced = task.advance_memory(x1, memory, action, command, outcome, None)
            if perception is not None:
                advanced["perception"] = perception.advance(memory["perception"], state, advanced["steps"],
                                                            decoded.issued.finger_q)
            memory = {
                key: torch.where(alive.view(-1, *([1] * (value.ndim - 1))), advanced[key], value)
                for key, value in memory.items()
            }
            # Keep issued history for the limiter. Only applied commands enter WM.
            next_aux = task.replay_auxiliary(aux, command)
            aux = torch.where(alive[:, None], next_aux, aux)
            x = x1
            alive = ~terminated & ~truncated
            survival = survival * discount * (~truncated)
        features.append(observation(sensed(state, memory), task.current_goal(memory), unpack_history(memory),
                                    sim[:, :3], domain=domain))
        features = torch.stack(features)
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
        loss, gradients, act_grad, diagnostics = self._combined_gradient(loss, actions)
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
        if zero_action_weight is not None:
            stats.update(zero_action_l2=action_l2.detach(), zero_action_weight=zero_action_weight.detach())
        targets = lambda_targets(
            rewards.detach(), discounts.detach(), truncations, values[1:].detach(), cfg.gamma, cfg.lam,
        )
        critic_data = features[:-1].detach(), self.limit_value(targets), starts.detach()
        stats.update(diagnostics)
        return stats, gradients, critic_data


def make(group, path, smoke, seed=179, n=None, warmup_iters=None, aux_weight=0.1):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if n is None:
        n = 16 if smoke else 4096
    if warmup_iters is None:
        warmup_iters = 1 if smoke else 500
    if n < 1 or warmup_iters < 0 or not math.isfinite(aux_weight) or aux_weight <= 0:
        raise ValueError("Require positive batch and auxiliary weight, and nonnegative warmup")
    large = n >= 1024
    cfg = replace(config(False, seed), buffer_steps=64 if smoke else (96 if large else 256),
                  wm_batch=32 if smoke else (1024 if large else 512),
                  warmup_steps=20 if smoke else 64, pi_batch=min(n, 128), wm_batches=2 if smoke else 5,
                  horizon=8 if smoke else 16, wm_only_iters=warmup_iters, failure_head=False)
    model = mj.MjModel.from_binary_path(str(data / 'scene.mjb'))
    fields = json.loads((data / 'traj.json').read_text())
    ref = Reference(**{k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()} | dict(np.load(data / 'traj.npz')))
    assert ref.control_intervals == 340
    scales = FilteredActionScales(finger_rad=.25, translation_m=.025, rotation_rad=math.pi / 12, action_ema_alpha=.30, wrist_ema_alpha=.20, wrist_gain=.5)
    reward_cfg = replace(REWARD_CONFIG, world_keypoint_m=.020, wrist_position_m=.025,
                         wrist_rotation_rad=math.radians(20.), wrist_residual_weight=.018)
    cfg_env = EnvConfig(num_envs=n, device='cuda:0', horizon=340, full_reference_episode=True,
                        gravity=1., seed=seed, action=scales, reward=reward_cfg, termination=TERMINATION_CONFIG,
                        contacts_per_world=256, constraints_per_world=640)
    env = TrackingEnv(cfg_env, model=model, reference=ref)
    env.perception = Perception()
    env.perception.scale = 0.
    env.perception.arm_scale = 1.
    env.domain = DomainRandomization()
    env.domain.scale = .4
    env.reset_object_noise = (.002, math.radians(2.8), .65)
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.adaptive_reset import enable_full_reference
    enable_full_reference(env, adaptive=True)
    wm = OnlineDynamics(env.model, env.device)
    e = RelationEngine(env, cfg, path, world_model=wm, replay=None, backend='eager', v1g=True, critic_calibration_steps=8)
    e.buffer = replay(e)
    e.actor = RelationPolicy(data, dual, group, e.device, aux_weight=aux_weight).to(e.device)
    e.actor.physical_steps = lambda: env.progress.steps
    e.optimizers, e.muon_optimizers = e.make_optimizers()
    for opt in e.optimizers_for('actor'):
        for group_ in opt.param_groups:
            group_['lr'] = cfg.actor_lr
    # WM_ACCEL: Cube1 world-model speedups, default on; DEXGYM_WM_ACCEL=0 keeps the plain eager WM update.
    # Must follow make_optimizers() above, which replaces the WM optimizer the update graph steps.
    e.wm_accel = os.environ.get("DEXGYM_WM_ACCEL", "1") != "0"
    # The small-matrix rewrite stays off: under torch.compile (torch 2.9, this env) its backward gives
    # wrong WM gradients (~30% rel. error vs eager and finite differences). See wm_accel/README.md.
    configure_small_matmul(False)
    if e.wm_accel:
        e.use_compiled_world_model()
        e.use_world_model_update_graph()
    return e
