"""Collect -> WM fit -> differentiable actor -> lambda-return critic.

Optimization follows CumulusAlpha/Dex-Supermimic 2becb738 (fixed variant).
Task/physics semantics are injected through an adapter; no simulator imports here.
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .buffer import ReplayBuffer
from .common import RunningNorm
from .networks import Actor, Critic, FailureHead, WorldModel


class SuperMimicEngine:
    def __init__(self, task, cfg, log_dir):
        self.task = task
        self.env = task.env
        self.cfg = cfg
        self.device = task.device
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.obs = self.env.reset()[0]["policy"]
        self.env.max_common_steps = cfg.warmup_steps + int(cfg.max_iterations / cfg.utd)
        actor_factory = getattr(task, "make_actor", None)
        self.actor = (actor_factory() if actor_factory is not None else Actor(task.policy_dim, task.action_dim))
        self.actor.to(self.device)
        self.policy_ema = None
        if cfg.policy_ema_decay is not None:
            from .policy_ema import PolicyEMA

            self.policy_ema = PolicyEMA(self.actor, decay=cfg.policy_ema_decay)
        # Keep the initialization of the other networks comparable across WM widths.
        with torch.random.fork_rng(devices=[], enabled=cfg.isolate_wm_init):
            if cfg.isolate_wm_init:
                torch.random.default_generator.manual_seed(cfg.seed + 1)
            self.wm = WorldModel(
                task.dynamics_dim, task.contact_dim, task.codec, getattr(task, "command_dim", task.action_dim),
                task.error_floor, cfg.wm_hidden, cfg.amp,
                control_error_features=cfg.control_error_features,
                predict_contact_depth=cfg.contact_depth_weight > 0,
            ).to(self.device)
        self.transition_termination = getattr(task, "transition_termination", False)
        termination_context_dim = getattr(task, "termination_context_dim", task.context_dim)
        self.fail_head = FailureHead(termination_context_dim, task.state_dim,
                                     control_error_features=cfg.control_error_features).to(self.device)
        self.critic = Critic(task.context_dim, cfg.amp).to(self.device)
        self.torque_norm = RunningNorm(getattr(task, "command_dim", task.action_dim), eps=1e-3).to(self.device)
        self.optimizers, self.muon_optimizers = self.make_optimizers()
        replay_factory = getattr(task, "make_replay_buffer", None)
        self.buffer = (
            ReplayBuffer(cfg.buffer_steps, self.env.num_envs, self.device, cfg.holdout_fraction)
            if replay_factory is None
            else replay_factory(cfg.buffer_steps)
        )
        self.step_wm = torch.compile(self.wm) if cfg.compile else self.wm
        self.step_actor = torch.compile(self.actor) if cfg.compile else self.actor
        self.reward_step = torch.compile(task.reward) if cfg.compile_policy else task.reward
        self.task_features = torch.compile(task.context) if cfg.compile_policy else task.context
        self.wm_features = torch.compile(task.dynamics) if cfg.compile_policy else task.dynamics
        self.iteration = 0
        self.sim_steps = 0
        self.started_at = time.perf_counter()
        self.wall_offset = 0.0
        self.last_gradients = {}
        (self.log_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    def modules(self):
        return dict(actor=self.actor, wm=self.wm, fail_head=self.fail_head, critic=self.critic)

    def make_optimizers(self):
        cfg = self.cfg
        primary, muon = {}, {}
        for name, module in self.modules().items():
            choice = getattr(cfg, f"{name}_optimizer", None) or cfg.optimizer
            hidden = []
            if choice == "muon":
                for layer in module.modules():
                    if isinstance(layer, nn.Sequential):
                        linear = [item for item in layer if isinstance(item, nn.Linear)]
                        hidden.extend(item.weight for item in linear[1:-1])
            hidden_ids = {id(param) for param in hidden}
            params = [param for param in module.parameters() if id(param) not in hidden_ids]
            lr = (cfg.critic_lr or cfg.lr) if name == "critic" else cfg.lr
            options = dict(lr=lr, fused=True) if choice != "adam" else dict(lr=lr)
            if name == "actor":
                primary[name] = torch.optim.AdamW(params, betas=(0.9, 0.95), weight_decay=0.0, **options)
            else:
                primary[name] = torch.optim.Adam(params, **options)
            if hidden:
                muon[name] = torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")
        return primary, muon

    def optimizers_for(self, name):
        if name in self.muon_optimizers:
            return self.optimizers[name], self.muon_optimizers[name]
        return (self.optimizers[name],)

    def profile_time(self):
        if not self.cfg.profile_training:
            return 0.
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @torch.no_grad()
    def update_delta_normalization(self, current, next_state, mask=None):
        def update(norm, value):
            if mask is None:
                norm.update(value)
            else:
                norm.update_masked(value, mask)

        update(self.wm.delta_norm, self.task.codec.difference(current, next_state))
        if hasattr(self.wm, "target_norm"):
            target = self.task.codec.prediction_difference(current, next_state)
            update(self.wm.target_norm, target)

    @torch.no_grad()
    def collect(self, steps):
        stats = []
        names = ("reward", "drop_rate", "rot_error")
        replay_obs = getattr(self.task, "replay_observation", None)
        replay_metadata = getattr(self.task, "replay_metadata", None)
        collection_action = getattr(self.task, "collection_action", None)
        for _ in range(steps):
            x, m, aux = self.task.read()
            metadata = {} if replay_metadata is None else replay_metadata(m)
            sim = self.task.simulator_context
            context = self.task.context(x, m, aux, sim)
            training_obs = self.obs[: self.buffer.train_end]
            if not getattr(self.task, "freeze_actor_norm", False):
                self.actor.norm.update(training_obs[torch.isfinite(training_obs).all(-1)])
            action = self.actor(self.obs)
            if not getattr(self.task, "raw_collection_action", False):
                action = (action + self.cfg.action_noise * torch.randn(
                    self.env.num_envs, self.task.action_dim, device=self.device)).clamp(-1, 1)
            if collection_action is not None:
                action = collection_action(action, m)
            obs, reward, terminated, truncated, _ = self.env.step(action)
            cap = self.env.transition
            c = cap["c"]
            u = cap["u"]
            next_x = self.task.reader.state()
            valid = ~cap["nan"] & cap.get("valid", ~cap["nan"])
            for value in (
                x,
                cap["x1"],
                cap["contact"],
                cap["torque"],
                u,
                c,
                action,
                self.task.encode_memory(m),
                next_x,
                self.obs,
                context,
            ):
                valid = valid & torch.isfinite(value).all(-1)
            train_valid = valid.clone()
            train_valid[self.buffer.train_end :] = False
            full_step = cap.get("full_step")
            delta_valid = train_valid if full_step is None else train_valid & full_step
            if self.transition_termination and getattr(self, "masked_normalization", False):
                self.torque_norm.update_masked(cap["torque"], train_valid)
                dyn = self.task.dynamics(x, sim, aux)
                self.wm.norm.update_masked(self.wm.inputs(dyn, u), train_valid)
                self.update_delta_normalization(x, cap["x1"], delta_valid)
                self.fail_head.norm.update_masked(self.fail_head.features(x, u), train_valid)
            else:
                self.torque_norm.update(cap["torque"][train_valid])
                dyn = self.task.dynamics(x[train_valid], sim[train_valid], aux[train_valid])
                self.wm.norm.update(self.wm.inputs(dyn, u[train_valid]))
                self.update_delta_normalization(x[delta_valid], cap["x1"][delta_valid])
                if self.transition_termination:
                    features = self.fail_head.features(x[train_valid], u[train_valid])
                else:
                    measured = cap["x1"][train_valid]
                    selected = {k: v[train_valid] for k, v in m.items()}
                    _, cage, _ = self.task.reward(
                        measured, selected, action[train_valid], c[train_valid],
                        cap["contact"][train_valid], cap["torque"][train_valid],
                    )
                    next_m = self.task.advance_memory(
                        measured, selected, action[train_valid], c[train_valid], cage,
                        self.task.current_goal(selected), soft=False,
                    )
                    next_context = self.task.context(measured, next_m, aux[train_valid], sim[train_valid])
                    features = self.fail_head.features(measured, next_context)
                self.fail_head.norm.update(features)
            transition = dict(
                x=x,
                x1=cap["x1"],
                push=next_x - cap["x1"],
                u=u,
                c=c,
                action=action,
                m=self.task.encode_memory(m),
                obs=self.obs if replay_obs is None else replay_obs(self.obs),
                aux=aux,
                contact=cap["contact"],
                torque=cap["torque"],
                reward=reward,
                done=terminated | truncated,
                terminated=terminated,
                valid=valid,
            )
            if full_step is not None:
                transition["full_step"] = full_step
            if self.cfg.contact_depth_weight:
                transition["contact_depth_m"] = cap["depth"]
            if "safety_failure" in cap:
                transition["safety_failure"] = cap["safety_failure"]
            eligible_start = getattr(self.task, "imagination_start_mask", None)
            if eligible_start is not None:
                reserve = self.cfg.imagination_start_reserve or self.cfg.horizon
                transition["imagination_valid"] = valid & eligible_start(m, reserve)
            if transition.keys() & metadata.keys():
                raise ValueError("replay metadata cannot replace a control or physical state field")
            transition.update(metadata)
            self.buffer.add(transition)
            denom = valid.float().sum().clamp_min(1)
            extra = cap.get("rollout_stats", {})
            events = cap.get("rollout_event_flags", {})
            stats.append(
                torch.stack(
                    (
                        (reward * valid).sum() / denom,
                        cap["drop"].float().mean(),
                        torch.where(valid, self.task.rotation_error(cap["x1"], m), 0.0).sum() / denom,
                        *(torch.where(valid, value, 0.0).sum() / denom for value in extra.values()),
                        *(value.float().mean() for value in events.values()),
                    )
                )
            )
            self.obs = obs["policy"]
            ids = (terminated | truncated).nonzero().flatten()
            if len(ids):
                post, _ = self.env.reset(env_ids=ids)
                self.obs = (
                    post["policy"] if getattr(self.env, "reset_returns_full_batch", False)
                    else torch.where((terminated | truncated)[:, None], post["policy"], self.obs)
                )
            physical = cap.get("physical_executed")
            self.sim_steps += self.env.num_envs if physical is None else int(physical.sum().item())
        values = torch.stack(stats).mean(0)
        return dict(zip((*names, *extra, *events), values, strict=True))

    def fit_world_model(self, holdout=False):
        c = self.cfg
        w = self.buffer.sample(
            c.wm_batch,
            c.wm_window,
            holdout,
            failure_frac=0.0 if holdout else c.wm_failure_frac,
            failure_horizon=c.wm_failure_horizon,
        )
        return self.fit_world_model_batch(w, holdout=holdout)

    def fit_world_model_batch(self, w, *, holdout=False):
        if self.transition_termination and not holdout and not bool(w["mask"].any()):
            raise ValueError("Refusing to update the world model from an empty replay batch")
        graph = getattr(self, "wm_gradient_graph", None)
        if graph is not None and not holdout:
            stats, gradients = graph(w)
            for name, grad in zip(("wm", "fail_head"), gradients, strict=True):
                self.apply_gradients(name, stats["wm_loss" if name == "wm" else "failure_loss"], grad)
            return stats
        losses, stats = self.world_model_losses(w)
        if not holdout:
            self.optimize("wm", losses[0])
            self.optimize("fail_head", losses[1])
        return stats

    def world_model_losses(self, w):
        c = self.cfg
        t = self.task
        if not self.transition_termination:
            memory = t.decode_memory(w["m"][:, 0])
        aux = w["aux"][:, 0]
        sim = t.simulator_context[w["env"]]
        x = w["x"][:, 0]
        state_losses = []
        contact_losses = []
        depth_losses = []
        kinematic_losses = []
        features = []
        grouped_losses = {}
        extra_supervision = getattr(self, "world_model_supervision", None)
        extra_steps = []
        state_loss_fn = getattr(t, "world_model_state_loss", None)
        advance_auxiliary = getattr(t, "replay_auxiliary", None)
        scale = getattr(t, "wm_error_scale", None)
        if scale is None:
            scale = torch.maximum(self.wm.delta_norm.std(), self.wm.error_floor)
        for j in range(c.wm_window):
            u = w["u"][:, j]
            dynamics = self.wm_features(x, sim, aux)
            if extra_supervision is None:
                x1, contact_prediction = self.step_wm(x, u, dynamics)
            else:
                x1, contact_prediction, supervised = extra_supervision.step(x, u, dynamics, w, j)
                extra_steps.append(supervised)
            contact = contact_prediction[:, :t.contact_dim]
            error = t.codec.difference(x1, w["x1"][:, j])
            if state_loss_fn is None:
                sl = (error / scale).square().mean(-1)
            else:
                sl, groups = state_loss_fn(error, scale)
                for name, group in groups.items():
                    grouped_losses.setdefault(name, []).append(group.detach())
            cl = F.binary_cross_entropy_with_logits(contact, w["contact"][:, j], reduction="none").sum(-1)
            state_losses.append(sl)
            contact_losses.append(cl)
            if c.contact_depth_weight:
                depth_mm = F.softplus(contact_prediction[:, t.contact_dim])
                target_mm = w["contact_depth_m"][:, j] * 1000
                depth_losses.append(F.smooth_l1_loss(depth_mm, target_mm, reduction="none", beta=0.5))
            if c.kinematic_loss_weight:
                kinematic_losses.append(t.world_model_pose_loss(x1, w["x1"][:, j]))
            if self.transition_termination:
                features.append(self.fail_head.features(x.detach(), u))
            else:
                torque = t.torque(x, u, sim)
                _, cage, _ = self.reward_step(
                    x1, memory, w["action"][:, j], w["c"][:, j], contact.sigmoid(), torque, soft=True
                )
                memory = t.advance_memory(
                    x1, memory, w["action"][:, j], w["c"][:, j], cage, t.current_goal(memory)
                )
                features.append(self.fail_head.features(x1.detach(), t.context(x1.detach(), memory, aux, sim)))
            x, aux = t.replay_push(x1, w["push"][:, j], aux)
            if advance_auxiliary is not None:
                aux = advance_auxiliary(aux, w["c"][:, j])
        mask = w["mask"]
        denom = mask.sum().clamp_min(1)
        dynamics_mask = mask * w["full_step"] if "full_step" in w else mask
        contact_mask = mask if c.contact_partial_intervals else dynamics_mask
        dynamics_denom = dynamics_mask.sum().clamp_min(1)
        state_loss = (torch.stack(state_losses, 1) * dynamics_mask).sum()
        contact_loss = (torch.stack(contact_losses, 1) * contact_mask).sum()
        loss = c.final_state_weight * state_loss + c.contact_weight * contact_loss
        auxiliary = {}
        for name, losses in grouped_losses.items():
            auxiliary[f"state_loss/{name}"] = (torch.stack(losses, 1) * dynamics_mask).sum() / dynamics_denom
        if depth_losses:
            depth_loss = (torch.stack(depth_losses, 1) * contact_mask).sum()
            loss = loss + c.contact_depth_weight * depth_loss
            auxiliary["contact_depth_loss_mm"] = depth_loss.detach() / contact_mask.sum().clamp_min(1)
        if kinematic_losses:
            kinematic_loss = (torch.stack(kinematic_losses, 1) * dynamics_mask).sum()
            loss = loss + c.kinematic_loss_weight * kinematic_loss
            auxiliary["kinematic_loss"] = kinematic_loss.detach() / dynamics_denom
        wm_loss = loss / mask.shape[0]
        if extra_supervision is not None:
            extra_loss, extra_metrics = extra_supervision.finish(w, extra_steps)
            wm_loss = wm_loss + extra_loss
            auxiliary.update(extra_metrics)
        true = self.replay_failure_features(w, sim)
        predicted = torch.stack(features, 1).detach()
        label = w.get("safety_failure", w["terminated"]).float()
        failure_loss = (
            (
                F.binary_cross_entropy_with_logits(self.fail_head(true), label, reduction="none")
                + F.binary_cross_entropy_with_logits(self.fail_head(predicted), label, reduction="none")
            )
            * mask
            * w["importance"]
        ).sum() / (2 * denom)
        return (wm_loss, failure_loss), dict(
            wm_loss=wm_loss.detach(),
            failure_loss=failure_loss.detach(),
            state_loss=state_loss.detach() / dynamics_denom,
            contact_digit_loss=contact_loss.detach() / contact_mask.sum().clamp_min(1),
            partial_contact_steps=contact_mask.sum() - dynamics_mask.sum(),
            wm_state_positions=dynamics_mask.sum(),
            wm_contact_positions=contact_mask.sum(),
            **auxiliary,
        )

    def apply_gradients(self, name, loss, gradients):
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {name} loss")
        optimizer_group = self.optimizers_for(name)
        for parameter, gradient in zip(self.modules()[name].parameters(), gradients, strict=True):
            parameter.grad = gradient
        self.step_gradients(name, optimizer_group)

    @torch.no_grad()
    def replay_failure_features(self, w, sim):
        if self.transition_termination:
            return self.fail_head.features(w["x"], w["u"])
        batch, window = w["x1"].shape[:2]
        x = w["x1"].flatten(0, 1)
        memory = self.task.decode_memory(w["m"].flatten(0, 1))
        next_memory = getattr(self.task, "replay_failure_memory", None)
        if next_memory is not None:
            memory = next_memory(memory, w["action"].flatten(0, 1))
        context = self.task.context(
            x,
            memory,
            w["aux"].flatten(0, 1),
            sim[:, None].expand(-1, window, -1).reshape(batch * window, -1),
        )
        return self.fail_head.features(x, context).reshape(batch, window, -1)

    def optimize(self, name, loss):
        optimizers = self.optimizers_for(name)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {name} loss")
        loss.backward()
        self.step_gradients(name, optimizers)

    def step_gradients(self, name, optimizers):
        norm = nn.utils.clip_grad_norm_(self.modules()[name].parameters(), 1.0)
        if name == "actor":
            nn.utils.clip_grad_value_(self.actor.parameters(), 0.1)
        self.last_gradients[name] = float(norm)
        if not torch.isfinite(norm):
            if name == "actor":
                return
            raise FloatingPointError(f"Non-finite {name} gradient")
        for optimizer in optimizers:
            optimizer.step()
        if name == "actor" and self.policy_ema is not None:
            self.policy_ema.update(self.actor)

    def optimize_balanced_actor(self, imagined, behavior, cap):
        """Bound the learned dynamics gradient before adding reference supervision."""
        optimizers = self.optimizers_for("actor")
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(imagined) or not torch.isfinite(behavior):
            raise FloatingPointError("Non-finite actor loss")
        params = tuple(self.actor.parameters())
        gradients = torch.autograd.grad(imagined, params, retain_graph=behavior.requires_grad)
        raw_norm = torch.linalg.vector_norm(torch.stack([g.detach().norm() for g in gradients]))
        if not torch.isfinite(raw_norm):
            raise FloatingPointError("Non-finite imagined actor gradient")
        scale = (cap / raw_norm.clamp_min(1e-12)).clamp(max=1.)
        if behavior.requires_grad:
            behavior.backward()
        with torch.no_grad():
            for param, gradient in zip(params, gradients, strict=True):
                if param.grad is None:
                    param.grad = gradient * scale
                else:
                    param.grad.add_(gradient * scale)
        self.step_gradients("actor", optimizers)
        return raw_norm.detach(), scale.detach()

    def lr_at(self, it):
        c = self.cfg
        progress = min(it / c.lr_decay_iters, 1.0)
        return c.lr * (c.lr_final_ratio + (1 - c.lr_final_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))

    def sample_starts(self):
        b = self.buffer
        compact_sampler = getattr(b, "sample_starts", None)
        if compact_sampler is not None:
            sample = compact_sampler(self.cfg.pi_batch)
            sample["sim_context"] = self.task.simulator_context[sample["env"]]
            return sample
        rows = (b.ptr - b.size + torch.arange(b.size, device=self.device)) % b.capacity
        mask = b.data.get("imagination_valid", b.data["valid"])
        eligible = mask[rows, : b.train_end].nonzero()
        if not len(eligible):
            raise RuntimeError("Replay contains no finite imagination starts")
        chosen = eligible[torch.randint(len(eligible), (self.cfg.pi_batch,), device=self.device)]
        row, env = rows[chosen[:, 0]], chosen[:, 1]
        out = {k: v[row, env] for k, v in b.data.items()}
        out.update(env=env, sim_context=self.task.simulator_context[env])
        return out

    def limit_value(self, value):
        reward_max = self.cfg.max_step_reward
        if reward_max is None:
            return value
        return value.clamp(max=reward_max / (1 - self.cfg.gamma))

    def policy_update(self):
        c = self.cfg
        start_time = self.profile_time()
        t = self.task
        w = self.sample_starts()
        x = w["x"]
        m = t.decode_memory(w["m"])
        history = t.history_from_obs(w["obs"])
        observation_from_history = getattr(t, "observation_from_history", None)
        aux = w["aux"]
        sim = w["sim_context"]
        bias = t.encoder_bias[w["env"]]
        frozen = (self.wm, self.fail_head, self.critic)
        for module in frozen:
            module.requires_grad_(False)
        inputs = []
        rewards = []
        continues = []
        survival = x.new_ones(x.shape[0])
        objective = x.new_zeros(x.shape[0])
        behavior_penalty = x.new_zeros(x.shape[0])
        regularize = getattr(t, "actor_regularization", None)
        reference_anchor = getattr(t, "actor_reference_anchor", None)
        online_anchor = getattr(t, "actor_online_anchor", None)
        imagination_done = getattr(t, "imagination_done", None)
        try:
            for step in range(c.horizon):
                context = self.task_features(x, m, aux, sim)
                inputs.append(t.critic(context))
                observation = (
                    t.flatten_history(history) if observation_from_history is None
                    else observation_from_history(history, m)
                )
                action = self.step_actor(observation)
                target, u = t.control_target(action, m, bias)
                x1, contact = self.step_wm(x, u, self.wm_features(x, sim, aux))
                torque = t.torque(x, u, sim)
                contact_probability = contact[:, :t.contact_dim].sigmoid()
                reward, cage, _ = self.reward_step(x1, m, action, target, contact_probability, torque, soft=True)
                done = t.termination(x1, m) if imagination_done is None else imagination_done(cage)
                next_m = t.advance_memory(x1, m, action, target, cage, t.sample_goal(x.shape[0]))
                if c.failure_head and self.iteration >= c.wm_only_iters + c.failure_warmup_iters:
                    if self.transition_termination:
                        features = self.fail_head.features(x, u)
                    else:
                        next_context = self.task_features(x1, next_m, aux, sim)
                        features = self.fail_head.features(x1, next_context)
                    failure = self.fail_head(features).sigmoid().clamp(max=c.failure_clip)
                    done = 1 - (1 - done) * (1 - failure)
                objective = objective + c.gamma**step * survival * reward
                if regularize is not None:
                    behavior_penalty = behavior_penalty + c.gamma**step * survival.detach() * regularize(x, m, u)
                survival = survival * (1 - done)
                rewards.append(reward.detach())
                continues.append((1 - done).detach())
                x, aux = t.imagine_push(x1, next_m, aux)
                m = next_m
                obs = t.policy_observation(x, m, aux)
                history = torch.cat((history[:, 1:], obs[:, None]), 1)
            final = t.critic(self.task_features(x, m, aux, sim))
            inputs.append(final)
            bootstrap = self.limit_value(self.critic(final))
            objective = objective + c.actor_bootstrap_weight * c.gamma**c.horizon * survival * bootstrap
            if reference_anchor is not None:
                behavior_penalty = behavior_penalty + sum(c.gamma ** step for step in range(c.horizon)) * (
                    reference_anchor(self.step_actor)
                )
            if online_anchor is not None:
                behavior_penalty = behavior_penalty + sum(c.gamma ** step for step in range(c.horizon)) * (
                    online_anchor(self.step_actor, w["obs"], w["x"], t.decode_memory(w["m"]))
                )
            actor_loss = (behavior_penalty - objective).mean()
            cap = getattr(t, "imagined_actor_grad_cap", 0.)
            balance = None
            if cap:
                balance = self.optimize_balanced_actor(-objective.mean(), behavior_penalty.mean(), cap)
            else:
                self.optimize("actor", actor_loss)
        finally:
            for module in frozen:
                module.requires_grad_(True)
        critic_start = self.profile_time()
        inputs = torch.stack(inputs).detach()
        rs = torch.stack(rewards)
        cs = torch.stack(continues)
        with torch.no_grad():
            self.critic.norm.update(inputs)
            values = self.critic(inputs)
            ret = values[-1]
            targets = []
            for step in reversed(range(c.horizon)):
                ret = rs[step] + c.gamma * cs[step] * ((1 - c.lam) * values[step + 1] + c.lam * ret)
                targets.append(ret)
            targets = self.limit_value(torch.stack(targets[::-1]).flatten())
        features = inputs[:-1].flatten(0, 1)
        count = len(features)
        batch = count // c.critic_minibatches
        for _ in range(c.critic_epochs):
            permutation = torch.randperm(count, device=self.device)
            for i in range(c.critic_minibatches):
                ids = permutation[i * batch : (i + 1) * batch]
                critic_loss = (self.critic(features[ids]) - targets[ids]).square().mean()
                self.optimize("critic", critic_loss)
        result = dict(actor_loss=actor_loss.detach(), critic_loss=critic_loss.detach(), survival=survival.detach().mean(),
                      actor_behavior_penalty=behavior_penalty.detach().mean())
        if balance is not None:
            result.update(imagined_actor_grad=balance[0], imagined_actor_grad_scale=balance[1])
        if online_anchor is not None:
            result.update(online_anchor.metrics)
        if c.profile_training:
            result.update(actor_seconds=critic_start - start_time, critic_seconds=self.profile_time() - critic_start)
        return result

    def save(self, path, next_iteration=None):
        e = self.env
        disturbance = getattr(e, "disturbance", None)
        payload = dict(
            format_version=1,
            task_id=self.task.task_id,
            config=self.cfg.to_dict(),
            modules={k: v.state_dict() for k, v in self.modules().items()},
            optimizers={k: v.state_dict() for k, v in self.optimizers.items()},
            torque_norm=self.torque_norm.state_dict(),
            iteration=self.iteration if next_iteration is None else next_iteration,
            sim_steps=self.sim_steps,
            common_step=e.common_step_counter,
            curriculum=None if disturbance is None else {"adaptive_scale": disturbance.adaptive_scale,
                                                          "success_scale": disturbance.success_scale},
            wall_seconds=self.wall_offset + time.perf_counter() - self.started_at,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
        )
        sampler = getattr(e, "reset_sampler", None)
        if sampler is not None:
            payload["reset_sampler"] = sampler.state_dict()
        if self.muon_optimizers:
            payload["muon_optimizers"] = {k: v.state_dict() for k, v in self.muon_optimizers.items()}
        if self.policy_ema is not None:
            payload["policy_ema"] = self.policy_ema.state_dict()
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def load(self, path):
        if getattr(self, "wm_gradient_graph", None) is not None:
            self.wm_gradient_graph.reset()
        p = torch.load(path, map_location=self.device, weights_only=False)
        if p["format_version"] != 1 or p["task_id"] != self.task.task_id:
            raise ValueError("Checkpoint task/schema mismatch")
        for k, v in self.modules().items():
            v.load_state_dict(p["modules"][k])
        if self.policy_ema is not None:
            if "policy_ema" in p:
                self.policy_ema.load_state_dict(p["policy_ema"])
            else:
                self.policy_ema.actor.load_state_dict(self.actor.state_dict())
                self.policy_ema.num_updates.zero_()
        for k, v in self.optimizers.items():
            v.load_state_dict(p["optimizers"][k])
        for k, v in self.muon_optimizers.items():
            v.load_state_dict(p["muon_optimizers"][k])
        self.torque_norm.load_state_dict(p["torque_norm"])
        self.iteration = p["iteration"]
        self.sim_steps = p["sim_steps"]
        self.env.common_step_counter = p["common_step"]
        if p["curriculum"] is not None:
            self.env.disturbance.adaptive_scale = p["curriculum"]["adaptive_scale"]
            self.env.disturbance.success_scale = p["curriculum"]["success_scale"]
        sampler = getattr(self.env, "reset_sampler", None)
        if sampler is not None:
            sampler.load_state_dict(p["reset_sampler"])
        self.wall_offset = p["wall_seconds"]
        self.started_at = time.perf_counter()
        torch.set_rng_state(p["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in p["cuda_rng"]])
        np.random.set_state(p["numpy_rng"])
        random.setstate(p["python_rng"])
        # As upstream, replay is refilled in the current randomized environments.

    def learn(self):
        self.collect(max(self.cfg.warmup_steps, self.cfg.wm_window))
        acc = 0.0
        with (self.log_dir / "metrics.jsonl").open("a", buffering=1) as log:
            for it in range(self.iteration, self.cfg.max_iterations):
                self.iteration = it
                lr = self.lr_at(it)
                for name in self.optimizers:
                    update_lr = lr
                    configured_lr = getattr(self.cfg, f"{name}_lr", None)
                    if configured_lr is not None:
                        update_lr = configured_lr * lr / self.cfg.lr
                    for optimizer in self.optimizers_for(name):
                        for group in optimizer.param_groups:
                            group["lr"] = update_lr
                acc += 1 / self.cfg.utd
                steps = int(acc)
                acc -= steps
                collect_start = self.profile_time()
                stats = self.collect(steps)
                wm_start = self.profile_time()
                state_positions, contact_positions = 0, 0
                for _ in range(self.cfg.wm_batches):
                    wm_stats = self.fit_world_model()
                    state_positions += wm_stats.pop("wm_state_positions")
                    contact_positions += wm_stats.pop("wm_contact_positions")
                    stats.update(wm_stats)
                stats.update(wm_state_positions=state_positions, wm_contact_positions=contact_positions)
                if self.cfg.profile_training:
                    stats.update(collect_seconds=wm_start - collect_start, wm_seconds=self.profile_time() - wm_start)
                gate = getattr(self.task, "policy_update_allowed", None)
                if it >= self.cfg.wm_only_iters and (gate is None or gate(self)):
                    stats.update(self.policy_update())
                if it % self.cfg.log_interval == 0:
                    if self.buffer.train_end < self.env.num_envs:
                        with torch.no_grad():
                            stats.update({"holdout/" + k: v for k, v in self.fit_world_model(True).items()})
                    stats = {k: float(v) for k, v in stats.items()}
                    stats.update(
                        iteration=it,
                        sim_steps=self.sim_steps,
                        lr=lr,
                        wall_seconds=self.wall_offset + time.perf_counter() - self.started_at,
                    )
                    stats.update({"grad/" + k: v for k, v in self.last_gradients.items()})
                    line = json.dumps(stats)
                    log.write(line + "\n")
                    print(line, flush=True)
                    report = getattr(self, "on_logged_iteration", None)
                    if report is not None:
                        report(it + 1, stats)
                if (it + 1) % self.cfg.save_interval == 0:
                    self.save(self.log_dir / f"model_{it + 1}.pt", it + 1)
        self.save(self.log_dir / "model_final.pt", self.cfg.max_iterations)
