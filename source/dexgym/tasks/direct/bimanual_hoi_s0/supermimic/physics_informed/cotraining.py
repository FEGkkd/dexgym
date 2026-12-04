"""Bounded physics-informed online policy learning using the shared Engine."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Callable

import torch

from ...mdp import orientation_error
from ..evaluate import write_json
from ..train import module_hash
from .readiness import SCHEMA


@dataclass(frozen=True)
class CoTrainingConfig:
    actor_limit: int = 16
    burst_updates: int = 16
    physical_budget: int = 100_000
    physical_controls_per_loop: int = 2
    wm_steps_per_loop: int = 5
    warmup_iterations: int = 0
    real_critic_steps_per_loop: int = 1
    critic_zero_tail_steps: int = 16
    imagined_critic_steps_per_loop: int = 0
    actor_lr: float = 1.e-5
    actor_gradient_cap: float = .10
    behavior_anchor_weight: float = .10
    max_horizon: int = 2
    requested_bootstrap_weight: float = 0.
    wm_ema_decay: float = .995
    max_finger_change_rad: float = .05
    max_wrist_change_m: float = .003
    max_wrist_change_deg: float = 2.
    seed: int = 49

    def __post_init__(self):
        if (not 1 <= self.burst_updates <= 20 or not 0 <= self.actor_limit <= 4000
                or not 1 <= self.physical_budget <= 10_000_000 or not 1 <= self.physical_controls_per_loop <= 8
                or not 1 <= self.wm_steps_per_loop <= 20 or not 0 <= self.warmup_iterations <= 3000
                or not 1 <= self.real_critic_steps_per_loop <= 8 or not 1 <= self.critic_zero_tail_steps <= 256
                or not 0 <= self.imagined_critic_steps_per_loop <= 4 or self.max_horizon not in (1, 2, 4, 8, 16)
                or not 0. < self.actor_lr <= 4.e-5 or not 0. < self.actor_gradient_cap <= 1.
                or not 0. <= self.requested_bootstrap_weight <= .65 or not 0 <= self.wm_ema_decay < 1
                or not math.isfinite(self.behavior_anchor_weight) or self.behavior_anchor_weight < 0
                or not all(math.isfinite(x) and x > 0 for x in (
                    self.max_finger_change_rad, self.max_wrist_change_m, self.max_wrist_change_deg))):
            raise ValueError("Invalid bounded V1-E.2 learning configuration")


@dataclass(frozen=True)
class CoTrainingHooks:
    """Callbacks supply actual physics and checkpoint artifacts without changing the Engine ABI.

    collect(engine, actor_version, control_rows, recovery) returns physical counts
    and the source Actor hash. fit_world_model(engine, count, wm_ema) reports
    successful optimizer steps and uses only physically supervised batches.
    sample_real_critic(engine, actor_version) returns actual physical sequences.
    readiness(engine) returns a model/Actor-bound readiness result.
    command_anchors(engine) returns a fixed measured held-out state batch.
    watchdog(engine, horizon) returns independent Native physics metrics.
    checkpoint(engine, name, ema_state, counters) saves learner and optimizers
    without replacing replay. rollback(engine, receipt) restores learner state
    and isolates numerical samples, preserving valid real physics.
    """

    collect: Callable
    fit_world_model: Callable
    sample_real_critic: Callable
    readiness: Callable
    command_anchors: Callable
    watchdog: Callable
    checkpoint: Callable
    rollback: Callable
    critic_calibration: Callable | None = None


class WorldModelEMA:
    """Average learned WM parameters while copying the physical normalizer state."""

    def __init__(self, model, decay):
        self.decay = decay
        self.n_updates = 0
        self.optimizer_steps_seen = 0
        self.model = deepcopy(model).eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, steps=1):
        for (name, current), (seen_name, averaged) in zip(
                model.named_parameters(), self.model.named_parameters(), strict=True):
            if name != seen_name:
                raise ValueError("WM EMA parameter identity changed")
            averaged.lerp_(current.detach(), 1. - self.decay**steps)
        for (name, current), (seen_name, averaged) in zip(model.named_buffers(), self.model.named_buffers(), strict=True):
            if name != seen_name:
                raise ValueError("WM EMA normalizer identity changed")
            averaged.copy_(current)
        self.n_updates += 1
        self.optimizer_steps_seen += steps

    def state_dict(self):
        return dict(decay=self.decay, refreshes=self.n_updates, optimizer_steps_seen=self.optimizer_steps_seen,
                    model=self.model.state_dict())


def _true_returns(rewards, valid, natural, failed, truncated, same_episode_next, next_values, *, gamma, lam,
                  zero_tail=False):
    """Use real pre-reset successor values for time limits, never reset values."""
    if any(value.shape != rewards.shape for value in (valid, natural, failed, truncated, same_episode_next, next_values)):
        raise ValueError("All real TD inputs need matching batch/time axes")
    targets = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[:, 0])
    for tick in reversed(range(rewards.shape[1])):
        active = valid[:, tick]
        terminal = natural[:, tick] | failed[:, tick]
        verified_next = same_episode_next[:, tick] & ~truncated[:, tick]
        next_value = next_values[:, tick]
        tail = torch.zeros_like(next_value) if zero_tail else next_value
        continuation = torch.where(verified_next, (1. - lam) * tail + lam * carry, tail)
        carry = torch.where(active, rewards[:, tick] + gamma * torch.where(terminal, 0., continuation), 0.)
        targets[:, tick] = carry
    return targets


@torch.no_grad()
def real_critic_contexts(engine, data, *, next_context):
    """Adapt real CubeReplay rows; the caller supplies the saved pre-reset successor features."""
    task = engine.task
    batch, length = data["reward"].shape
    memory = task.decode_memory(data["m"].flatten(0, 1))
    sim = task.simulator_context[data["env"]][:, None].expand(-1, length, -1).flatten(0, 1)
    context = task.critic(task.context(data["x"].flatten(0, 1), memory, data["aux"].flatten(0, 1), sim))
    valid = data["valid"] & data["full_step"] & data["mask"].bool()
    valid &= ~(data["numerical_failure"] | data["solver_overflow"] | data["command_infeasible"])
    if {"object_tracking_reward", "hand_tracking_reward", "action_regularization"} <= data.keys():
        reward_config = task.reward_config
        measured = (reward_config.object_weight * data["object_tracking_reward"]
                    + reward_config.hand_weight * data["hand_tracking_reward"] - data["action_regularization"])
        if not torch.allclose(data["reward"][valid], measured[valid], rtol=1.e-5, atol=2.e-6):
            raise ValueError("Critic transition rewards do not match the measured task objective")
    natural = data["reference_end"]
    failed = data["task_failure"] | data["safety_failure"] | data["dropped"]
    same = torch.zeros_like(valid)
    same[:, :-1] = ((data["episode_id"][:, 1:] == data["episode_id"][:, :-1])
                    & (data["generation_id"][:, 1:] == data["generation_id"][:, :-1])
                    & (data["reference_cursor"][:, 1:] == data["next_reference_cursor"][:, :-1])
                    & valid[:, 1:])
    return dict(context=context.reshape(batch, length, -1), next_context=next_context, same_episode_next=same,
                valid=valid, natural_end=natural, failure=failed, truncated=data["truncated"],
                reward=data["reward"], behavior_id=data["behavior_id"], policy_version=data["policy_version"])


def real_critic_update(engine, data, actor_version, *, zero_tail=False):
    """Fit actual R0 returns and skip stale Actor, exploratory, or invalid rows."""
    features, next_features = data["context"], data["next_context"]
    reward = data["reward"]
    if (features.ndim != 3 or next_features.shape != features.shape or reward.shape != features.shape[:2]
            or not reward.shape[1]):
        raise ValueError("Real Critic requires measured current and pre-reset successor observations")
    for key in ("valid", "same_episode_next", "natural_end", "failure", "truncated", "behavior_id", "policy_version"):
        if data[key].shape != reward.shape:
            raise ValueError(f"Critic {key} does not identify each measured physical transition")
    behavior, generation = data["behavior_id"], data["policy_version"]
    natural, failed, truncated = (data[key].bool() for key in ("natural_end", "failure", "truncated"))
    valid = (data["valid"].bool() & (behavior == 0) & (generation == actor_version) & torch.isfinite(reward)
             & torch.isfinite(features).all(-1))
    terminal = natural | failed
    next_finite = torch.isfinite(next_features).all(-1)
    if not zero_tail:
        valid &= terminal | next_finite
    same = torch.zeros_like(valid)
    same[:, :-1] = data["same_episode_next"][:, :-1].bool() & valid[:, 1:]
    if not valid.any():
        return dict(optimizer_steps=0, samples=0, current_policy_version=actor_version,
                    stale_or_exploratory_controls=int(((behavior != 0) | (generation != actor_version)).sum()))
    with torch.no_grad():
        selected = features[valid]
        if zero_tail:
            following = torch.zeros_like(reward)
        else:
            next_clean = torch.where(next_finite[..., None], next_features, 0.)
            following = engine.limit_value(engine.critic(next_clean.flatten(0, 1))).reshape_as(reward)
        targets = _true_returns(reward, valid, natural, failed, truncated, same, following,
                                gamma=engine.cfg.gamma, lam=1. if zero_tail else engine.cfg.lam,
                                zero_tail=zero_tail)[valid]
        engine.critic.norm.update(selected)
    loss = (engine.critic(selected) - targets).square().mean()
    engine.optimize("critic", loss)
    return dict(optimizer_steps=1, samples=int(valid.sum()), current_policy_version=actor_version,
                natural_ends=int((natural & valid).sum()), physical_failures=int((failed & valid).sum()),
                time_limit_truncations=int((truncated & ~terminal & valid).sum()),
                time_limit_bootstraps=0 if zero_tail else int((truncated & ~terminal & valid).sum()),
                stale_or_exploratory_controls=int(((behavior != 0) | (generation != actor_version)).sum()),
                loss=float(loss.detach()), mean_target=float(targets.mean()), zero_tail=zero_tail)


@contextmanager
def _frozen(*modules):
    params = {parameter: parameter.requires_grad for module in modules for parameter in module.parameters()}
    modes = {child: child.training for module in modules for child in module.modules()}
    for module in modules:
        module.eval().requires_grad_(False)
    try:
        yield
    finally:
        for parameter, value in params.items():
            parameter.requires_grad_(value)
        for child, training in modes.items():
            child.training = training


def _start(engine, data):
    task = engine.task
    start = data["x"].detach()
    memory = task.decode_memory(data["m"].detach())
    return task, start, memory, data["aux"].detach(), data["sim_context"].detach()


def _actor_bptt(engine, wm, source_actor, bootstrap, horizon, config, *, allow_imagined_critic):
    task, x, memory, aux, sim = _start(engine, engine.sample_starts())
    if not bool(task.imagination_start_mask(memory, horizon).all()):
        raise ValueError("A selected imagination anchor crosses its physical/reference horizon")
    cumulative = x.new_zeros(len(x))
    alive = torch.ones_like(cumulative)
    features, rewards, terminal = [], [], []
    first_action = first_observation = None
    frozen = (wm, engine.wm) if bootstrap is None else (wm, engine.wm, bootstrap)
    with _frozen(*frozen):
        for tick in range(horizon):
            context = task.context(x, memory, aux, sim)
            features.append(task.critic(context).detach())
            obs = task.policy_observation(x, memory, aux)
            raw = engine.actor(obs)
            if first_action is None:
                first_action, first_observation = raw, obs
            issued, physics_command = task.control_target(raw, memory, None)
            x1, contact = wm(x, physics_command, task.dynamics(x, sim, aux))
            value, outcome, _ = task.reward(x1, memory, raw, issued, contact[:, :task.contact_dim].sigmoid(),
                                            task.torque(x, physics_command, sim))
            cumulative = cumulative + engine.cfg.gamma**tick * alive * value
            done = task.imagination_done(outcome)
            alive = alive * (1. - done)
            rewards.append(value.detach())
            terminal.append(done.detach().bool())
            memory = task.advance_memory(x1, memory, raw, issued, outcome, None)
            x, aux = task.imagine_push(x1, memory, aux)
        following = task.critic(task.context(x, memory, aux, sim))
        if bootstrap is not None:
            cumulative = cumulative + config.requested_bootstrap_weight * engine.cfg.gamma**horizon * alive * bootstrap(
                following).reshape_as(alive)
        anchor = (first_action.clamp(-1., 1.) - source_actor(first_observation.detach()).detach().clamp(-1., 1.))
        anchor_loss = config.behavior_anchor_weight * anchor.square().mean()
        objective = -cumulative.mean() + anchor_loss
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite learned Actor objective")
        parameters = tuple(parameter for parameter in engine.actor.parameters() if parameter.requires_grad)
        imagined_grad = torch.autograd.grad(-cumulative.mean(), parameters, retain_graph=True, allow_unused=True)
        penalties = torch.autograd.grad(anchor_loss, parameters, allow_unused=True)
        nonempty = [item.detach().norm() for item in imagined_grad if item is not None]
        raw_norm = torch.stack(nonempty).norm() if nonempty else cumulative.new_zeros(())
        if not torch.isfinite(raw_norm) or float(raw_norm) <= 1.e-12:
            raise FloatingPointError("The qualified WM has no finite Actor BPTT gradient on these starts")
        factor = (config.actor_gradient_cap / raw_norm).clamp(max=1.)
        gradients = [None if a is None and b is None else ((a * factor if a is not None else 0)
                     + (b if b is not None else 0)) for a, b in zip(imagined_grad, penalties, strict=True)]
        full_gradients = iter(gradients)
        engine.apply_gradients("actor", objective, [next(full_gradients) if item.requires_grad else None
                                                   for item in engine.actor.parameters()])
    imagined_optimizer_steps = 0
    imagined_critic_samples = 0
    if allow_imagined_critic and config.imagined_critic_steps_per_loop:
        feature_tape = torch.stack(features, 1)
        successor = torch.stack((*features[1:], following.detach()), 1)
        reward = torch.stack(rewards, 1)
        done = torch.stack(terminal, 1)
        valid = torch.cat((torch.ones_like(done[:, :1]), ~done[:, :-1]), 1).long().cumprod(1).bool()
        for _ in range(config.imagined_critic_steps_per_loop):
            with torch.no_grad():
                future = engine.limit_value(engine.critic(successor.flatten(0, 1))).reshape_as(reward)
                same = valid.clone()
                same[:, -1] = False
                targets = _true_returns(reward, valid, done, torch.zeros_like(done), torch.zeros_like(done), same,
                                        future, gamma=engine.cfg.gamma, lam=engine.cfg.lam)[valid]
            loss = (engine.critic(feature_tape[valid]) - targets).square().mean()
            engine.optimize("critic", loss)
            imagined_optimizer_steps += 1
            imagined_critic_samples += int(valid.sum())
    return dict(actor_optimizer_steps=1, imagined_critic_optimizer_steps=imagined_optimizer_steps,
                imagined_critic_samples=imagined_critic_samples, imagined_controls=len(cumulative) * horizon,
                imagined_reward_mean=float(cumulative.detach().mean()), actor_loss=float(objective.detach()),
                actor_gradient_norm=float(raw_norm), actor_gradient_clip_factor=float(factor),
                anchor_loss=float(anchor_loss.detach()), horizon=horizon,
                bootstrap_weight=config.requested_bootstrap_weight if bootstrap is not None else 0.)


@torch.no_grad()
def _command_batch(engine, anchors, actor):
    task, x, memory, aux, sim = _start(engine, anchors)
    action = actor(task.policy_observation(x, memory, aux))
    decoded = task.decode(action, memory)
    return dict(raw=action, bounded=decoded.bounded_action, q=decoded.issued.finger_q,
                wrist=decoded.issued.wrist_pose, infeasible=decoded.command_infeasible)


@torch.no_grad()
def _command_audit(engine, anchors, reference, config):
    candidate = _command_batch(engine, anchors, engine.actor)
    finger = (candidate["q"] - reference["q"]).abs().max()
    linear = (candidate["wrist"][..., :3] - reference["wrist"][..., :3]).norm(dim=-1).max()
    angular = torch.rad2deg(orientation_error(reference["wrist"][..., 3:], candidate["wrist"][..., 3:]).norm(
        dim=-1).max())
    accepted = (torch.isfinite(finger + linear + angular) and not candidate["infeasible"].any()
                and finger <= config.max_finger_change_rad and linear <= config.max_wrist_change_m
                and angular <= config.max_wrist_change_deg)
    effective = bool(torch.isfinite(finger + linear + angular) and (finger + linear + angular) > 1.e-8)
    finite = bool(torch.isfinite(finger + linear + angular))
    return dict(passed=bool(accepted and effective), finite=finite,
                effective_command_change=effective, anchors=len(candidate["q"]),
                max_finger_delta_rad=float(finger) if finite else None, max_wrist_delta_m=float(linear) if finite else None,
                max_wrist_delta_deg=float(angular) if finite else None,
                bounded_action_saturation=float((candidate["bounded"].abs() >= .999).float().mean()),
                infeasible=int(candidate["infeasible"].sum()))


def _live_readiness(engine, receipt, config):
    binding = receipt.get("binding", {})
    physical = engine.task.physical
    if (receipt.get("schema") != SCHEMA or binding.get("reference_sha256") != physical.reference.sha256
            or binding.get("model_sha256") != module_hash(engine.wm) or binding.get("actor_sha256") != module_hash(engine.actor)
            or not receipt.get("readiness_protocol_sha256")):
        raise ValueError("Actor updates require a current model, reference and Actor-bound readiness receipt")
    level = receipt["level"]
    allowed = [h for h in receipt.get("passed_short_horizons", ()) if h in (1, 2) and h <= config.max_horizon]
    if level == 2 and receipt.get("candidate_formal_horizon") == 4 and config.max_horizon >= 4:
        allowed.append(4)
    return max(allowed, default=None) if level >= 1 and receipt.get("imagined_actor_permitted") is True else None


def _safe_bootstrap(engine, hooks, version, config):
    if not config.requested_bootstrap_weight or hooks.critic_calibration is None:
        return None, None
    report = hooks.critic_calibration(engine, version)
    if (report.get("passed") is not True or report.get("split") != "development"
            or report.get("current_policy_version") != version or report.get("valid_episodes", 0) < 24
            or report.get("actor_sha256") != module_hash(engine.actor)
            or report.get("critic_sha256") != module_hash(engine.critic)):
        return None, report
    return deepcopy(engine.critic).eval().requires_grad_(False), report


def _physical(hooks, engine, version, rows, recovery, counters):
    result = hooks.collect(engine, version, rows, recovery)
    learned = module_hash(engine.actor)
    attempted, valid, substeps = (result[key] for key in ("attempted_controls", "valid_controls", "solver_substeps"))
    if (result["actor_sha256"] != learned or result["policy_version"] != version
            or not 0 <= valid <= attempted <= rows * engine.env.num_envs or not 0 <= substeps <= attempted * 10):
        raise ValueError("Actual collection receipt has incompatible current policy or physical counters")
    counters["attempted_physical_controls"] += attempted
    counters["valid_physical_controls"] += valid
    counters["measured_solver_substeps"] += substeps
    return result


def _supervise(engine, hooks, cfg, ema, counters):
    actor = module_hash(engine.actor)
    result = hooks.fit_world_model(engine, cfg.wm_steps_per_loop, ema)
    completed = result["optimizer_steps"]
    if not 0 <= completed <= cfg.wm_steps_per_loop or module_hash(engine.actor) != actor:
        raise RuntimeError("The physical WM fitting receipt or frozen Actor is inconsistent")
    counters["wm_optimizer_steps"] += completed
    if completed:
        ema.update(engine.wm, steps=completed)
    return result


def _critics(engine, hooks, config, version, counters):
    results = []
    for _ in range(config.real_critic_steps_per_loop):
        real = hooks.sample_real_critic(engine, version)
        if real is None:
            continue
        progress = real_critic_update(engine, real, version,
                                      zero_tail=counters["real_critic_optimizer_steps"] < config.critic_zero_tail_steps)
        counters["real_critic_optimizer_steps"] += progress["optimizer_steps"]
        counters["real_critic_samples"] += progress["samples"]
        results.append(progress)
    return results


def _model_checkpoint(engine, hooks, tag, ema, counters):
    receipt = hooks.checkpoint(engine, tag, ema.state_dict(), dict(counters))
    identity = {name: module_hash(getattr(engine, name)) for name in ("actor", "critic", "wm")}
    return dict(receipt=receipt, modules=identity, ema=deepcopy(ema.state_dict()), iteration=engine.iteration)


def _rollback(engine, hooks, checkpoint, ema):
    hooks.rollback(engine, checkpoint["receipt"])
    if any(module_hash(getattr(engine, name)) != digest for name, digest in checkpoint["modules"].items()):
        raise RuntimeError("Rollback did not restore the trusted Actor, Critic and WM")
    if engine.iteration != checkpoint["iteration"]:
        raise RuntimeError("Rollback did not restore the trusted optimizer iteration")
    ema.model.load_state_dict(checkpoint["ema"]["model"])
    ema.n_updates = checkpoint["ema"]["refreshes"]
    ema.optimizer_steps_seen = checkpoint["ema"]["optimizer_steps_seen"]


def _watch_allows(report, trusted=None):
    accepted = (report.get("passed") is True and report.get("backend") == "Native MuJoCo"
                and report.get("gravity_g") == 1. and report.get("observed_control_intervals") == 640
                and report.get("mid_episode_resets") == 0 and not report.get("numerical_failure")
                and not report.get("unexpected_drops"))
    if not accepted or trusted is None:
        return accepted
    from ..contact_policy import _native_accepts

    native, previous = report.get("native"), trusted.get("native")
    if not native or not previous:
        return False
    actual_r0 = native["full"].get("reward_mean")
    previous_r0 = previous["full"].get("reward_mean")
    return (isinstance(actual_r0, (int, float)) and isinstance(previous_r0, (int, float))
            and math.isfinite(actual_r0) and math.isfinite(previous_r0) and actual_r0 >= previous_r0 - .05
            and _native_accepts(native, previous)["pass_"])


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def native_watchdog(engine, asset, reference, starts, output, *, baseline_report=None, baseline_dir=None):
    """Use the centralized 1g Native suite and its V1-F unified physical metrics."""
    import numpy as np

    from ..contact_policy import _native_accepts
    from ..evaluate import evaluate_actor
    from ..s0_evaluation import evaluate_trace
    from ...physics.contract import Layout
    from ...reference.cube1 import _fk

    output = Path(output)
    native = evaluate_actor(asset, reference, starts, engine.actor, engine.task.reward_config,
                            output, diagnostics=True, baseline_dir=baseline_dir)
    full = native["full"]
    cases = [full, *(case for group in native["windows"].values() for case in group["cases"]),
             *native["perturbations"]["cases"].values(), *native["dependency"].values()]
    clock = [case["physics_steps_from_clock"] for case in cases]
    native_gate = _native_accepts(native, native if baseline_report is None else baseline_report)
    if full["observed_control_intervals"]:
        with np.load(output / "native_full_actor.npz", allow_pickle=False) as archive:
            trace = dict(archive)
        model = asset.load_model()
        points, _ = _fk(Layout(model), trace["actual_finger_q"], trace["actual_wrist_pose"], trace["actual_object_pose"])
        metrics = evaluate_trace(trace, reference, planned=reference.control_intervals, actual_hand_points=points)
        write_json(output / "v1f_physical_metrics.json", metrics)
    else:
        metrics = None
    return dict(passed=bool(native_gate["pass_"] and all(count is not None for count in clock)),
                backend=native["backend"], gravity_g=native["gravity_g"], actual_controls=sum(
                    case["observed_control_intervals"] for case in cases),
                actual_solver_substeps=sum(count for count in clock if count is not None),
                observed_control_intervals=full["observed_control_intervals"], mid_episode_resets=full["mid_episode_resets"],
                numerical_failure=full["numerical_failure"], unexpected_drops=full["unexpected_drops"],
                native=native, acceptance=native_gate, v1f_metrics=metrics)


def run_progressive_cotraining(engine, hooks, *, output, config=CoTrainingConfig(), policy_version=0):
    """Run measured WM/Critic warmup and tightly guarded short-horizon Actor bursts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    registration = output / "progressive_registration.json"
    if registration.exists() or policy_version < 0 or engine.task.physical.config.gravity != 1.:
        raise ValueError("Use a fresh evidence directory and the nominal physical Scene")
    if engine.env.num_envs * config.physical_controls_per_loop > config.physical_budget:
        raise ValueError("Budget cannot execute one measured collection")
    write_json(registration, dict(config=asdict(config), initial_policy_version=policy_version,
                                 reference_sha256=engine.task.physical.reference.sha256))
    torch.random.default_generator.manual_seed(config.seed)
    if engine.device.type == "cuda":
        with torch.cuda.device(engine.device):
            torch.cuda.manual_seed(config.seed)
    counters = {name: 0 for name in (
        "attempted_physical_controls", "valid_physical_controls", "measured_solver_substeps", "wm_optimizer_steps",
        "actor_optimizer_steps", "real_critic_optimizer_steps", "real_critic_samples",
        "imagined_critic_optimizer_steps", "imagined_critic_samples", "imagined_controls",
        "independent_native_controls", "independent_native_solver_substeps")}
    report = dict(status="MODEL_WARMUP", stages=[], events=[], counters=counters, trusted_actor_updates=0,
                  initial_policy_version=policy_version)
    ema = WorldModelEMA(engine.wm, config.wm_ema_decay)
    original_lrs = [(group, group["lr"]) for optimizer in engine.optimizers_for("actor")
                    for group in optimizer.param_groups]
    trusted = _model_checkpoint(engine, hooks, "initial", ema, counters)
    trusted_version = policy_version
    transaction_open = False
    reserved = engine.env.num_envs * config.physical_controls_per_loop
    def budget_available():
        return counters["attempted_physical_controls"] + reserved <= config.physical_budget

    source_guard = None
    try:
        for group, _ in original_lrs:
            group["lr"] = config.actor_lr
        warmup_used = 0
        while budget_available():
            readiness = hooks.readiness(engine)
            horizon = _live_readiness(engine, readiness, config)
            report["events"].append(dict(kind="readiness", receipt=readiness))
            if horizon is None or not config.actor_limit:
                if warmup_used >= config.warmup_iterations:
                    break
                transaction_open = True
                actual = _physical(hooks, engine, policy_version, config.physical_controls_per_loop, False, counters)
                trained = _supervise(engine, hooks, config, ema, counters)
                critic = _critics(engine, hooks, config, policy_version, counters)
                report["events"].append(dict(kind="real_only_warmup", physical=actual, wm=trained, critic=critic))
                if actual.get("numerical_failures", 0) or actual.get("solver_overflows", 0):
                    raise FloatingPointError("Numerical physical event in warm-up")
                warmup_used += 1
                trusted = _model_checkpoint(engine, hooks, f"warmup_{warmup_used:04d}", ema, counters)
                transaction_open = False
                continue
            if counters["actor_optimizer_steps"] >= config.actor_limit:
                break
            if report.get("native_before") is None:
                source_guard = hooks.watchdog(engine, horizon)
                report["native_before"] = source_guard
                for key in ("controls", "solver_substeps"):
                    counters[f"independent_native_{key}"] += source_guard.get(f"actual_{key}", 0)
                if not _watch_allows(source_guard):
                    report.update(status="PAUSED", reason="Warm-start independent Native watchdog did not pass")
                    break

            stage = dict(horizon=horizon, readiness_level=readiness["level"], start_policy_version=policy_version,
                         iterations=[], native=None, trusted=False)
            report["stages"].append(stage)
            transaction_open = True
            wm = deepcopy(engine.wm).eval().requires_grad_(False)
            wm_digest = module_hash(wm)
            source_actor = deepcopy(engine.actor).eval().requires_grad_(False)
            bootstrap, calibration = _safe_bootstrap(engine, hooks, policy_version, config)
            stage["critic_calibration"] = calibration
            anchors = hooks.command_anchors(engine)
            if len(anchors["x"]) < 24:
                raise ValueError("The held-out actual command audit needs at least 24 measured states")
            baseline = _command_batch(engine, anchors, source_actor)
            steps = min(config.burst_updates, config.actor_limit - counters["actor_optimizer_steps"])
            for _ in range(steps):
                if not budget_available():
                    break
                actual = _physical(hooks, engine, policy_version, config.physical_controls_per_loop, False, counters)
                trained = _supervise(engine, hooks, config, ema, counters)
                critic = _critics(engine, hooks, config, policy_version, counters)
                stage["iterations"].append(dict(physical=actual, wm=trained, real_critic=critic))
                if actual.get("numerical_failures", 0) or actual.get("solver_overflows", 0):
                    raise FloatingPointError("Numerical event during policy-driven real collection")
                if not counters["real_critic_optimizer_steps"]:
                    raise RuntimeError("No valid current-policy real Critic update before Actor learning")
                actor_hash, live_hash = module_hash(engine.actor), module_hash(engine.wm)
                applied = _actor_bptt(engine, wm, source_actor, bootstrap, horizon, config,
                                      allow_imagined_critic=readiness["level"] == 2)
                for key in ("actor_optimizer_steps", "imagined_critic_optimizer_steps",
                            "imagined_critic_samples", "imagined_controls"):
                    counters[key] += applied[key]
                engine.iteration += 1
                if module_hash(engine.actor) == actor_hash or module_hash(engine.wm) != live_hash or module_hash(wm) != wm_digest:
                    raise RuntimeError("Expected changed Actor weights and fixed WM weights during BPTT")
                policy_version += 1
                command = _command_audit(engine, anchors, baseline, config)
                stage["iterations"][-1].update(actor=applied, effective_command=command, policy_version=policy_version)
                if not command["passed"]:
                    raise RuntimeError("Effective actuator and wrist command trust region failed")

            if not stage["iterations"]:
                transaction_open = False
                break
            watchdog = hooks.watchdog(engine, horizon)
            stage["native"] = watchdog
            for key in ("controls", "solver_substeps"):
                counters[f"independent_native_{key}"] += watchdog.get(f"actual_{key}", 0)
            if not _watch_allows(watchdog, source_guard):
                raise RuntimeError("Independent Native watchdog detected a policy regression")
            trusted = _model_checkpoint(engine, hooks, f"trusted_{counters['actor_optimizer_steps']:04d}", ema, counters)
            trusted_version = policy_version
            stage["trusted"] = True
            source_guard = watchdog
            transaction_open = False
            report.update(status=readiness["status"], trusted_actor_updates=counters["actor_optimizer_steps"])
            write_json(output / "progressive_progress.json", _jsonable(report))
    except (RuntimeError, ValueError, FloatingPointError, OSError) as error:
        if transaction_open:
            _rollback(engine, hooks, trusted, ema)
            policy_version = trusted_version
        report.update(status="PAUSED", reason=str(error), rolled_back=transaction_open)
        if transaction_open and budget_available():
            try:
                recovered = _physical(hooks, engine, policy_version, config.physical_controls_per_loop, True, counters)
                report["events"].append(dict(kind="physical_followup_after_rollback", physical=recovered))
            except (RuntimeError, ValueError, FloatingPointError, OSError) as recovery_error:
                report["events"].append(dict(kind="physical_followup_failed", reason=str(recovery_error)))
    finally:
        for group, val in original_lrs:
            group["lr"] = val
        report.update(trusted_checkpoint=trusted["receipt"], retained_policy_version=policy_version,
                      wm_ema_refreshes=ema.n_updates, independent_native_performed=source_guard is not None)
        write_json(output / "progressive_report.json", _jsonable(report))
    return _jsonable(report)
