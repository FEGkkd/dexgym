"""RSL-RL training for the fixed 52D reference-anchored physical task."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .env import EnvConfig, REFERENCE_PATH, TrackingEnv
from .mdp import ACTION_DIM, OBSERVATION_DIM, orientation_error


TASK_ID = "Bimanual HOI Motion Tracking PPO V1"
POLICY_CONTRACT = "v1d_pose_tracking_757"


@dataclass(frozen=True)
class PPOConfig:
    rollout: int = 64
    hidden: tuple[int, ...] = (512, 512, 256)
    learning_rate: float = 3e-4
    epochs: int = 5
    mini_batches: int = 8
    gamma: float = .99
    gae_lambda: float = .95
    clip_ratio: float = .2
    entropy: float = .005
    initial_std: float = .25
    max_grad_norm: float = 1.
    checkpoint_every: int = 100
    gravity_conditioning: bool = False


def timeout_corrected_rewards(rewards, terminal_values, truncated, gamma):
    """RSL GAE stops at all done flags. Add only the pre-reset time-limit value."""
    return rewards + gamma * torch.where(truncated, terminal_values.reshape_as(rewards), 0.)


def to_observation(values):
    from tensordict import TensorDict
    return TensorDict({"policy": values}, batch_size=[len(values)])


def make_models(observation_tensor, config):
    from rsl_rl.models import MLPModel
    from rsl_rl.modules.distribution import GaussianDistribution

    groups = {"actor": ["policy"], "critic": ["policy"]}
    observation = to_observation(observation_tensor)
    actor = MLPModel(observation, groups, "actor", ACTION_DIM, hidden_dims=config.hidden, activation="elu",
                     obs_normalization=True).to(observation_tensor.device)
    critic = MLPModel(observation, groups, "critic", 1, hidden_dims=config.hidden, activation="elu",
                      obs_normalization=True).to(observation_tensor.device)
    actor.distribution = GaussianDistribution(ACTION_DIM, init_std=config.initial_std, std_range=(.03, .8),
                                               std_type="log").to(observation_tensor.device)
    linear = [child for child in actor.mlp.modules() if isinstance(child, nn.Linear)][-1]
    with torch.no_grad():
        linear.weight.mul_(.01)
        linear.bias.zero_()
    return actor, critic


@torch.no_grad()
def update_observation_normalization(model, obs, gravity_conditioning):
    model.update_normalization(obs)
    if gravity_conditioning:
        # The last field is gravity Z in m/s². A constant early stage has
        # zero empirical variance, so use one physical scale across stages.
        normalizer = model.obs_normalizer
        spread = 9.81 * .5
        normalizer._mean[..., -1].fill_(-spread)
        normalizer._var[..., -1].fill_(spread ** 2)
        normalizer._std[..., -1].fill_(spread)


def start_ids(qualification, horizon, device, reference_path=REFERENCE_PATH):
    report = json.loads(Path(qualification).read_text(encoding="utf-8"))
    digest = sha256(Path(reference_path).read_bytes()).hexdigest()
    backend = "native" if str(device) == "cpu" else "warp"
    audited = report[backend]
    if audited["reference_sha256"] != digest:
        raise ValueError("RSI report does not identify the frozen reference")
    return np.asarray(audited["eligible_start_ids_by_control_horizon"][str(horizon)], dtype=np.int64)


def _check_policy_contract(payload):
    if payload["task_id"] != TASK_ID:
        raise ValueError("Checkpoint belongs to another task")
    if payload.get("policy_contract") != POLICY_CONTRACT:
        raise ValueError(f"Checkpoint does not use the active {POLICY_CONTRACT} observation and reward contract")


def load_checkpoint_models(checkpoint, device):
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    _check_policy_contract(payload)
    config = PPOConfig(**payload["ppo_config"])
    actor, critic = make_models(torch.zeros(1, OBSERVATION_DIM, device=device), config)
    actor.load_state_dict(payload["actor"])
    critic.load_state_dict(payload["critic"])
    return actor.eval(), critic.eval(), payload


def atomic_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _checkpoint_payload(actor, critic, algorithm, env, config, update, transitions, seconds):
    return dict(task_id=TASK_ID, policy_contract=POLICY_CONTRACT, reference_sha256=env.reference.sha256, ppo_config=asdict(config),
                actor=actor.state_dict(), critic=critic.state_dict(), optimizer=algorithm.optimizer.state_dict(),
                update=update, transitions=transitions, wall_seconds=seconds, num_envs=env.num_envs,
                ref_rng=env.rng.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(env.device) if env.device.type == "cuda" else None,
                horizon=env.config.horizon, gravity=env.config.gravity, seed=env.config.seed)


def train(env, output, updates, config=PPOConfig(), *, resume=None, milestones=(), evaluate_checkpoint=None,
          solver_capacity=None, append_logs=False):
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage
    from torch.utils.tensorboard import SummaryWriter

    if updates < 1 or config.rollout * env.num_envs % config.mini_batches:
        raise ValueError("Positive updates and an evenly divisible PPO rollout are required")
    if append_logs and resume is None:
        raise ValueError("Appending training logs requires an explicit checkpoint")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=append_logs)
    torch.manual_seed(env.config.seed)
    obs_tensor = env.reset()
    obs = to_observation(obs_tensor)
    actor, critic = make_models(obs_tensor, config)
    update_observation_normalization(actor, obs, config.gravity_conditioning)
    update_observation_normalization(critic, obs, config.gravity_conditioning)
    storage = RolloutStorage("rl", env.num_envs, config.rollout, obs, (ACTION_DIM,), device=str(env.device))
    algorithm = PPO(actor, critic, storage, learning_rate=config.learning_rate, num_learning_epochs=config.epochs,
                    num_mini_batches=config.mini_batches, clip_param=config.clip_ratio, gamma=config.gamma,
                    lam=config.gae_lambda, entropy_coef=config.entropy, max_grad_norm=config.max_grad_norm,
                    schedule="adaptive", desired_kl=.016, device=str(env.device))
    origin, prior_transitions, prior_seconds = 0, 0, 0.
    if resume is not None:
        payload = torch.load(resume, map_location=env.device, weights_only=True)
        _check_policy_contract(payload)
        if (payload["reference_sha256"] != env.reference.sha256
                or payload["ppo_config"]["rollout"] != config.rollout or payload["num_envs"] != env.num_envs):
            raise ValueError("Resume requires the same task, reference, world count and rollout length")
        actor.load_state_dict(payload["actor"])
        critic.load_state_dict(payload["critic"])
        algorithm.optimizer.load_state_dict(payload["optimizer"])
        algorithm.learning_rate = algorithm.optimizer.param_groups[0]["lr"]
        origin, prior_transitions, prior_seconds = payload["update"], payload["transitions"], payload["wall_seconds"]
        torch.set_rng_state(payload["torch_rng"].cpu())
        if env.device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), env.device)
        env.rng.set_state(payload["ref_rng"].cpu())
        obs = to_observation(env.reset())
    before_actor = [p.detach().clone() for p in actor.parameters()]
    before_critic = [p.detach().clone() for p in critic.parameters()]
    grad = []

    def track_grad(optimizer, args, kwargs):
        norms = [p.grad.norm().square() for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        grad.append(torch.stack(norms).sum().sqrt().detach())

    algorithm.optimizer.register_step_pre_hook(track_grad)
    config_path = output / (f"config_recovery_{origin:06d}.json" if append_logs else "config.json")
    config_path.write_text(json.dumps(dict(ppo=asdict(config), environment=asdict(env.config),
                                                      policy_contract=POLICY_CONTRACT, reference_sha256=env.reference.sha256,
                                                      resume=str(resume) if resume else None),
                                                 indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    evaluation_seconds = 0.
    updates_done = origin
    transitions = prior_transitions
    in_flight = torch.zeros(env.num_envs, device=env.device)
    limits = env.config.termination
    with SummaryWriter(log_dir=str(output / "tensorboard")) as tb, (output / "training_metrics.jsonl").open(
            "a" if append_logs else "w", encoding="utf-8", buffering=1) as log:
        for update in range(origin + 1, origin + updates + 1):
            step_started = time.perf_counter()
            sums = {}
            wrist_residuals = []
            penetration_max = torch.zeros(3, device=env.device)
            peak_contact_force = torch.zeros((), device=env.device)
            if solver_capacity is not None:
                solver_capacity.clear()
            grad.clear()
            with torch.inference_mode():
                for tick in range(config.rollout):
                    raw = algorithm.act(obs)
                    if tick == 0:
                        sample_count = min(env.num_envs, 128)
                        diagnostic_obs = to_observation(obs["policy"][:sample_count].clone())
                        observed_action = raw[:sample_count].clone()
                        observed_log_prob = actor.distribution.log_prob(raw)[:sample_count].clone()
                        observed_mean = actor.distribution.mean[:sample_count].clone()
                        sigma = actor.distribution.std
                        observed_std = sigma[:sample_count].clone() if sigma.ndim == 2 else sigma.clone()
                    step = env.step(raw)
                    terminal = step.transition
                    next_obs = to_observation(step.observation)
                    terminal_value = critic(to_observation(step.terminal_observation))
                    learner_reward = timeout_corrected_rewards(step.reward.total, terminal_value, terminal.truncated, config.gamma)
                    # advantages for true terminal states receive no bootstrap; time-limit bootstrap is added once above
                    algorithm.process_env_step(next_obs, learner_reward, terminal.done, {})
                    obs = next_obs
                    in_flight += 1
                    issued = step.action.issued.wrist_pose
                    wrist_displacement = torch.linalg.vector_norm(issued[..., :3] - step.goal.wrist_pose[..., :3], dim=-1)
                    wrist_rotation = torch.linalg.vector_norm(orientation_error(issued[..., 3:], step.goal.wrist_pose[..., 3:]), dim=-1)
                    wrist_residuals.append(torch.stack((wrist_displacement, wrist_rotation), dim=-1))
                    hand_error = (step.state.finger_q - step.goal.finger_q).abs().reshape(env.num_envs, 2, 20).mean(-1)
                    wrist_error = torch.linalg.vector_norm(step.state.wrist_pose[..., :3] - step.goal.wrist_pose[..., :3], dim=-1)
                    wrist_angle_error = torch.linalg.vector_norm(orientation_error(
                        step.state.wrist_pose[..., 3:], step.goal.wrist_pose[..., 3:]), dim=-1)
                    penetration_max = torch.maximum(penetration_max, torch.stack((
                        step.contacts.object_penetration.max(), step.contacts.self_penetration.max(),
                        step.contacts.cross_penetration.max())))
                    contact_force = step.contacts.peak_normal_force.amax(dim=(-1, -2))
                    peak_contact_force = torch.maximum(peak_contact_force, contact_force.max())
                    abnormal_depth = torch.maximum(
                        step.contacts.object_penetration,
                        torch.maximum(step.contacts.cross_penetration, step.contacts.self_penetration),
                    ) > limits.abnormal_collision_m
                    finger_residual = step.action.issued.finger_q - step.goal.finger_q
                    metrics = dict(reward=step.reward.total, object_position_m=step.error[0], object_rotation_rad=step.error[1],
                                   object_linear_velocity_error=step.error[2], object_angular_velocity_error=step.error[3],
                                   physical_drop=step.dropped, numerical_failure=terminal.numerical_failure,
                                   episode_failure=terminal.failure, reference_end=terminal.reference_end,
                                   timeout=terminal.truncated, done=terminal.done,
                                   done_length=torch.where(terminal.done, in_flight, 0.),
                                   reference_cursor=terminal.progress.cursor,
                                   overflow=step.contacts.overflow, object_penetration=step.contacts.object_penetration,
                                   command_infeasible=step.action.command_infeasible, finger_tracking_error=hand_error.mean(-1),
                                   wrist_tracking_error_m=wrist_error.mean(-1),
                                   left_finger_error_rad=hand_error[:, 0], right_finger_error_rad=hand_error[:, 1],
                                   left_wrist_error_m=wrist_error[:, 0], right_wrist_error_m=wrist_error[:, 1],
                                   left_wrist_error_rad=wrist_angle_error[:, 0], right_wrist_error_rad=wrist_angle_error[:, 1],
                                   left_contact=step.contacts.fraction[:, 0].mean(-1), right_contact=step.contacts.fraction[:, 1].mean(-1),
                                   max_force=contact_force,
                                   left_finger_residual_rms_rad=finger_residual[:, :20].square().mean(-1),
                                   right_finger_residual_rms_rad=finger_residual[:, 20:].square().mean(-1),
                                   failed_position=terminal.failure & (terminal.progress.position_failure_steps >= limits.persistence_steps),
                                   failed_rotation=terminal.failure & (terminal.progress.rotation_failure_steps >= limits.persistence_steps),
                                   failed_collision=terminal.failure & abnormal_depth & limits.terminate_on_penetration,
                                   wrist_action_rms=step.action.bounded_action[:, 40:].square().mean(-1).sqrt(),
                                   issued_wrist_displacement_m=wrist_displacement.amax(-1),
                                   issued_wrist_rotation_rad=wrist_rotation.amax(-1),
                                   action_saturated=(step.action.bounded_action.abs() >= .999).float().mean(-1),
                                   object_tracking=step.reward.object_tracking, hand_tracking=step.reward.hand_tracking,
                                   regularization=step.reward.regularization)
                    metrics.update({f"regularization_{name}": value for name, value in step.reward.regularizers.items()})
                    in_flight = torch.where(terminal.done, 0., in_flight)
                    for name, value in metrics.items():
                        sums[name] = sums.get(name, 0.) + value.float().mean()
                algorithm.compute_returns(obs)
                advantage_abs_max = storage.advantages.abs().max()
                return_abs_max = storage.returns.abs().max()
            collect_seconds = time.perf_counter() - step_started
            gradient_started = time.perf_counter()
            losses = algorithm.update()
            gradient_seconds = time.perf_counter() - gradient_started
            if not grad:
                raise RuntimeError("PPO performed no optimizer steps")
            # Keep normalization fixed during the rollout and its probability-ratio update.
            with torch.no_grad():
                actor(diagnostic_obs, stochastic_output=True)
                new_log_prob = actor.distribution.log_prob(observed_action)
                new_mean, new_std = actor.distribution.mean, actor.distribution.std
                kl = (torch.log(new_std / observed_std) + (observed_std.square() + (observed_mean - new_mean).square())
                      / (2 * new_std.square()) - .5).sum(-1).mean()
                clip_fraction = ((torch.exp(new_log_prob - observed_log_prob) - 1).abs() > config.clip_ratio).float().mean()
                collected_obs = to_observation(storage.observations["policy"].flatten(0, 1))
                update_observation_normalization(actor, collected_obs, config.gravity_conditioning)
                update_observation_normalization(critic, collected_obs, config.gravity_conditioning)
            transitions += env.num_envs * config.rollout
            updates_done = update
            stats = {name: float(v / config.rollout) for name, v in sums.items()}
            stats["episode_length"] = stats["done_length"] / stats["done"] if stats["done"] else 0.
            stats["episode_drop_fraction"] = stats["physical_drop"] / stats["done"] if stats["done"] else 0.
            stats["left_finger_residual_rms_rad"] = math.sqrt(stats["left_finger_residual_rms_rad"])
            stats["right_finger_residual_rms_rad"] = math.sqrt(stats["right_finger_residual_rms_rad"])
            stats["object_reward_contribution"] = env.config.reward.object_weight * stats["object_tracking"]
            stats["hand_reward_contribution"] = env.config.reward.hand_weight * stats["hand_tracking"]
            stats["positive_object_reward_fraction"] = stats["object_reward_contribution"] / max(
                stats["object_reward_contribution"] + stats["hand_reward_contribution"], 1e-12)
            stats["peak_contact_force_n"] = float(peak_contact_force)
            if solver_capacity is not None:
                stats.update(solver_capacity.metrics())
            stats.update({name: float(value) for name, value in losses.items()})
            residual = torch.cat(wrist_residuals)
            for name, values in (
                ("rms", residual.square().mean(0).sqrt()),
                ("p95", torch.quantile(residual, .95, dim=0)),
                ("max", residual.amax(0)),
            ):
                for side, (translation, rotation) in zip(("left", "right"), values.tolist(), strict=True):
                    stats[f"{side}_residual_translation_{name}_m"] = translation
                    stats[f"{side}_residual_rotation_{name}_rad"] = rotation
            for name, value in zip(("object", "self", "cross"), penetration_max.tolist(), strict=True):
                stats[f"max_{name}_penetration_m"] = value
            stats.update(update=update, transitions=transitions, time_seconds=time.perf_counter() - started + prior_seconds,
                         collect_seconds=collect_seconds, ppo_update_seconds=gradient_seconds, gravity=env.config.gravity,
                         horizon=env.config.horizon, learning_rate=algorithm.learning_rate,
                         diagnostic_kl=float(kl), diagnostic_clip_fraction=float(clip_fraction),
                         advantage_abs_max=float(advantage_abs_max), return_abs_max=float(return_abs_max),
                         gradient_norm_after_clip=float(torch.stack(grad).mean()), action_std=float(actor.distribution.std.mean()),
                         transitions_s=env.num_envs * config.rollout / (time.perf_counter() - step_started))
            stats["physics_world_substeps_s"] = stats["transitions_s"] * 10
            if env.device.type == "cuda":
                stats["gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(env.device)
                stats["gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(env.device)
            if not all(math.isfinite(value) for value in stats.values()):
                raise FloatingPointError(f"Non-finite PPO metrics at update {update}")
            line = json.dumps(stats, allow_nan=False)
            log.write(line + "\n")
            print(line, flush=True)
            for name, value in stats.items():
                tb.add_scalar(name, value, update)
            if stats["overflow"] or stats["numerical_failure"]:
                raise RuntimeError(f"Physics failure recorded at update {update}; see training_metrics.jsonl")
            retain = update % config.checkpoint_every == 0 or update == origin + updates
            scheduled = update in milestones and evaluate_checkpoint is not None
            if retain or scheduled:
                payload = _checkpoint_payload(actor, critic, algorithm, env, config, update, transitions,
                                              time.perf_counter() - started + prior_seconds)
                filename = (("latest.pt" if update == origin + updates else f"update_{update:06d}.pt")
                            if retain else f"evaluation_{update:06d}.pt")
                path = output / filename
                atomic_checkpoint(payload, path)
                if scheduled:
                    evaluation_start = time.perf_counter()
                    previous_reward = env.config.reward
                    next_horizon, next_gravity = evaluate_checkpoint(update, path, env.config.horizon, env.config.gravity)
                    evaluation_seconds += time.perf_counter() - evaluation_start
                    changed = ((next_horizon, next_gravity) != (env.config.horizon, env.config.gravity)
                               or env.config.reward != previous_reward)
                    if changed and update < origin + updates:
                        with torch.inference_mode():
                            env.set_curriculum(next_horizon, next_gravity)
                            with env.batch.stream():
                                if abs(float(env.batch.gravity()[0, 2]) + 9.81 * next_gravity) > 1.e-5:
                                    raise RuntimeError("Curriculum gravity does not match solver gravity")
                            obs = to_observation(env.reset())
                            in_flight = torch.zeros_like(in_flight)
                    if not retain:
                        path.unlink()
        tb.flush()
    actor_change = max(float((p.detach() - old).abs().max()) for p, old in zip(actor.parameters(), before_actor, strict=True))
    critic_change = max(float((p.detach() - old).abs().max()) for p, old in zip(critic.parameters(), before_critic, strict=True))
    if min(actor_change, critic_change) <= 0:
        raise RuntimeError("The actor and critic must both be updated by PPO")
    seconds = time.perf_counter() - started
    summary = dict(training_executed=True, update=updates_done, updates_this_run=updates_done - origin,
                   transitions=transitions, wall_seconds=seconds + prior_seconds,
                   evaluation_seconds_this_run=evaluation_seconds,
                   gpu_hours_this_run=(seconds - evaluation_seconds) / 3600 if env.device.type == "cuda" else 0.,
                   actor_max_delta=actor_change, critic_max_delta=critic_change, resumed_from=str(resume) if resume else None)
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--gravity", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=49)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--rollout", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    indices = start_ids(args.qualification, args.horizon, args.device, args.reference)
    env = TrackingEnv(EnvConfig(num_envs=args.num_envs, device=args.device, horizon=args.horizon,
                                gravity=args.gravity, seed=args.seed), reference_path=args.reference, qualified_frames=indices)
    train(env, args.output, args.updates, PPOConfig(rollout=args.rollout, checkpoint_every=args.checkpoint_every), resume=args.resume)


if __name__ == "__main__":
    main()
