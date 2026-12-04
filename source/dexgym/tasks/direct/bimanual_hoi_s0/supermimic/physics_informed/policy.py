"""Run guarded progressive SuperMimic updates from a fitted Cube1 world model."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from ..config import make_physical_env
from ..contact_qualification import load_contact_cases
from ..contact_repair import experiment, read_json, record_run
from ..contact_sampling import collect_contact_pairs
from ..evaluate import write_json
from ..exploration import StructuredExplorer
from ..replay import CubeReplay
from ..task_adapter import ExactPPOActor, physics_context
from ..train import BASELINE, bind_outputs, file_hash, module_hash
from .cotraining import (
    CoTrainingConfig, CoTrainingHooks, native_watchdog, real_critic_contexts, real_critic_update,
    run_progressive_cotraining,
)
from .fitting import MatchedBranches, load_training_rollout
from .qualify import arguments, certify, load_candidate
from .replay import WrenchReplayEnv, valid_reference_ranges
from .train import event
from .wrench_collection import SubstepWrenchCollector


def bind_online_env(engine, asset, reference, starts, scene, manifest, args):
    task = engine.task
    train = manifest["splits"]["train"]["reference_ranges"]
    physical = make_physical_env(asset.load_model(), reference, starts, num_envs=args.num_envs,
                                 device=str(engine.device), seed=args.seed + 790)
    physical.starts = physical.starts[valid_reference_ranges(physical.starts, train, reserve=16)]
    if not len(physical.starts):
        raise ValueError("No legal online training RSI start inside registered train ranges")
    wrapper = WrenchReplayEnv(physical, train, keep_substep_state=False, keep_critic_context=True)
    storage = CubeReplay(args.buffer_steps, wrapper)
    storage.restrict_training_reference_ranges(train)
    task.physical = physical
    task.env = engine.env = wrapper
    task.simulator_context = physics_context(physical)
    task.encoder_bias = task.simulator_context.new_empty((physical.num_envs, 0))
    engine.obs = wrapper.reset()[0]["policy"]
    task.explorer = StructuredExplorer(physical.num_envs, physical.device, seed=args.seed + 2210,
                                       proportions=(.50, .25, .20, .05))
    teacher = ExactPPOActor(task.teacher).eval().requires_grad_(False)

    def explore(raw, _memory):
        fresh = task.explorer(raw, wrapper.episode_id)
        ids = task.explorer.behavior_id
        wrapper.behavior_id.copy_(ids)
        return torch.where(ids[:, None] == 3, teacher(engine.obs), fresh)

    task.collection_action = explore
    engine.buffer = storage
    return dict(scene, num_envs=physical.num_envs)


class MeasuredPolicyHooks:
    def __init__(self, args, engine, asset, reference, starts, scene, manifest, manifest_sha, runner):
        self.args, self.asset, self.reference, self.starts = args, asset, reference, starts
        self.scene, self.manifest, self.runner = scene, manifest, runner
        self.oracle, self.protocol = read_json(args.oracle), read_json(args.protocol)
        self.manifest_sha = manifest_sha
        self.latest = read_json(args.readiness)
        self.critic_rng = torch.Generator(device=engine.device).manual_seed(args.seed + 17121)
        self.watchdogs = 0
        self.baseline = None
        self.development = load_contact_cases(args.development_pairs, engine.device, split="development", manifest=manifest)
        self.readiness_runs = 0
        self.qualification_attempts = 0
        self.qualification_substeps = 0

    def collect(self, engine, version, steps, recovery):
        engine.env.policy_version = version
        buffer = engine.buffer
        cols = torch.arange(buffer.ptr, buffer.ptr + steps, device=engine.device) % buffer.capacity
        if recovery:
            engine.task.explorer.weights.copy_(engine.task.explorer.weights.new_tensor((.30, .20, .45, .05)))
        stats = engine.collect(steps)
        attempted = steps * engine.env.num_envs
        actual = buffer.data
        valid = actual["valid"][cols]
        actor = module_hash(engine.actor)
        mode = actual["contact_mode"][cols].long()
        physical = dict(
            attempted_controls=attempted, valid_controls=int(valid.sum()),
            solver_substeps=int(actual["physical_substeps"][cols].sum()), actor_sha256=actor, policy_version=version,
            numerical_failures=int(actual["numerical_failure"][cols].sum()),
            solver_overflows=int(actual["solver_overflow"][cols].sum()),
            valid_wrench_controls=int(actual["wrench_valid"][cols].all(-1).sum()),
            valid_by_behavior=[int((valid & (actual["behavior_id"][cols] == n)).sum()) for n in range(4)],
            loaded_left_substeps=int(((mode & 1) > 0).sum()), loaded_right_substeps=int(((mode & 2) > 0).sum()),
            real_return=float(stats["reward"]),
        )
        event(self.args.output, "current_policy_physics", **physical)
        return physical

    def train_wm(self, engine, steps, _ema):
        before = self.runner.step_count
        seconds = engine.profile_time()
        positions = self.runner.positions
        for _ in range(steps):
            stats = self.runner.update(window=4)
        return dict(optimizer_steps=self.runner.step_count - before, supervised_positions=self.runner.positions - positions,
                    seconds=engine.profile_time() - seconds, loss=float(stats["wm_loss"]))

    def critic_data(self, engine, _version):
        batch = engine.buffer.sample(384, min(12, engine.buffer.size), split="train", generator=self.critic_rng)
        columns = engine.task.critic(batch["pre_reset_observation"].flatten(0, 1)).reshape(
            *batch["reward"].shape, -1
        )
        return real_critic_contexts(engine, batch, next_context=columns)

    def anchors(self, engine):
        selected = self.development["solver_match"][:, 0] & self.development["center_valid"][:, 0]
        rows = selected.nonzero().flatten()[:128]
        data = self.development
        task = engine.task
        return dict(
            x=data["start"][rows, 0], m=task.encode_memory({key: value[rows] for key, value in data["memory"].items()}),
            aux=data["auxiliary"][rows, 0], env=torch.zeros_like(rows),
            sim_context=task.simulator_context[:1].expand(len(rows), -1),
        )

    def readiness(self, engine):
        binding = self.latest["binding"]
        if binding["model_sha256"] == module_hash(engine.wm) and binding["actor_sha256"] == module_hash(engine.actor):
            return self.latest
        self.readiness_runs += 1
        path = self.args.output / f"current_policy_holdout_{self.readiness_runs:02d}"
        physical = make_physical_env(self.asset.load_model(), self.reference, self.starts, num_envs=48,
                                     device=str(engine.device), seed=self.args.seed + 18000 + self.readiness_runs)
        collector = SubstepWrenchCollector(physical)
        _, receipt = collect_contact_pairs(
            engine, physical, self.manifest, split="qualification", output=path, teacher=engine.actor,
            budget=24000, episode_offset=1024 + 240 * (self.readiness_runs - 1), substep_collector=collector,
        )
        self.qualification_attempts += receipt["attempted_controls"]
        self.qualification_substeps += receipt["physical_solver_substeps"]
        record_run(path, self.args, self.scene, diagnostic_only=False, snapshot_receipt_sha256=file_hash(
            self.args.snapshot_receipt), contact_manifest_sha256=self.manifest_sha,
            source_actor_sha256=module_hash(engine.actor), use="current policy monitor, separate physical episodes")
        out = self.args.output / f"current_readiness_{self.readiness_runs:02d}"
        self.latest = certify(engine, self.asset, self.reference, self.starts, self.scene, self.manifest,
                              self.oracle, path, out, self.protocol, seed=self.args.seed + self.readiness_runs,
                              max_cases=self.args.max_cases, formal=False)
        return self.latest

    def watchdog(self, engine, _horizon):
        output = self.args.output / f"native_{self.watchdogs:02d}"
        self.watchdogs += 1
        report = native_watchdog(engine, self.asset, self.reference, self.starts, output,
                                 baseline_report=self.baseline, baseline_dir=BASELINE)
        if self.baseline is None:
            self.baseline = report["native"]
        return report

    def save(self, engine, tag, ema_state, counters):
        path = self.args.output / "checkpoints" / tag
        path.mkdir(parents=True, exist_ok=False)
        checkpoint = bind_outputs(path, "learner", engine, self.scene, counters)
        torch.save(ema_state, path / "wm_ema.pt")
        return dict(path=str(checkpoint), sha256=file_hash(checkpoint), ema_sha256=file_hash(path / "wm_ema.pt"))

    def rollback(self, engine, receipt):
        if file_hash(receipt["path"]) != receipt["sha256"]:
            raise ValueError("The last trusted checkpoint differs from its receipt")
        engine.load(receipt["path"])


def main():
    parser = arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--train-rollout", type=Path, required=True)
    parser.add_argument("--train-pairs", type=Path, nargs="+", required=True)
    parser.add_argument("--snapshot-receipt", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--buffer-steps", type=int, default=128)
    parser.add_argument("--critic-controls", type=int, default=64)
    parser.add_argument("--critic-updates", type=int, default=32)
    parser.add_argument("--actor-updates", type=int, default=16)
    parser.add_argument("--total-physical-budget", type=int, default=100000)
    parser.add_argument("--batch", type=int, default=768)
    parser.add_argument("--pair-batch", type=int, default=48)
    parser.add_argument("--keypoint-weight", type=float, default=.35)
    parser.add_argument("--wrench-weight", type=float, default=.6)
    parser.add_argument("--paired-weight", type=float, default=.05)
    parser.add_argument("--run-native-at-level-zero", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    if (not 12 <= args.critic_controls < args.buffer_steps or not 1 <= args.critic_updates <= 128
            or args.critic_controls * args.num_envs >= args.total_physical_budget):
        parser.error("Critic warm-up must fit in the real replay and physical budget")
    args.output.mkdir(parents=True, exist_ok=False)
    experiment(args.seed)
    engine, asset, ref, starts, scene, _, manifest, manifest_sha, spec, segments = load_candidate(args)
    previous = engine.buffer
    directed = load_training_rollout(args.train_rollout, engine, scene, args.manifest, split="train",
                                     manifest_sha=manifest_sha)
    directed.restrict_training_reference_ranges(manifest["splits"]["train"]["reference_ranges"])
    pairs = MatchedBranches(args.train_pairs, manifest, engine, segments, args.seed + 7116)
    identity = bind_online_env(engine, asset, ref, starts, scene, manifest, args)
    # Preserve the model/optimizer loaded above. Install the task's real loss adapter
    # while leaving the already constructed WM architecture and parameters intact.
    from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph
    from .fitting import AdditionalSupervision, FittingPass

    engine.world_model_supervision = AdditionalSupervision(engine, wrench_weight=args.wrench_weight,
                                                           paired_weight=args.paired_weight)
    engine.wm_gradient_graph = WorldModelGradientGraph(engine) if engine.device.type == "cuda" else None
    runner = FittingPass(engine, ((engine.buffer, .5), (previous, .25), (directed, .25)), pairs, segments, args)
    identity.update(architecture=read_json(args.candidate.with_suffix(".json"))["identity"]["architecture"],
                    temporal_wrench_segments=segments, extension="cube1-v1e2-physics-informed")
    hooks = MeasuredPolicyHooks(args, engine, asset, ref, starts, identity, manifest, manifest_sha, runner)
    actor_before, critic_before = module_hash(engine.actor), module_hash(engine.critic)
    physics = hooks.collect(engine, 0, args.critic_controls, False)
    critic = [real_critic_update(engine, hooks.critic_data(engine, 0), 0, zero_tail=index < 16)
              for index in range(args.critic_updates)]
    if module_hash(engine.actor) != actor_before or module_hash(engine.critic) == critic_before:
        raise RuntimeError("Real-only warm-up must update the Critic and preserve the Actor")
    write_json(args.output / "measured_critic_warmup.json", dict(
        physical=physics, updates=critic, optimizer_steps=sum(row["optimizer_steps"] for row in critic),
        measured_samples=sum(row["samples"] for row in critic), actor_sha256=actor_before,
        critic_before=critic_before, critic_after=module_hash(engine.critic),
        bootstrap_for_actor=0., value_model_formal_calibration=False,
    ))
    config = CoTrainingConfig(actor_limit=args.actor_updates, burst_updates=min(16, max(1, args.actor_updates)),
                              physical_budget=args.total_physical_budget - physics["attempted_controls"], seed=args.seed)
    callbacks = CoTrainingHooks(hooks.collect, hooks.train_wm, hooks.critic_data, hooks.readiness,
                                hooks.anchors, hooks.watchdog, hooks.save, hooks.rollback)
    result = run_progressive_cotraining(engine, callbacks, output=args.output, config=config)
    if args.run_native_at_level_zero and not result.get("native_before"):
        result["migrated_ppo6000_native"] = hooks.watchdog(engine, 0)
    result.update(inherited_policy_physical_cost=1_572_864_000, wall_seconds=perf_counter() - started,
                  real_critic_initial_optimizer_steps=sum(row["optimizer_steps"] for row in critic),
                  initial_critic_collection=physics, subsequent_qualification_controls=hooks.qualification_attempts,
                  subsequent_qualification_solver_substeps=hooks.qualification_substeps)
    write_json(args.output / "policy_summary.json", result)
    record_run(args.output, args, identity, candidate_sha256=file_hash(args.candidate), readiness=hooks.latest)


if __name__ == "__main__":
    main()
