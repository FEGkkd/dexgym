"""Fit and compare physics-informed Cube1 dynamics on sealed real Replay releases."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from ..contact_qualification import contact_gradients, contact_prediction, load_contact_cases
from ..contact_repair import build_engine, experiment, read_json, record_run
from ..evaluate import write_json
from ..qualification import _error_report, _prediction_errors, constant_velocity
from ..train import LIBRARY, TEACHER, bind_outputs, file_hash, module_hash
from .collect import HISTORICAL_TRANSITIONS
from .fitting import MatchedBranches, load_training_rollout, make_fit
from .losses import group_wrench_targets
from .model import VARIANTS
from .rigid_body_dynamics import RigidBodySpec


PPO_INHERITED_TRANSITIONS = 1_572_864_000
HORIZONS = (1, 2, 4, 8)


def _scalars(row):
    return {name: value.tolist() if torch.is_tensor(value) else value for name, value in row.items()}


def event(output, kind, **values):
    row = json.dumps({"phase": kind, **values}, ensure_ascii=False)
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(row + "\n")
    print(row, flush=True)


@torch.no_grad()
def rollout_report(engine, pool, segments, *, batch=1024, seed=42889):
    expected = pool.sample(batch, max(HORIZONS), split="train",
                           generator=torch.Generator(device=engine.device).manual_seed(seed))
    task = engine.task
    start = x = expected["x"][:, 0]
    aux_context = expected["aux"][:, 0]
    sim = task.simulator_context[:1].expand(len(x), -1)
    labels = expected["x1"]
    mask = expected["mask"].bool()
    mode = expected["contact_mode"].long()
    hands = torch.stack(((mode & 1) != 0, (mode & 2) != 0), -1)
    wrench, available, contact = group_wrench_targets(
        expected["hand_wrench_world"], expected["wrench_valid"], segments=segments, contact_10=hands
    )
    forward = getattr(engine.wm, "forward_with_aux", None)
    result = {"seed": seed, "sampled_windows": batch, "unique_episodes": int(expected["episode_id"][:, 0].unique().numel()),
              "horizons": {}, "one_step_wrench": None}
    for j in range(max(HORIZONS)):
        command = expected["u"][:, j]
        dynamics = task.dynamics(x, sim, aux_context)
        if forward is None:
            x, _ = engine.wm(x, command, dynamics)
        else:
            x, _, extra = forward(x, command, dynamics)
            if j == 0:
                delta = extra["wrench"] - wrench[:, 0]
                use = (available[:, 0] & mask[:, 0, None, None])
                loaded = contact[:, 0] > 0
                result["one_step_wrench"] = {
                    name: [{"sampled_segments": int(good[..., side].sum()),
                            "force_p95_n": float(torch.quantile(delta[..., side, :3].norm(dim=-1)[good[..., side]], .95)),
                            "torque_p95_nm": float(torch.quantile(delta[..., side, 3:].norm(dim=-1)[good[..., side]], .95))}
                           if bool(good[..., side].any()) else {"sampled_segments": 0} for side in range(2)]
                    for name, good in (("loaded", use & loaded), ("unloaded", use & ~loaded))
                }
        aux_context = task.replay_auxiliary(aux_context, expected["c"][:, j])
        horizon = j + 1
        if horizon not in HORIZONS:
            continue
        actual = labels[:, j]
        geometry = task.codec.decode(actual)
        active = mask[:, j]
        actual_hands = hands[:, :horizon]
        initial = actual_hands[:, 0, 0]
        other = actual_hands != initial[:, None, None]
        subsets = dict(all=active, left_only=active & initial[:, 0] & ~initial[:, 1],
                       right_only=active & ~initial[:, 0] & initial[:, 1], both=active & initial.all(-1),
                       no_initial_contact=active & ~initial.any(-1),
                       contact_switch=active & other.flatten(1).any(-1))
        predictions = {"world_model": x, "persistence": start,
                       "constant_velocity": constant_velocity(task.codec, start, horizon * .02)}
        result["horizons"][str(horizon)] = {}
        for algorithm, prediction in predictions.items():
            errors = _prediction_errors(task.codec, prediction, actual, geometry)
            result["horizons"][str(horizon)][algorithm] = {
                name: _error_report(errors, selection) for name, selection in subsets.items()
            }
    return result


def measure_development(engine, development, branch_development, segments, *, full):
    result = {"rollout": rollout_report(engine, development, segments)}
    if full:
        result["branch_prediction"] = contact_prediction(engine, branch_development)
        result["branch_gradient"] = contact_gradients(engine, branch_development)
    return result


def rank(report):
    """Registered before fit. Favor the short-horizon forecast for early learning."""
    score = 0.
    for horizon, weight, scales in (("1", 2., (5., 8., 6.)), ("2", 1., (8., 12., 8.)),
                                    ("4", .25, (5., 5., 4.))):
        row = report["rollout"]["horizons"][horizon]["world_model"]["all"]
        for key, scale in zip(("object_position_mm", "object_rotation_deg", "keypoint_mm"), scales, strict=True):
            data = row[key]
            score += weight * (data["p95"] / scale if data["p95"] is not None and not data["nonfinite"] else 100.)
    return score


def _configure(args):
    engine, asset, reference, starts, scene, history = build_engine(args, with_replay=True)
    manifest = read_json(args.manifest)
    manifest_sha = file_hash(args.manifest)
    if manifest["reference_sha256"] != scene["reference_sha256"]:
        raise ValueError("Replay split and WM source have different Cube1 references")
    engine.buffer.restrict_training_reference_ranges(manifest["splits"]["train"]["reference_ranges"])
    oracle = read_json(args.oracle)
    spec = RigidBodySpec.from_model(engine.task.physical.model)
    compiled = json.loads(json.dumps(spec.audit()))
    if (oracle["status"] != "PASS" or not oracle["numeric_gate"] or oracle["split"] != "development"
            or oracle["asset"] != compiled or oracle["split_manifest_sha256"] != manifest_sha):
        raise ValueError("Require a passing development Oracle bound to the actual compiled Cube1 scene")
    segments = oracle["chosen_k"]
    if not segments:
        raise ValueError("The development Oracle selected no temporal wrench resolution")
    return engine, asset, reference, starts, scene, history, manifest, manifest_sha, spec, segments


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    experiment(args.seed)
    start = perf_counter()
    requested_backend = args.backend
    # The restored V1-E/E.1 weights and optimizer are installed first. The load
    # neither modifies the teacher nor samples historical qualification lanes.
    args.execution_backend = "eager"
    engine, _, _, _, scene, history, manifest, manifest_sha, spec, segments = _configure(args)
    initial_actor = module_hash(engine.actor)
    experiment(args.seed + 7901)
    targeted = [load_training_rollout(path, engine, scene, args.manifest, split="train", manifest_sha=manifest_sha)
                for path in args.train_rollout]
    for replay in targeted:
        replay.restrict_training_reference_ranges(manifest["splits"]["train"]["reference_ranges"])
    development = load_training_rollout(args.development_rollout, engine, scene, args.manifest,
                                        split="development", manifest_sha=manifest_sha)
    dev_pairs = load_contact_cases(args.development_pairs, engine.device, split="development", manifest=manifest)
    pairs = MatchedBranches(args.train_pairs, manifest, engine, segments, args.seed + args.start_update + 1281)
    share = .65 / len(targeted)
    pools = [(engine.buffer, .35), *((replay, share) for replay in targeted)]
    record_run(args.output, args, scene, historical_wm_cost=HISTORICAL_TRANSITIONS,
               inherited_ppo_cost=PPO_INHERITED_TRANSITIONS, replay_sha256=file_hash(args.replay),
               starting_wm_sha256=file_hash(args.checkpoint), prior_accounting=history,
               split_sha256=manifest_sha, oracle_sha256=file_hash(args.oracle), segments=segments,
               selected_using="development only", paired_coverage=pairs.summary,
               model_comparison_protocol={"short_pose_score": "registered rank over 1, 2 and 4 steps",
                                          "behavior_data": "shared 35% historical and 65% new real windows",
                                          "actor_unchanged": True})
    runner = make_fit(engine, variant=args.variant, spec=spec, segments=segments, backend=requested_backend,
                      pools=pools, paired=pairs, args=args, resume=args.resume)
    variant_scene = dict(scene, architecture=args.variant, temporal_wrench_segments=segments,
                         extension="cube1-v1e2-physics-informed")
    assessment = measure_development(engine, development, dev_pairs, segments, full=False)
    write_json(args.output / "initial_development.json", assessment)
    event(args.output, "start", variant=args.variant, start_update=args.start_update, segments=segments,
          development_score=rank(assessment), parameters=sum(p.numel() for p in engine.wm.parameters()))
    curve = []
    if engine.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(engine.device)
    tick = engine.profile_time()
    score_best = float("inf")
    best = None
    for update in range(args.start_update + 1, args.updates + 1):
        window = 1 if update <= args.one_step_updates else 4 if update <= args.eight_step_after else 8
        stats = runner.update(window=window)
        if update % args.measure_every and update != args.updates:
            continue
        elapsed = engine.profile_time() - tick
        report = measure_development(engine, development, dev_pairs, segments,
                                     full=update in (1000, 3000, 5000, 10000, 20000, 40000, args.updates))
        score = rank(report)
        accounting = dict(wm_optimizer_steps_in_run=update - args.start_update, actual_wm_update=update,
                          wm_supervised_positions=runner.positions, paired_sample_draws=runner.pair_draws,
                          actor_updates=0, critic_updates=0, imagined_transitions=0)
        row = dict(update=update, train_window=window, development_score=score, train_interval_seconds=elapsed,
                   **_scalars(stats), **accounting)
        curve.append(row)
        write_json(args.output / f"development_{update:05d}.json", report)
        if score < score_best or update in (1000, 3000, 5000, 10000, 20000, 40000, args.updates):
            checkpoint = bind_outputs(args.output, f"wm_{update:05d}", engine, variant_scene, accounting)
            if score < score_best:
                best = dict(update=update, path=checkpoint.name, sha256=file_hash(checkpoint), score=score)
                score_best = score
        write_json(args.output / "progress.json", dict(variant=args.variant, best=best, curve=curve))
        event(args.output, "fit", variant=args.variant, **row)
        tick = engine.profile_time()
    if module_hash(engine.actor) != initial_actor:
        raise RuntimeError("Actor changed during a matched WM-only experiment")
    write_json(args.output / "summary.json", dict(
        variant=args.variant, best=best, curve=curve, seconds=perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(engine.device) if engine.device.type == "cuda" else None,
        execution_backend=requested_backend, train_wm_updates=args.updates - args.start_update,
        valid_pairs=pairs.summary, wm_supervised_positions=runner.positions,
        paired_sample_draws=runner.pair_draws, actor_updates=0, critic_updates=0, online_controls=0,
    ))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True, help="Published V1-E.1 warm start")
    cli.add_argument("--replay", type=Path, required=True, help="Original retained historical Replay")
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--oracle", type=Path, required=True)
    cli.add_argument("--train-rollout", type=Path, nargs="+", required=True)
    cli.add_argument("--train-pairs", type=Path, nargs="+", required=True)
    cli.add_argument("--development-rollout", type=Path, required=True)
    cli.add_argument("--development-pairs", type=Path, required=True)
    cli.add_argument("--library", type=Path, default=LIBRARY)
    cli.add_argument("--teacher", type=Path, default=TEACHER)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--seed", type=int, default=49)
    cli.add_argument("--variant", choices=VARIANTS, required=True)
    cli.add_argument("--backend", choices=("eager", "cuda_graph"), default="cuda_graph")
    cli.add_argument("--batch", type=int, default=768)
    cli.add_argument("--pair-batch", type=int, default=48)
    cli.add_argument("--one-step-updates", type=int, default=250)
    cli.add_argument("--eight-step-after", type=int, default=5000)
    cli.add_argument("--updates", type=int, default=3000)
    cli.add_argument("--measure-every", type=int, default=500)
    cli.add_argument("--start-update", type=int, default=0)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--wrench-weight", type=float, default=.6)
    cli.add_argument("--paired-weight", type=float, default=.05)
    cli.add_argument("--keypoint-weight", type=float, default=.35)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if (args.batch < 12 or args.pair_batch < 3 or args.measure_every < 1
            or not 0 <= args.start_update < args.updates <= 40000
            or bool(args.start_update) != bool(args.resume)):
        cli.error("Use a bounded positive schedule and supply the exact checkpoint for a continuation")
    fit(args)


if __name__ == "__main__":
    main()
