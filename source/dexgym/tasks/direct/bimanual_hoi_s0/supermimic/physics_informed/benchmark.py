"""Measure the new capture and WM work independently on a fixed real workload."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph

from ..config import load_teacher, make_physical_env
from ..contact_repair import experiment, open_scene, record_run
from ..evaluate import write_json
from ..task_adapter import ExactPPOActor
from .qualify import arguments, load_candidate
from .fitting import AdditionalSupervision, load_training_rollout
from .replay import PhysicalWindowMix
from .wrench_collection import SubstepWrenchCollector


def timing(call, repetitions):
    torch.cuda.synchronize()
    start = perf_counter()
    result = None
    for _ in range(repetitions):
        result = call()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1.e3 / repetitions, result


@torch.no_grad()
def collection(args, asset, reference, starts, teacher):
    physical = make_physical_env(asset.load_model(), reference, starts, num_envs=args.profile_envs,
                                 device=args.device, seed=args.seed + 812)
    lanes = torch.arange(physical.num_envs, device=physical.device)
    frames = physical.starts[lanes % len(physical.starts)]
    collector = SubstepWrenchCollector(physical)
    report = {"ordinary": [], "captured": []}
    rng = physical.rng.get_state()
    for capture in (True, False, False, True, True, False):
        physical.rng.set_state(rng)
        obs = physical.reset(frames=frames)

        def advance():
            nonlocal obs
            raw = teacher(obs)
            if capture:
                with collector.capture():
                    solved = physical.step(raw)
                sample = collector.result()
                _ = sample.interval_hand_impulse_world
            else:
                solved = physical.step(raw)
            obs = solved.observation

        timing(advance, 10)
        physical.rng.set_state(rng)
        obs = physical.reset(frames=frames)
        elapsed, _ = timing(advance, args.repetitions)
        report["captured" if capture else "ordinary"].append(elapsed)
    nominal, new = median(report["ordinary"]), median(report["captured"])
    return dict(**report, ms_nominal=nominal, ms_wrench=new, relative_overhead=(new / nominal) - 1.,
                num_envs=args.profile_envs, substeps=10, measured_controls_per_arm=3 * args.repetitions,
                debug_export=False)


def world_model(args, engine, pool, segments):
    from dataclasses import replace

    engine.cfg = replace(engine.cfg, wm_window=4, wm_batch=args.profile_batch)
    engine.world_model_supervision = AdditionalSupervision(engine)
    mix = PhysicalWindowMix([(pool, 1.)], torch.Generator(device=engine.device).manual_seed(args.seed + 370),
                            device=engine.device, segments=segments)
    batch = mix.sample(args.profile_batch, 4)
    sampled_ms, _ = timing(lambda: mix.sample(args.profile_batch, 4), args.repetitions)
    graph = WorldModelGradientGraph(engine)

    def gradients():
        loss, metrics = engine.world_model_losses(batch)
        gradients = tuple(torch.autograd.grad(value, tuple(engine.modules()[name].parameters()))
                          for name, value in zip(("wm", "fail_head"), loss, strict=True))
        return metrics, gradients

    eager_stats, eager_grad = gradients()
    graph_stats, graph_grad = graph(batch)
    for eager, capture in zip(eager_grad, graph_grad, strict=True):
        for actual, expected in zip(eager, capture, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2.e-3, atol=2.e-5)
    eager_ms, _ = timing(gradients, args.repetitions)
    graph_ms, _ = timing(lambda: graph(batch), args.repetitions)
    state = batch["x"][:, 0]
    task = engine.task
    cmd = batch["u"][:, 0]
    dynamics = task.dynamics(state, task.simulator_context[batch["env"]], batch["aux"][:, 0])
    costs = {}
    with torch.no_grad():
        costs["one_control_model_forward_ms"], _ = timing(
            lambda: engine.wm(state, cmd, dynamics), args.repetitions)
        feature = getattr(engine.wm, "wrench_features", None)
        if feature is not None:
            costs["contact_geometry_extra_features_ms"], _ = timing(
                lambda: feature(state, cmd, dynamics), args.repetitions)
            hidden = engine.wm.norm(engine.wm.inputs(dynamics, cmd))
            for layer in tuple(engine.wm.net.children())[:-1]:
                hidden = layer(hidden)
            wrench_features = torch.cat((hidden, feature(state, cmd, dynamics)), -1)
            costs["wrench_linear_projection_ms"], _ = timing(
                lambda: engine.wm.wrench_head(wrench_features), args.repetitions)
            rigid = engine.wm.rigid_body
            if rigid is not None:
                _, _, outputs = engine.wm.forward_with_aux(state, cmd, dynamics)
                costs["physics_integrator_ms"], _ = timing(
                    lambda: rigid(state, outputs["wrench"], task.simulator_context[batch["env"], :3],
                                  outputs["residual_wrench"]),
                    args.repetitions)
    return dict(graph_gradient_asserted_close=True, eager_ms=eager_ms, graph_ms=graph_ms,
                graph_speedup=eager_ms / graph_ms, replay_sampling_ms=sampled_ms,
                loss=float(eager_stats["wm_loss"]), graph_loss=float(graph_stats["wm_loss"]),
                batch=args.profile_batch, window=4, repetitions=args.repetitions,
                workload="Measured 4-step WM and failure-head forward/backward, optimizer excluded", **costs)


def main():
    parser = arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--train-rollout", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=32)
    parser.add_argument("--profile-envs", type=int, default=64)
    parser.add_argument("--profile-batch", type=int, default=384)
    args = parser.parse_args()
    if not args.device.startswith("cuda") or args.repetitions < 8 or args.profile_envs < 4:
        parser.error("Use CUDA and a repeated, batched physical measurement")
    args.output.mkdir(parents=True, exist_ok=False)
    experiment(args.seed)
    engine, asset, reference, starts, scene, _, _, stamp, _, segments = load_candidate(args)
    teacher = ExactPPOActor(load_teacher(args.teacher, reference, args.device)[0]).eval()
    pool = load_training_rollout(args.train_rollout, engine, scene, args.manifest, split="train", manifest_sha=stamp)
    result = dict(collection=collection(args, asset, reference, starts, teacher),
                  world_model=world_model(args, engine, pool, segments))
    write_json(args.output / "benchmark.json", result)
    record_run(args.output, args, scene)


if __name__ == "__main__":
    main()
