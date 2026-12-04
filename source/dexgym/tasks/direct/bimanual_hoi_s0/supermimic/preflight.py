"""Exercise the Cube1 SuperMimic contract on a small real Warp collection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from dexgym.algorithms.supermimic.dex_reference.engine import SuperMimicEngine

from ..assets import load_object_asset
from ..cube1_reward_ab import shared_starts
from ..reference.cube1 import load_cube1_reference
from .codec import HybridStateCodec, wrist_endpoint_errors
from .config import load_teacher, make_learner_config, make_physical_env
from .exploration import StructuredExplorer, coverage_report
from .replay import CubeReplay, PhysicalReplayEnv
from .task_adapter import CubeTask


def run(library, teacher_path, output, worlds, steps):
    torch.manual_seed(49)
    device = "cuda:0"
    if not torch.cuda.is_available():
        raise RuntimeError("The physical preflight requires CUDA and MuJoCo Warp")
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, audit = load_cube1_reference(library, model)
    starts = shared_starts(library / "rsi_qualification.json", reference)
    physical = make_physical_env(model, reference, starts, num_envs=worlds, device=device)
    teacher, _ = load_teacher(teacher_path, reference, device)
    env = PhysicalReplayEnv(physical)
    task = CubeTask(physical, engine_env=env, teacher=teacher,
                    replay_factory=lambda capacity: CubeReplay(capacity, env))
    task.codec = HybridStateCodec(task.codec.geometry)
    explorer = StructuredExplorer(worlds, device)

    def explore(action, memory):
        issued = explorer(action, env.episode_id)
        env.behavior_id.copy_(explorer.behavior_id)
        return issued

    task.collection_action = explore
    config = make_learner_config(buffer_steps=steps, warmup_steps=steps, max_iterations=1, wm_only_iters=1,
                                 wm_hidden=(128, 128), wm_batch=32, wm_batches=1, pi_batch=32)
    engine = SuperMimicEngine(task, config, output)
    start = time.perf_counter()
    collection = engine.collect(steps)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    data = engine.buffer.data
    valid = data["valid"] & data["full_step"]
    if not valid.any() or (data["solver_overflow"] | data["numerical_failure"]).any():
        raise RuntimeError("Physical preflight produced solver/numerical failures")
    ids = valid.nonzero()
    start_state = data["x"][valid]
    end_state = data["x1"][valid]
    u = data["u"][valid]
    dynamics = task.dynamics(start_state, task.simulator_context[ids[:, 1]], data["aux"][valid])
    with torch.no_grad():
        errors = wrist_endpoint_errors(end_state, u, dynamics)
        sampled = engine.buffer.sample(64, 1, split="qualification")
        memory = task.decode_memory(sampled["m"][:, 0])
        x = sampled["x"][:, 0]
        rebuilt = task.context(x, memory, sampled["aux"][:, 0], task.simulator_context[sampled["env"]])
        predicted_command, _ = task.control_target(sampled["action"][:, 0], memory, None)
        obs_error = float((rebuilt - sampled["obs"][:, 0]).abs().max())
        command_error = float((predicted_command - sampled["c"][:, 0]).abs().max())
    if obs_error > .0003 or command_error > .00005:
        raise RuntimeError(f"Warp observation/command parity failed {obs_error:.4g}/{command_error:.4g}")
    parameters_before = tuple(param.detach().clone() for param in engine.wm.parameters())
    training_metrics = engine.fit_world_model()
    change = max(float((p.detach() - old).abs().max())
                 for p, old in zip(engine.wm.parameters(), parameters_before, strict=True))
    if not change > 0:
        raise RuntimeError("The real-transition WM update left its parameters unchanged")
    wrist = {key: dict(p95=float(value.flatten().quantile(.95)), maximum=float(value.max()))
             for key, value in errors.items()}
    tolerances = dict(position_m=.00025, rotation_rad=.0043633, linear_velocity_m_s=.05, angular_velocity_rad_s=.15)
    hybrid = all(wrist[key]["p95"] <= threshold for key, threshold in tolerances.items())
    receipt = dict(
        status="PASS",
        worlds=worlds,
        steps=steps,
        physical_transitions=engine.sim_steps,
        physical_solver_substeps=int(data["physical_substeps"].sum()),
        valid_intervals=int(valid.sum()),
        collection_seconds=duration,
        observation_max_abs=obs_error,
        command_max_abs=command_error,
        wrist_errors_si=wrist,
        hybrid_endpoint_tolerances_si=tolerances,
        hybrid_eligible=hybrid,
        wm_parameter_max_delta=change,
        wm_update={key: float(value) for key, value in training_metrics.items()},
        collection={key: float(value) for key, value in collection.items()},
        teacher_sha256=sha256(teacher_path.read_bytes()).hexdigest(),
        reference=audit,
        coverage=coverage_report(engine.buffer),
    )
    (output / "preflight.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in receipt.items()
                      if key not in ("coverage", "reference", "wm_update")}, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("library", "teacher", "output"):
        cli.add_argument(f"--{flag}", type=Path, required=True)
    cli.add_argument("--worlds", type=int, default=64)
    cli.add_argument("--steps", type=int, default=64)
    args = cli.parse_args()
    run(args.library, args.teacher, args.output, args.worlds, args.steps)
