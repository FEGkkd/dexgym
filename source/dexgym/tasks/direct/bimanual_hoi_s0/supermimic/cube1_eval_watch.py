"""Evaluate Cube1 milestone actors in a separate CPU process while training continues on the GPU."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import time

import torch

from .cube1_online import add_reference_arguments, open_cube1_scene
from .evaluate import write_json
from .online_observation import load_v1g_actor
from .online_training import hash_file
from .small_matmul import configure_small_matmul
from .v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from .v1g_evaluate import evaluate_native_actor


# Script arguments after host.sh that run the robustness suite; a launcher that patches the reference replaces it.
ROBUSTNESS_ENTRY = ["-m", "dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_robustness"]


def robustness(args, iteration, deploy=False):
    """Run the 59-case multi-start/perturbation suite on the same milestone actor."""
    target = args.run / "evaluations" / f"{iteration:05d}" / ("robustness_deploy" if deploy else "robustness")
    if (target / "robustness.json").exists():
        return
    command = ["bash", str(Path(__file__).resolve().parents[6] / "scripts/supermimic/host.sh"), *ROBUSTNESS_ENTRY,
               "--library", str(args.library), "--clip", args.clip, "--qualification", str(args.qualification),
               "--actor", str(args.run / f"checkpoint_{iteration:05d}.actor.pt"), "--output", str(target),
               "--workers", str(args.robustness_workers), "--start-stride", str(args.robustness_stride)]
    if args.window:
        command += ["--window", *map(str, args.window)]
    if deploy:
        command.append("--deploy")
    result = subprocess.run(command, capture_output=True, text=True)
    summary = [line for line in result.stdout.splitlines() if line.startswith(("multi_start", "perturb"))]
    print(json.dumps(dict(iteration=iteration, deploy=deploy, robustness=summary, returncode=result.returncode,
                          error=result.stderr[-1500:] if result.returncode else None)), flush=True)


def evaluate_one(run, iteration, scene):
    asset, model, reference, starts = scene
    actor_path = run / f"checkpoint_{iteration:05d}.actor.pt"
    target = run / "evaluations" / f"{iteration:05d}"
    if (target / "completed.json").exists():
        return
    actor, metadata = load_v1g_actor(actor_path)
    action = action_scales_for_saved_contract(metadata["physical_identity"]["action"])
    started = time.perf_counter()
    full = evaluate_native_actor(asset, model, reference, starts, actor, target,
                                 limit=reference.control_intervals, reward_config=REWARD_CONFIG,
                                 action_config=action)
    write_json(target / "completed.json", dict(
        iteration=iteration, checkpoint=actor_path.name, checkpoint_sha256=hash_file(actor_path),
        evaluated_by="cube1_eval_watch", seconds=time.perf_counter() - started, full=full))
    print(json.dumps(dict(iteration=iteration, held=full["observed_control_intervals"],
                          complete=full["complete"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_reference_arguments(parser)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--iterations", type=int, nargs="+", required=True)
    parser.add_argument("--robustness", action="store_true", help="Also run the multi-start/perturbation suite")
    parser.add_argument("--robustness-workers", type=int, default=8)
    parser.add_argument("--robustness-stride", type=int, default=25,
                        help="Reference frames between multi-start cases")
    parser.add_argument("--deploy", action="store_true",
                        help="Also run the suite with full sensing perturbations and fixed physics corners")
    parser.add_argument("--pid", type=int, help="Stop waiting once this training process has exited")
    args = parser.parse_args()
    torch.set_num_threads(1)
    scene = open_cube1_scene(args.library, args.clip, args.window, args.qualification)
    pending = sorted(args.iterations)
    while pending:
        iteration = pending[0]
        actor = args.run / f"checkpoint_{iteration:05d}.actor.pt"
        if actor.exists() and time.time() - actor.stat().st_mtime > 20:
            manifest = args.run / "manifest.json"
            if manifest.is_file():
                config = json.loads(manifest.read_text(encoding="utf-8"))
                performance = config.get("performance", config.get("identity", {}).get("performance", {}))
                configure_small_matmul(performance.get("wm_small_matmul", False))
            evaluate_one(args.run, iteration, scene)
            if args.robustness:
                robustness(args, iteration)
            if args.deploy:
                robustness(args, iteration, deploy=True)
            pending.pop(0)
            continue
        if args.pid is not None:
            try:
                Path(f"/proc/{args.pid}").stat()
            except FileNotFoundError:
                if not actor.exists():
                    print(json.dumps(dict(event="training_exited", missing=pending)), flush=True)
                    return
        time.sleep(30)


if __name__ == "__main__":
    main()
