"""Run the bounded Cube1 contact repair campaign with the shared SuperMimic engine."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from dexgym.algorithms.supermimic.dex_reference.engine import SuperMimicEngine
from dexgym.algorithms.supermimic.dex_reference.execution import WorldModelGradientGraph

from ..assets import load_object_asset
from ..assets.build_assets import SOURCE_XML, _assemble
from ..cube1_reward_ab import shared_starts
from ..physics.contract import SUBSTEPS
from ..reference.cube1 import load_cube1_reference
from .codec import HybridStateCodec
from .config import PPO6000_SHA256, R0_REWARD, load_teacher, make_learner_config, make_physical_env
from .contact_sampling import collect_contact_pairs, freeze_contact_manifest
from .evaluate import write_json
from .exploration import StructuredExplorer
from .replay import CubeReplay, PhysicalReplayEnv
from .task_adapter import CubeTask
from .train import LIBRARY, TEACHER, bind_outputs, file_hash, module_hash, restore


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def experiment(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def open_scene(args):
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, _ = load_cube1_reference(args.library, model)
    starts = shared_starts(args.library / "rsi_qualification.json", reference)
    return asset, model, reference, starts


def identity(task, asset, reference, learned_codec="hybrid"):
    physical = task.physical
    scene, meshes = _assemble(ground=False)
    return dict(
        reference_sha256=reference.sha256, teacher_sha256=PPO6000_SHA256,
        scene_sha256=sha256(scene.encode()).hexdigest(),
        mesh_sha256={name: sha256(value).hexdigest() for name, value in sorted(meshes.items())},
        hand_scene_sha256=file_hash(SOURCE_XML), cube_asset_metadata_sha256=file_hash(asset.metadata_path),
        num_envs=physical.num_envs, dynamics="cube1-v1e-issued-command-168d", learned_codec=learned_codec,
        physics_context=task.simulator_context[0].tolist(), control_substeps=SUBSTEPS,
        action=asdict(physical.config.action), termination=asdict(physical.config.termination),
        training_gravity=physical.config.gravity, physical_horizon=physical.config.horizon, replay_schema=1,
    )


def record_run(output, args, scene_identity, **fields):
    def encode(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value

    write_json(output / "campaign_manifest.json", {
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "clean_source": not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(),
        "scene_identity": scene_identity, "seed": args.seed, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)) if str(args.device).startswith("cuda") else None,
        "parameters": {k: encode(v) for k, v in vars(args).items() if not callable(v)}, **fields,
    })


def build_engine(args, *, with_replay):
    asset, model, reference, starts = open_scene(args)
    checkpoint = args.checkpoint
    metadata = read_json(checkpoint.with_suffix(".json"))
    if file_hash(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("WM bytes differ from the checkpoint receipt")
    resume = metadata["identity"]
    count = resume["num_envs"] if with_replay else args.num_envs
    physical = make_physical_env(model, reference, starts, num_envs=count, device=args.device, seed=args.seed)
    wrapped = PhysicalReplayEnv(physical)
    task = CubeTask(physical, engine_env=wrapped, teacher=load_teacher(args.teacher, reference, args.device)[0],
                    replay_factory=lambda capacity: CubeReplay(capacity, wrapped))
    task.codec = HybridStateCodec(task.codec.geometry)
    task.explorer = StructuredExplorer(count, args.device, seed=args.seed + 100)
    config = make_learner_config(
        seed=args.seed, wm_only_iters=0, wm_window=4, wm_batch=384, wm_batches=3,
        kinematic_loss_weight=getattr(args, "keypoint_weight", .35), horizon=4,
    )
    engine = SuperMimicEngine(task, config, args.output)
    teacher_digest = module_hash(engine.actor)
    learned = resume["learned_codec"]
    if learned != "hybrid":
        from .contact_geometry import CONTACT_GEOMETRY_MODE, enable_contact_geometry

        if not with_replay or learned != CONTACT_GEOMETRY_MODE:
            raise ValueError(f"Unknown or inadmissible contact repair codec {learned}")
        enable_contact_geometry(engine)
    actual = identity(task, asset, reference, learned_codec=learned)
    if dict(actual, num_envs=resume["num_envs"]) != resume or metadata["reward"] != asdict(R0_REWARD):
        raise ValueError("This campaign requires the original Cube1/R0 dynamics and controller")
    if with_replay:
        history = restore(engine, checkpoint, args.replay, actual, torch.device(args.device))
        if getattr(args, "execution_backend", "cuda_graph") == "cuda_graph":
            engine.wm_gradient_graph = WorldModelGradientGraph(engine)
    else:
        engine.load(checkpoint)
        if module_hash(engine.actor) != teacher_digest:
            raise ValueError("Contact collection expects the exact frozen PPO6000 Actor")
        history = None
    return engine, asset, reference, starts, actual, history


def collection(args):
    experiment(args.seed)
    if not args.smoke:
        if args.snapshot_receipt is None:
            raise ValueError("Contact collection requires the qualified same-world snapshot receipt")
        receipt = read_json(args.snapshot_receipt)
        if receipt["status"] != "PASS" or not receipt["cross_lane_qualified_for_fixture"]:
            raise ValueError("Formal cross-lane contact collection requires measured repeat qualification")
    # The acquisition path uses the exact migrated PPO actor independently of WM.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log = args.output.parent / f"{args.output.name}_runtime"
    if args.output.exists():
        raise FileExistsError(args.output)
    original_output = args.output
    args.output = log
    engine, asset, reference, starts, scene, _ = build_engine(args, with_replay=False)
    args.output = original_output
    model = asset.load_model()
    probes = make_physical_env(model, reference, starts, num_envs=args.num_envs,
                               device=args.device, seed=args.seed + 801)
    if not args.smoke:
        import mujoco

        compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, None, compiled)
        if (receipt["reference_sha256"], receipt["teacher_sha256"], receipt["compiled_scene_sha256"],
                receipt["backend"]) != (scene["reference_sha256"], scene["teacher_sha256"],
                                        sha256(compiled).hexdigest(), "cuda"):
            raise ValueError("Snapshot receipt belongs to a different physical fixture")
    exclusions = {}
    if args.historical_qualification is not None:
        exclusions = dict(excluded_anchor_frames=read_json(args.historical_qualification)["gradient"]["start_frames"],
                          exclusion_source=f"V1-E qualifier SHA256 {file_hash(args.historical_qualification)}")
    if not args.smoke and not exclusions:
        raise ValueError("Formal split registration must name the historical pulse anchors to exclude")
    manifest = freeze_contact_manifest(probes, args.contact_manifest, seed=args.seed, **exclusions)
    previous = read_json(args.previous_report) if args.previous_report else None
    _, report = collect_contact_pairs(engine, probes, manifest, split=args.split, output=args.output,
                                      teacher=engine.actor, budget=args.physical_budget,
                                      extension=previous is not None, previous_report=previous,
                                      episode_offset=previous["original_episode_end_offset"] if previous else 0,
                                      capture_contact_wrenches=args.contact_wrenches)
    record_run(args.output, args, scene, source_wm_sha256=file_hash(args.checkpoint),
               contact_manifest_sha256=file_hash(args.contact_manifest),
               attempted_controls=report["attempted_controls"], diagnostic_only=args.smoke,
               snapshot_receipt_sha256=file_hash(args.snapshot_receipt) if args.snapshot_receipt else None)
    print(json.dumps(report, ensure_ascii=False))


def contact_data(directories, manifest, device, split):
    from .contact_qualification import load_contact_cases

    for path in directories:
        campaign = read_json(path / "campaign_manifest.json")
        if campaign.get("diagnostic_only") is not False or not campaign.get("snapshot_receipt_sha256"):
            raise ValueError("Diagnostic physics is ineligible for formal model fitting or qualification")
    batches = [load_contact_cases(path, device, split=split, manifest=manifest) for path in directories]
    if len(batches) == 1:
        return batches[0]
    episodes = [set(batch["episode"].cpu().tolist()) for batch in batches]
    if sum(len(group) for group in episodes) != len(set.union(*episodes)):
        raise ValueError("Multiple contact collection inputs reuse the same original episode")
    return {name: (torch.cat([batch[name] for batch in batches]) if isinstance(values, torch.Tensor)
                   else {key: torch.cat([batch[name][key] for batch in batches]) for key in values}
                   if isinstance(values, dict) else values)
            for name, values in batches[0].items()}


def development_evaluation(engine, data, *, ordinary=True):
    from .contact_qualification import contact_gradients, contact_prediction
    from .qualification import prediction_report

    report = {"prediction": contact_prediction(engine, data), "gradient": contact_gradients(engine, data)}
    if ordinary:
        report["historical_replay"] = prediction_report(engine, split="development", batch=1024, seed=7301)
    return report


def development_rank(report):
    measures = report["prediction"]["horizons"]["4"]
    metrics = measures["predictors"]["world_model"]["all"]
    response = report["gradient"]["horizons"]["4"]["groups"]
    errors = [metrics[name]["p95"] / limit if metrics[name]["p95"] is not None else 100.
              for name, limit in measures["thresholds"].items()]
    fore = sum(max(value - 1., 0.) for value in errors)
    gradient_deficit = 0.
    for group in ("all", "left", "right"):
        for values in response[group].values():
            gradient_deficit += max(.80 - (values["direction_agreement"] or 0.), 0.)
            gradient_deficit += max(.70 - (values["cosine_median"] or 0.), 0.)
            gradient_deficit += max(24 - values["compared"], 0) / 24.
    return (measures["pass"] and report["gradient"]["horizons"]["4"]["pass"],
            -(fore + gradient_deficit / 6.), -sum(errors))


def fit(args):
    from .contact_fitting import fit_contact_variant
    from .contact_qualification import PROTOCOL

    args.output.mkdir(parents=True, exist_ok=False)
    experiment(args.seed)
    start = perf_counter()
    engine, _, _, _, scene, history = build_engine(args, with_replay=True)
    manifest = read_json(args.contact_manifest)
    if manifest["reference_sha256"] != scene["reference_sha256"]:
        raise ValueError("The physical split and loaded WM use different references")
    record_run(args.output, args, scene, history_only=history, gate=PROTOCOL,
               contact_manifest_sha256=file_hash(args.contact_manifest),
               source_wm_sha256=file_hash(args.checkpoint), historical_replay_sha256=file_hash(args.replay))
    engine.buffer.restrict_training_reference_ranges(manifest["splits"]["train"]["reference_ranges"])
    training = contact_data(args.train_data, manifest, engine.device, "train")
    development = contact_data([args.development_data], manifest, engine.device, "development")
    if not bool(training["solver_match"].all(-1).any()):
        raise RuntimeError("No exact matched dynamic contact-training start")
    actor = module_hash(engine.actor)
    assessments = {}
    base = development_evaluation(engine, development)
    write_json(args.output / "existing_development.json", base)
    assessments["existing"] = {"development": base, "checkpoint": str(args.checkpoint), "train_updates": 0}
    new_physics = sum(read_json(path / "collection_report.json")["attempted_controls"] for path in args.train_data)
    checkpoint_history = {"historical_training_transitions": history["initial_physical_transitions"]
                           + history.get("paired_physical_transitions", 0),
                           "new_training_physical_transitions": new_physics, "actor_updates": 0,
                           "critic_updates": 0, "imagined_transitions": 0}
    if args.contact_geometry:
        from .contact_geometry import CONTACT_GEOMETRY_MODE, enable_contact_geometry

        if scene["learned_codec"] != "hybrid":
            raise ValueError("The contact-geometry comparison must warm-start from the selected state-only model")
        enable_contact_geometry(engine)
        scene = dict(scene, learned_codec=CONTACT_GEOMETRY_MODE)
        variants = (("geometry_balanced", args.pair_weight),)
    else:
        variants = (("repaired_states", 0.), ("balanced_pairs", args.pair_weight))
    source = {"wm": deepcopy(engine.wm.state_dict()), "failure": deepcopy(engine.fail_head.state_dict()),
              "optimizer": {name: deepcopy(engine.optimizers[name].state_dict()) for name in ("wm", "fail_head")}}
    for name, weight in variants:
        root = args.output / name
        root.mkdir()
        engine.wm.load_state_dict(source["wm"])
        engine.fail_head.load_state_dict(source["failure"])
        for key, parameter in source["optimizer"].items():
            engine.optimizers[key].load_state_dict(deepcopy(parameter))
        if getattr(engine, "wm_gradient_graph", None) is not None:
            engine.wm_gradient_graph.reset()
        # Equal RNG and minibatch schedules for the ordinary Replay in both arms.
        experiment(args.seed + 9201)
        learning = fit_contact_variant(engine, training, updates=args.updates, pair_weight=weight, seed=args.seed)
        if module_hash(engine.actor) != actor:
            raise RuntimeError("The Actor changed during WM-only repair")
        if learning["ordinary_updates"] < 1:
            raise RuntimeError("Repair did not update the WM")
        evaluation = development_evaluation(engine, development)
        write_json(root / "development.json", evaluation)
        write_json(root / "world_model_training.json", learning)
        checkpoint = bind_outputs(root, "model_wm", engine, scene,
                                  {**history, **checkpoint_history, "repair_fit": learning})
        assessments[name] = {"development": evaluation, "checkpoint": str(checkpoint),
                             "train_updates": learning["ordinary_updates"] + learning["contact_updates"]}
    chosen = max(assessments, key=lambda name: development_rank(assessments[name]["development"]))
    checkpoint = assessments[chosen]["checkpoint"]
    result = {"selected": chosen, "checkpoint": checkpoint, "checkpoint_sha256": file_hash(checkpoint),
              "selection_uses": "development data only; independent data not loaded",
              "scores": {name: development_rank(value["development"]) for name, value in assessments.items()},
              "candidates": {name: {key: val for key, val in value.items() if key != "development"}
                             for name, value in assessments.items()},
              "elapsed_wall_seconds": perf_counter() - start, **checkpoint_history}
    write_json(args.output / "selection.json", result)
    print(json.dumps(result, ensure_ascii=False))


def qualify(args):
    from .contact_qualification import PROTOCOL, contact_gradients, contact_prediction
    from .qualification import prediction_report

    args.output.mkdir(parents=True, exist_ok=False)
    experiment(args.seed)
    start = perf_counter()
    selected = read_json(args.selection)
    if selected["checkpoint_sha256"] != file_hash(args.checkpoint):
        raise ValueError("Qualification must use the model selected on development data")
    engine, asset, reference, starts, scene, _ = build_engine(args, with_replay=True)
    manifest = read_json(args.contact_manifest)
    forecasts = prediction_report(engine, split="qualification", batch=1024, seed=7301,
                                  evidence_path=args.output / "historical_prediction.pt")
    raw = contact_data([args.qualification_data], manifest, engine.device, "qualification")
    prediction = contact_prediction(engine, raw, evidence=args.output / "contact_prediction_evidence.pt")
    gradient = contact_gradients(engine, raw, evidence=args.output / "contact_gradient_evidence.pt")
    write_json(args.output / "contact_prediction.json", prediction)
    write_json(args.output / "contact_gradient.json", gradient)
    write_json(args.output / "historical_prediction.json", forecasts)
    result = {"primary_horizon": 4, "prediction_pass": prediction["horizons"]["4"]["pass"],
              "action_gradient_pass": gradient["horizons"]["4"]["pass"],
              "arm_qualification": False, "reward_usefulness_pass": False, "actor_command_gradient_pass": False,
              "checkpoint_sha256": selected["checkpoint_sha256"], "formal_actor_training": False}
    # No optimizer is called by the usefulness test. It is a separate physical qualification.
    try:
        from .contact_usefulness import audit_contact_usefulness
    except ImportError:
        result["usefulness"] = "unavailable"
    else:
        probes = make_physical_env(asset.load_model(), reference, starts, num_envs=args.num_envs,
                                   device=args.device, seed=args.seed + 9202)
        usefulness = audit_contact_usefulness(engine, probes, args.qualification_data, manifest,
                                               output=args.output / "usefulness", seed=args.seed + 9401)
        result["usefulness"] = usefulness
        result["reward_usefulness_pass"] = bool(usefulness["reward_usefulness_pass"])
        result["actor_command_gradient_pass"] = bool(usefulness["actor_command_gradient_pass"])
    result["arm_qualification"] = all(result[name] for name in (
        "prediction_pass", "action_gradient_pass", "reward_usefulness_pass", "actor_command_gradient_pass"))
    result["formal_actor_training_authorized"] = result["arm_qualification"]
    result["seconds"] = perf_counter() - start
    record_run(args.output, args, scene, qualification_gate=PROTOCOL, source_wm_sha256=file_hash(args.checkpoint),
               contact_manifest_sha256=file_hash(args.contact_manifest))
    write_json(args.output / "qualification_gate.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "usefulness"}))


def policy(args):
    from .contact_policy import run_qualified_policy

    gate = read_json(args.gate)
    if not gate.get("formal_actor_training_authorized"):
        raise ValueError("A failed four-step independent gate cannot start formal policy updates")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    experiment(args.seed)
    engine, asset, reference, starts, scene, _ = build_engine(args, with_replay=True)
    record_run(args.output, args, scene, source_wm_sha256=file_hash(args.checkpoint),
               independent_qualification_sha256=file_hash(args.gate))
    run_qualified_policy(args, engine, asset, reference, starts, scene, gate)


def pulse_audit(args):
    from .contact_pulse_audit import audit_contact_pulses

    experiment(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = argparse.Namespace(**(vars(args) | {"output": args.output / "runtime"}))
    engine, asset, reference, starts, scene, _ = build_engine(runtime, with_replay=False)
    probes = make_physical_env(asset.load_model(), reference, starts, num_envs=args.num_envs,
                               device=args.device, seed=args.seed + 9602)
    result = audit_contact_pulses(engine, probes, args.development_data, read_json(args.contact_manifest),
                                  output=args.output / "pulse", seed=args.seed + 9603)
    record_run(args.output, args, scene, source_wm_sha256=file_hash(args.checkpoint),
               diagnostic_only=True, contact_manifest_sha256=file_hash(args.contact_manifest))
    print(json.dumps(result, ensure_ascii=False))


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--library", type=Path, default=LIBRARY)
    common.add_argument("--teacher", type=Path, default=TEACHER)
    common.add_argument("--checkpoint", required=True, type=Path)
    common.add_argument("--num-envs", type=int, default=64)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--seed", type=int, default=49)
    common.add_argument("--contact-manifest", type=Path, required=True)
    modes = parser.add_subparsers(required=True)
    sample = modes.add_parser("collect", parents=[common], help="collect a registered split with actual dynamics")
    sample.add_argument("--split", choices=("train", "development", "qualification"), required=True)
    sample.add_argument("--physical-budget", type=int, default=100_000)
    sample.add_argument("--previous-report", type=Path)
    sample.add_argument("--snapshot-receipt", type=Path)
    sample.add_argument("--historical-qualification", type=Path)
    sample.add_argument("--contact-wrenches", action="store_true")
    sample.add_argument("--smoke", action="store_true", help="use a separate manifest for non-training diagnostics")
    sample.set_defaults(run=collection)
    repair = modes.add_parser("fit", parents=[common], help="compare two repair objectives on development data")
    repair.add_argument("--replay", type=Path, required=True)
    repair.add_argument("--train-data", type=Path, required=True, nargs="+")
    repair.add_argument("--development-data", type=Path, required=True)
    repair.add_argument("--updates", type=int, default=240)
    repair.add_argument("--pair-weight", type=float, default=.30)
    repair.add_argument("--keypoint-weight", type=float, default=.35)
    repair.add_argument("--contact-geometry", action="store_true",
                        help="conditional ablation initialized from the selected state-only model")
    repair.add_argument("--execution-backend", choices=("eager", "cuda_graph"), default="cuda_graph")
    repair.set_defaults(run=fit)
    qualify_parser = modes.add_parser("qualify", parents=[common], help="test the selected model on independent data")
    qualify_parser.add_argument("--replay", type=Path, required=True)
    qualify_parser.add_argument("--selection", type=Path, required=True)
    qualify_parser.add_argument("--qualification-data", type=Path, required=True)
    qualify_parser.set_defaults(run=qualify)
    policy_parser = modes.add_parser("policy", parents=[common], help="train only after the full independent gate")
    policy_parser.add_argument("--replay", type=Path, required=True)
    policy_parser.add_argument("--gate", type=Path, required=True)
    policy_parser.add_argument("--development-data", type=Path, required=True)
    policy_parser.add_argument("--policy-stage", choices=("P0", "P1", "P2"), default="P0")
    policy_parser.add_argument("--p0-updates", type=int, default=16)
    policy_parser.add_argument("--critic-warmup-batches", type=int, default=128)
    policy_parser.add_argument("--policy-watchdog-worlds", type=int, default=32)
    policy_parser.add_argument("--policy-watchdog-interval", type=int, default=10)
    policy_parser.set_defaults(run=policy)
    pulses = modes.add_parser("pulse-audit", parents=[common], help="development-only physical amplitude and duration comparison")
    pulses.add_argument("--development-data", type=Path, required=True)
    pulses.set_defaults(run=pulse_audit)
    return parser


if __name__ == "__main__":
    args = parser().parse_args()
    args.run(args)
