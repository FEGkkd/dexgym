"""Train the V1-G Remote Controller policy from fresh online experience."""

import argparse
from collections import deque
from dataclasses import asdict, replace
from functools import partial
import json
import os
from pathlib import Path
import random
from uuid import uuid4

import numpy as np
import torch

from ..physics import SUBSTEPS
from .adaptive_reset import AdaptiveResetConfig, enable_full_reference
from .config import make_physical_env
from .online_dynamics import OnlineDynamics
from .online_engine import OnlineCubeEngine
from .online_observation import (
    V1G_ACTOR_ARCHITECTURE, V1G_ACTOR_LR, load_v1g_actor, module_digest, v1g_actor_metadata,
)
from .online_physical_checkpoint import restore_physical_checkpoint
from .online_replay import OnlineReplay
from ..perception import PERCEPTION_WIDTH
from .small_matmul import configure_small_matmul
from .online_training import (
    append_log, config, formal_schedule, get_rng, hash_file, json_metadata, load_checkpoint, metrics, pointers,
    repair_log, restore_rng, run_iterations, start_fresh, version, write_json,
)
from ..assets.object_assets import REMOTE_COLLISION_ENV, remote_collision_variant_of
from .remote_online import QUALIFICATION_PATH, REFERENCE_PATH, open_scene
from .v1g_contract import (
    ACTION_SCALES, ASSISTED_VARIANTS, E3D_ACTION_SCALES, EXPLORATION_ACTION_NOISE, R018_REWARD_CONFIG,
    WIDE_WRIST_ACTION_SCALES,
    REWARD_CONFIG, ROUND3_VARIANTS, STUDY_VARIANTS, TASK_VERSION,
    TERMINATION_CONFIG, action_scales_for_saved_contract, study_exploration,
)


_PERFORMANCE_OPTIONS = {
    "fused_contacts": True,
    "wm_mlp_bf16": False,
    "wm_small_matmul": False,
    "batched_wm_keypoints": False,
    "compiled_world_model": True,
    "async_evaluation": True,
    "tf32_matmul": False,
}


def _performance_options(args):
    options = _PERFORMANCE_OPTIONS.copy()
    if args.resume:
        manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
        saved = manifest["identity"].get("performance", {})
        options = {name: saved.get(name, False) for name in options}
    for name in options:
        explicit_option = getattr(args, name)
        if explicit_option is not None:
            options[name] = explicit_option
    return options


def run_identity(args, engine, asset, reference, sampler, run_id, performance):
    physical = engine.task.physical
    identity = dict(
        campaign="remote_controller_v1g_from_scratch_online", run_id=run_id, task_version=engine.task_version,
        actor_observation_dim=engine.actor.observation_dim, actor_architecture=V1G_ACTOR_ARCHITECTURE,
        reward=asdict(getattr(physical, "base_reward", physical.config.reward)),
        reset=asdict(sampler.config),
        collection_exploration=study_exploration(engine.study_variant),
        physical=dict(
            asset_id=asset.asset_id, scene_sha256=hash_file(asset.scene_path or asset.metadata_path),
            asset_manifest_sha256=hash_file(asset.manifest_path or asset.metadata_path),
            collision_geom_count=asset.collision_geom_count,
            reference_sha256=reference.sha256, qualification_sha256=hash_file(args.qualification),
            reference_control_intervals=reference.control_intervals, num_envs=physical.num_envs,
            training_gravity=physical.config.gravity, physical_horizon=physical.config.horizon,
            control_substeps=SUBSTEPS, physics_context=engine.task.simulator_context[0].tolist(),
            action=asdict(physical.config.action), termination=asdict(getattr(physical, "base_termination", physical.config.termination)),
        ),
        learner=engine.cfg.to_dict(), execution_backend=args.backend, evaluation_interval=args.evaluation_interval,
        training_smoke=args.smoke,
        fresh_initialization={"world_model": True, "actor": True, "critic": True,
                              "historical_replay": False, "teacher": None},
    )
    if getattr(physical, "contact_transfer", None) is not None:
        identity["cube1_contact_transfer"] = asdict(physical.contact_transfer)
    active_options = {name: enabled for name, enabled in performance.items() if enabled}
    if active_options:
        identity["performance"] = active_options
    if args.reset_object_noise is not None:
        identity["reset_object_noise"] = dict(zip(("max_position_mm", "max_rotation_deg", "probability"),
                                                  args.reset_object_noise))
    if getattr(args, "object_kicks", None) is not None:
        identity["object_kicks"] = dict(zip(("probability_per_control", "max_linear_m_s", "max_angular_rad_s"),
                                            args.object_kicks))
    if getattr(args, "static_starts", None) is not None:
        identity["static_starts"] = dict(probability_at_nonzero_frames=args.static_starts)
    from ..mdp import OBJECT_TWIST_ESTIMATE, START_HOLD

    if args.object == "cube1" and START_HOLD:
        identity["start_hold"] = dict(controls=START_HOLD)
    if args.object == "cube1" and OBJECT_TWIST_ESTIMATE:
        identity["object_twist_estimate"] = True
    if args.robustness_ramp is not None:
        from ..domain import DomainConfig
        from ..perception import PerceptionConfig

        identity["sim2real_robustness"] = dict(perception=PerceptionConfig().to_dict(), domain=DomainConfig().to_dict(),
                                               perception_ramp=list(args.robustness_ramp))
        if args.arm_ramp is not None:
            identity["sim2real_robustness"]["arm_ramp"] = list(args.arm_ramp)
    from ..mdp import OBSERVATION_GROUPS, TEACHER_OBS, WRIST_OBS

    if WRIST_OBS:
        identity["wrist_observation"] = dict(groups=[list(group) for group in OBSERVATION_GROUPS])
    if TEACHER_OBS:
        # Privileged Teacher: full layout with surface distances, the signed rate command and the randomization
        # factors; the world model reads neither of the last two (context columns and reference index).
        identity["teacher_observation"] = dict(groups=[list(group) for group in OBSERVATION_GROUPS],
                                               object_ground_truth=True)
    ends = getattr(reference, "segment_end", None)
    if ends is not None:
        stops = np.flatnonzero(np.diff(np.asarray(ends))) + 1
        identity["command_pool"] = dict(segments=len(stops) + 1, frames=reference.num_states,
                                        segment_starts=[0, *stops.tolist()])
    from ..reference.cube1 import time_stretch

    if args.object == "cube1" and time_stretch() != 1.:
        identity["cube1_time_stretch"] = time_stretch()
    if args.abd_penalty is not None:
        identity["abd_penalty"] = args.abd_penalty
    from ..mdp import CAMERA_OBS
    from ..perception import _abd_limits

    if args.object == "cube1" and CAMERA_OBS:
        identity["camera_observation"] = True
    if args.object == "cube1" and _abd_limits() is not None:
        identity["abd_limits"] = list(_abd_limits())
    if args.inhand_smoothness is not None:
        identity["inhand_smoothness"] = dict(zip(("weight", "sigma_angular_rad_s"), args.inhand_smoothness))
    if args.object_smoothness is not None:
        identity["object_smoothness"] = dict(zip(("weight", "sigma_angular_rad_s", "sigma_linear_m_s"),
                                                 args.object_smoothness))
    if args.reset_focus is not None:
        identity["reset_focus"] = dict(zip(("first_frame", "last_frame", "probability"), args.reset_focus))
        if SECOND_WINDOW is not None:
            identity["reset_focus"]["second_window"] = SECOND_WINDOW
    if args.reset_focus_source is not None:
        first, last, probability = args.reset_focus_source
        identity["reset_focus_source"] = dict(first_sample=first, last_sample=last, probability=probability,
                                              qualified_starts=int(len(engine.task.physical.reset_focus[0])))
    if args.penetration_penalty is not None:
        identity["penetration_penalty"] = dict(zip(("at_3mm", "at_5mm"), args.penetration_penalty))
    if args.contact_boost is not None:
        identity["contact_boost"] = dict(zip(("first_frame", "last_frame", "hand", "weight"), args.contact_boost))
    if args.smoothness_scale is not None:
        identity["smoothness_scale"] = args.smoothness_scale
    if args.actor_lr_scale is not None:
        identity["actor_lr_scale"] = args.actor_lr_scale
    if args.training_rotation_termination_deg is not None:
        identity["training_rotation_termination_deg"] = args.training_rotation_termination_deg
    if args.rotation_recovery is not None:
        identity["rotation_recovery"] = dict(zip(("weight", "sigma_deg"), args.rotation_recovery))
    if args.position_precision is not None:
        identity["position_precision"] = dict(zip(("weight", "sigma_mm"), args.position_precision))
    if args.rotation_precision is not None:
        identity["rotation_precision"] = dict(zip(("weight", "sigma_deg"), args.rotation_precision))
    if args.finger_contact_weight is not None:
        identity["finger_contact"] = engine.task.physical.finger_contact.config.to_dict()
    if engine.task.physical.hand_engagement is not None:
        identity["hand_engagement"] = engine.task.physical.hand_engagement.config.to_dict()
    if engine.task.physical.table_support is not None:
        identity["table_support_resets"] = True
    if os.environ.get("DEXGYM_WM_ONLY_UNTIL"):
        identity["wm_only_until"] = int(os.environ["DEXGYM_WM_ONLY_UNTIL"])
    if os.environ.get("DEXGYM_EPISODE_CAP"):
        identity["episode_cap"] = os.environ["DEXGYM_EPISODE_CAP"]
    if args.object == "cube1":
        identity["cube1_reference"] = dict(library=str(args.library), clip=args.clip, window=args.window,
                                           recording=reference.recording)
    if args.object == "cube1":
        from ..assets.build_assets import RESPONSE_SHA, response_profile

        if response_profile() != "legacy":
            identity["physical"]["cube1_response"] = dict(profile=response_profile(), sha256=RESPONSE_SHA)
    if engine.buffer.gravity_ramp is not None:
        identity["gravity_curriculum"] = asdict(engine.buffer.gravity_ramp)
    if args.study_floor is not None:
        identity["zero_residual_floor_sha256"] = hash_file(args.study_floor)
        identity["study_variant"] = engine.study_variant
    if args.round3_mask is not None:
        identity["round3"] = dict(audit_mask_sha256=hash_file(args.round3_mask),
                                 evaluation_floor_sha256=hash_file(args.round3_floor),
                                 rotation_degrees=150, rotation_persistence=20, recovery_tail=20)
        curriculum = engine.task.physical.orientation_relaxation.curriculum
        if curriculum is not None:
            del identity["round3"]["rotation_degrees"], identity["round3"]["rotation_persistence"]
            identity["round3"]["orientation_curriculum"] = asdict(curriculum)
        if args.round3_long:
            identity["round3"]["mode"] = "long"
            identity["round3"]["qualified_pilot_sha256"] = hash_file(args.round3_qualified_pilot)
        if args.study_variant != "e3a":
            identity["round3"]["guidance"] = dict(weight=.1, distance_scale_m=.005, angular_velocity_weight=.2)
        if args.study_variant in ASSISTED_VARIANTS:
            from ..round3_assistance import CONFIG

            identity["round3"]["assistance"] = CONFIG.copy()
    identity["task_fingerprint"] = v1g_actor_metadata(identity, 0)["task_fingerprint"]
    return identity


def source_sample_starts(reference, starts, first, last):
    """Qualified starts whose clocked source sample lies in [first, last].

    A clocked Cube1 reference records the signed incoming rate per frame (zero at each sequence start, every sequence
    starts at source sample 0), so the phase is the running sum of the rate within each sequence.
    """
    rate = getattr(reference, "command_rate", None)
    if rate is None:
        raise ValueError("A source-sample reset focus needs a clocked reference with command rates")
    rate = np.asarray(rate, dtype=np.float64)
    ends = getattr(reference, "segment_end", None)
    ends = np.full(len(rate), len(rate) - 1) if ends is None else np.asarray(ends)
    phase = np.empty_like(rate)
    first_frames = np.r_[0, np.flatnonzero(np.diff(ends)) + 1]
    for a, b in zip(first_frames, np.r_[first_frames[1:], len(rate)]):
        phase[a:b] = np.cumsum(rate[a:b])
    frames = starts.cpu().numpy() if isinstance(starts, torch.Tensor) else np.asarray(starts)
    chosen = frames[(phase[frames] >= first - 1e-9) & (phase[frames] <= last + 1e-9)]
    return torch.as_tensor(chosen, dtype=torch.long, device=starts.device if isinstance(starts, torch.Tensor) else None)


# DEXGYM_RESET_FOCUS_2="FIRST,LAST,PROB": a second window of practice starts beside --reset-focus.  PROB of all resets go there, the first window keeps its own share.
SECOND_WINDOW = [float(x) for x in os.environ["DEXGYM_RESET_FOCUS_2"].split(",")] if os.environ.get("DEXGYM_RESET_FOCUS_2") else None


def _with_second_window(starts, focus, probability, window=None):
    """(start frames, probability) for the environment: one table drawn from uniformly, in which each window has as many rows as its share of the resets."""
    window = SECOND_WINDOW if window is None else window
    if window is None:
        return focus, probability
    first, last, more = window
    other = starts[(starts >= first) & (starts <= last)]
    if not len(other) or not 0. < more < 1. - probability + 1e-9:
        raise ValueError("DEXGYM_RESET_FOCUS_2 needs qualified starts and a share that leaves room beside --reset-focus")
    rows = 100_000
    kept = round(rows * probability / (probability + more))
    row = torch.arange(rows, device=starts.device)
    return torch.cat((focus[row[:kept] % len(focus)], other[row[:rows - kept] % len(other)])), probability + more


def _run_settings(args, ledger):
    manifest = args.output / "manifest.json"
    if args.resume:
        if not manifest.is_file():
            raise FileNotFoundError("V1-G exact resume requires the original output and run manifest")
        identity = json.loads(manifest.read_text(encoding="utf-8")).get("identity", {})
        if identity.get("campaign") != "remote_controller_v1g_from_scratch_online" or not identity.get("run_id"):
            raise ValueError("V1-G exact resume requires its own from-scratch run manifest")
        return identity["run_id"], action_scales_for_saved_contract(identity["physical"]["action"])
    if any(path.exists() for path in (manifest, pointers(args.output), ledger)):
        raise FileExistsError("Choose a fresh V1-G output directory or resume the original run")
    if os.environ.get("DEXGYM_WIDE_WRIST") == "1":
        if args.warm_start is not None or args.study_variant == "e3d":
            raise ValueError("DEXGYM_WIDE_WRIST needs a from-scratch run with the standard action range")
        return uuid4().hex, WIDE_WRIST_ACTION_SCALES
    return uuid4().hex, E3D_ACTION_SCALES if args.study_variant == "e3d" else ACTION_SCALES


# Cube1 identity keys that change training only (reward, resets, termination, step size), never observations.
CUBE1_TRAINING_ONLY = ("finger_contact", "reset_object_noise", "rotation_recovery", "position_precision", "rotation_precision",
                       "training_rotation_termination_deg", "actor_lr_scale", "smoothness_scale",
                       "reset_focus", "contact_boost", "object_smoothness", "inhand_smoothness", "abd_penalty",
                       "reset_focus_source", "penetration_penalty", "object_kicks", "static_starts", "start_hold")


def _extend_cube1_budget(args, engine, identity):
    """Resume a Cube1 run with a larger iteration budget; everything else must match the saved run."""
    saved = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))["identity"]
    revisable = ("max_iterations", "wm_batches", "wm_batch")
    training_only = CUBE1_TRAINING_ONLY
    preceding = {key: value for key, value in identity.items() if key not in training_only}
    preceding.update({key: saved[key] for key in training_only if key in saved})
    if args.object == "cube1":
        # Execution options change kernels and rounding only.
        preceding["performance"] = saved.get("performance")
        if preceding["performance"] is None:
            preceding.pop("performance")
    # The action filter is a deployment-facing contract revision recorded in the new identity and actor metadata.
    preceding["physical"] = dict(identity["physical"], action=saved["physical"]["action"])
    # The reset mixture changes which starts are drawn, not the simulator or the observations.
    preceding["reset"] = saved["reset"]
    if "cube1_reference" in saved:
        # The library folder may move; the clip itself is pinned by reference_sha256 and the scene hashes.
        preceding["cube1_reference"] = dict(identity["cube1_reference"], library=saved["cube1_reference"]["library"])
    preceding = dict(preceding, evaluation_interval=saved["evaluation_interval"],
                     learner=dict(identity["learner"], **{key: saved["learner"][key] for key in revisable}))
    preceding["task_fingerprint"] = v1g_actor_metadata(preceding, 0)["task_fingerprint"]
    if json.loads(json.dumps(preceding, default=json_metadata)) != saved:
        raise ValueError("A Cube1 continuation may change only the iteration budget, evaluation interval, "
                         "world-model updates and batch size, and the finger-contact bonus")
    payload, replay = load_checkpoint(args.output, args.resume, preceding, engine.device, exact_run=True)
    if payload["engine"]["config"] != preceding["learner"]:
        raise ValueError("The saved learner differs from its run manifest")
    # Change identity metadata only. Modules, optimizers, replay and the simulator restore as saved.
    payload["engine"]["config"] = identity["learner"]
    revision = dict(kind="cube1_budget_extension", boundary_iteration=payload["engine"]["iteration"],
                    old_max_iterations=saved["learner"]["max_iterations"],
                    new_max_iterations=identity["learner"]["max_iterations"],
                    old_evaluation_interval=saved["evaluation_interval"],
                    old_world_model=dict(updates_per_iteration=saved["learner"]["wm_batches"],
                                         batch=saved["learner"]["wm_batch"]),
                    new_world_model=dict(updates_per_iteration=identity["learner"]["wm_batches"],
                                         batch=identity["learner"]["wm_batch"]),
                    new_evaluation_interval=identity["evaluation_interval"],
                    external_evaluation=bool(args.external_evaluation),
                    old_finger_contact=saved.get("finger_contact"), new_finger_contact=identity.get("finger_contact"),
                    old_action=saved["physical"]["action"], new_action=identity["physical"]["action"],
                    old_library=saved.get("cube1_reference", {}).get("library"),
                    new_library=identity.get("cube1_reference", {}).get("library"),
                    old_reset=saved["reset"], new_reset=identity["reset"],
                    old_reset_focus=saved.get("reset_focus"), new_reset_focus=identity.get("reset_focus"),
                    old_contact_boost=saved.get("contact_boost"), new_contact_boost=identity.get("contact_boost"),
                    old_smoothness_scale=saved.get("smoothness_scale"), new_smoothness_scale=identity.get("smoothness_scale"),
                    old_actor_lr_scale=saved.get("actor_lr_scale"), new_actor_lr_scale=identity.get("actor_lr_scale"),
                    old_training_rotation_termination_deg=saved.get("training_rotation_termination_deg"),
                    new_training_rotation_termination_deg=identity.get("training_rotation_termination_deg"),
                    old_rotation_recovery=saved.get("rotation_recovery"),
                    new_rotation_recovery=identity.get("rotation_recovery"),
                    old_reset_object_noise=saved.get("reset_object_noise"),
                    new_reset_object_noise=identity.get("reset_object_noise"),
                    previous_task_fingerprint=saved["task_fingerprint"],
                    active_task_fingerprint=identity["task_fingerprint"])
    return payload, replay, revision


def _resume_checkpoint(args, engine, identity):
    if args.object == "cube1":
        saved = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))["identity"]
        if (any(saved["learner"][key] != identity["learner"][key] for key in ("max_iterations", "wm_batches", "wm_batch"))
                or any(saved.get(key) != identity.get(key) for key in CUBE1_TRAINING_ONLY)
                or saved.get("cube1_reference") != identity.get("cube1_reference")
                or saved["physical"]["action"] != identity["physical"]["action"]
                or saved.get("performance") != identity.get("performance")
                or saved["reset"] != identity["reset"]):
            return _extend_cube1_budget(args, engine, identity)
    source_manifest = args.output / "reward_revision_source_manifest.json"
    use_revision = args.wrist_r018 and args.resume == "latest" and source_manifest.is_file()
    if use_revision:
        pointer = json.loads(pointers(args.output).read_text(encoding="utf-8"))
        use_revision = pointer["iteration"] == 6000
    if not use_revision:
        payload, replay = load_checkpoint(args.output, args.resume, identity, engine.device, exact_run=True)
        return payload, replay, None

    if identity["reward"] != asdict(R018_REWARD_CONFIG) or identity["learner"]["max_iterations"] != 10000:
        raise ValueError("The wrist reward revision requires weight .018 and 10,000 iterations")
    preceding = dict(identity)
    preceding["reward"] = asdict(REWARD_CONFIG)
    preceding["learner"] = dict(identity["learner"], max_iterations=6000)
    preceding["task_fingerprint"] = v1g_actor_metadata(preceding, 0)["task_fingerprint"]
    archived = json.loads(source_manifest.read_text(encoding="utf-8"))["identity"]
    if archived != json.loads(json.dumps(preceding, default=json_metadata)):
        raise ValueError("The wrist revision can only change its static reward weight and iteration budget")
    old_evaluation = args.output / "evaluations" / "06000" / "completed.json"
    if json.loads(old_evaluation.read_text(encoding="utf-8"))["checkpoint_sha256"] != pointer["sha256"]:
        raise ValueError("The original assessment belongs to a different source checkpoint")

    payload, replay = load_checkpoint(args.output, "latest", preceding, engine.device, exact_run=True)
    saved_engine = payload["engine"]
    saved_config = payload["physical"]["identity"]["config"]
    active_config = asdict(engine.task.physical.config)
    if (saved_engine["iteration"] != 6000 or saved_engine["config"] != preceding["learner"]
            or saved_config["reward"] != preceding["reward"]
            or dict(saved_config, reward=identity["reward"]) != active_config):
        raise ValueError("The 6,000-iteration learner and simulator must match their source manifest")
    # Change identity metadata only. Modules, optimizers, Replay and the simulator restore as saved.
    saved_engine["config"] = identity["learner"]
    payload["physical"]["identity"]["config"] = active_config
    old_watchdog_rows = len(payload["watchdog"])
    payload["watchdog"] = []
    revision = dict(
        boundary_iteration=6000, first_iteration=6001, target_iteration=10000,
        changed_reward_field="wrist_residual_weight", old_weight=REWARD_CONFIG.wrist_residual_weight,
        new_weight=R018_REWARD_CONFIG.wrist_residual_weight,
        source_checkpoint_sha256=pointer["sha256"], source_replay_sha256=pointer["replay"]["sha256"],
        previous_task_fingerprint=preceding["task_fingerprint"],
        active_task_fingerprint=identity["task_fingerprint"],
        replay_reward_usage="historical diagnostics; critic uses current physical collection and imagination",
        restarted_watchdog_statistics=old_watchdog_rows, active_watchdog_hold=payload.get("watchdog_hold"),
    )
    return payload, replay, revision


def _record_revision(output, engine, identity, milestones, revision):
    path = output / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    write_json(output / ("cube1_budget_extension.json" if revision.get("kind") == "cube1_budget_extension"
                         else "wrist_reward_revision.json"), revision)
    write_json(path, manifest | dict(
        identity=identity, config=asdict(engine.task.physical.config),
        runtime=version(), planned_formal_evaluations=milestones, reward_revision=revision,
    ))
    print(json.dumps(dict(event=revision.get("kind", "wrist_reward_revision"), **revision)), flush=True)


def _evaluate(model, args, engine, asset, reference, starts, checkpoint, row):
    from .v1g_evaluate import evaluate_native_actor

    target = args.output / "evaluations" / f"{engine.iteration:05d}"
    target.mkdir(parents=True, exist_ok=True)
    if (target / "completed.json").exists():
        return
    rng = get_rng()
    try:
        actor, metadata = load_v1g_actor(checkpoint.with_suffix(".actor.pt"))
        full = evaluate_native_actor(asset, model, reference, starts, actor, target,
                                     limit=min(reference.control_intervals, 1232),
                                     reward_config=engine.task.reward_config,
                                     action_config=engine.task.physical.config.action)
    finally:
        restore_rng(rng)
    write_json(target / "training_metrics.json", row)
    write_json(target / "task_config.json", asdict(engine.task.physical.config))
    write_json(target / "completed.json", dict(
        iteration=engine.iteration, checkpoint=checkpoint.name, checkpoint_sha256=hash_file(checkpoint),
        task_version=TASK_VERSION, task_fingerprint=metadata["task_fingerprint"], full=full,
    ))


def _repair_boundary(engine):
    return dict(iteration=engine.iteration, wm_updates=engine.wm_updates,
                actor_updates=engine.policy_updates, critic_updates=engine.critic_updates,
                physical_transitions=engine.sim_steps, solver_substeps=int(engine.solver_substeps),
                module_digests={name: module_digest(engine.modules()[name].state_dict())
                                for name in ("actor", "critic", "wm")})


def _write_repair_proof(output, before, engine):
    after = _repair_boundary(engine)
    stable = all(before["module_digests"][name] == after["module_digests"][name]
                 for name in ("actor", "critic"))
    stable &= all(before[key] == after[key] for key in ("actor_updates", "critic_updates"))
    trained = after["wm_updates"] > before["wm_updates"] and (
        after["module_digests"]["wm"] != before["module_digests"]["wm"])
    root = output / "repair_proofs"
    root.mkdir(exist_ok=True)
    write_json(root / f"{before['iteration']:05d}_{after['iteration']:05d}.json",
               dict(status="VERIFIED" if stable and trained else "FAIL",
                    before=before, after=after, actor_and_critic_unchanged=stable, world_model_changed=trained))
    if not stable or not trained:
        raise RuntimeError("WM-only repair did not preserve the policy and update the world model")


def _warm_start(args, engine, identity, milestones, performance_metadata):
    """Continue a Cube1 learner whose replay was not kept: full learner state, freshly collected replay."""
    from time import perf_counter

    payload = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    payload["physical"]["reset"]["config"] = asdict(engine.env.physical_env.reset_sampler.config)
    from .online_observation import widen_for_camera

    widened = widen_for_camera(payload["engine"]["modules"], payload["engine"]["optimizers"])
    if widened:
        print(json.dumps({"event": "camera_observation_migration"}), flush=True)
    from .online_observation import widen_for_preview

    previewed = widen_for_preview(payload["engine"]["modules"], payload["engine"]["optimizers"])
    if previewed:
        print(json.dumps({"event": "goal_preview_migration"}), flush=True)
    from .online_dynamics import widen_for_hand_context

    if widen_for_hand_context(payload["engine"]["modules"], payload["engine"]["optimizers"]):
        print(json.dumps({"event": "hand_context_migration"}), flush=True)
    from ..mdp import GT_OBS

    saved_perception = (payload["identity"].get("sim2real_robustness") or {}).get("perception") or {}
    to_ground_truth = GT_OBS and not saved_perception.get("ground_truth_observation", False)
    from ..mdp import OBJECT_TWIST_ESTIMATE

    # Ground truth -> sensed observations: the same columns, now through the perception model (object velocity as
    # its filtered estimate). A fresh replay is collected under the new sensing.
    from_ground_truth = saved_perception.get("ground_truth_observation", False) and not GT_OBS
    if from_ground_truth and not OBJECT_TWIST_ESTIMATE:
        raise ValueError("A ground-truth learner moves to sensed observations only with DEXGYM_OBJECT_TWIST_ESTIMATE=1")
    if from_ground_truth:
        print(json.dumps({"event": "sensed_observation_migration"}), flush=True)
    if to_ground_truth:
        from .online_observation import enable_true_object_twist

        enable_true_object_twist(payload["engine"]["modules"], payload["engine"]["optimizers"])
        print(json.dumps({"event": "ground_truth_observation_migration"}), flush=True)
    saved_sensing = payload["physical"]["fields"].get("perception.state")
    from ..perception import PERCEPTION_WIDTH

    sensing_changed = saved_sensing is not None and saved_sensing.shape[-1] != PERCEPTION_WIDTH
    from ..mdp import WRIST_OBS

    if WRIST_OBS:
        # Other noise or delay settings show the saved simulator states differently: start from fresh resets instead.
        plain = lambda config: json.loads(json.dumps(config))
        now = identity.get("sim2real_robustness", {}).get("perception") or {}
        sensing_changed = sensing_changed or plain(saved_perception) != plain(now)
    old_response = payload["identity"]["physical"].get("cube1_response")
    response_changed = old_response != identity["physical"].get("cube1_response")
    transfer_changed = payload["identity"].get("cube1_contact_transfer") != identity.get("cube1_contact_transfer")
    learner_only = (widened or previewed or to_ground_truth or from_ground_truth or sensing_changed or response_changed or transfer_changed
                    or payload["physical"]["identity"]["reference_sha256"]
                    != engine.env.physical_env.reference.sha256
                    or os.environ.get("DEXGYM_FRESH_RESETS") == "1")
    if learner_only:
        # A changed response, reference or sensing layout: keep the learner, start the simulator from fresh resets.
        env = engine.env
        payload["engine"].update(obs=engine.obs.cpu(), episode=env._episode.cpu(), auto_reset=env._auto_reset.cpu(),
                                 behavior=env.behavior_id.cpu(), common_step=env.common_step_counter,
                                 real_critic_batch=None)
        restored_observation = engine.obs.clone()
    else:
        restored_observation = restore_physical_checkpoint(engine.env, payload["physical"])
    for group in payload["engine"]["optimizers"]["actor"]["param_groups"]:
        group["lr"] = V1G_ACTOR_LR
    current = engine.cfg.to_dict()
    changed = {key for key in current if payload["engine"]["config"].get(key) != current[key]}
    # Batch, updates, imagination length and replay depth change no weights; the replay is collected afresh.
    if not changed <= {"max_iterations", "wm_batch", "wm_batches", "horizon", "buffer_steps"}:
        raise ValueError(f"A warm start may change only the budget, batch, horizon and replay depth, not {sorted(changed)}")
    payload["engine"]["config"] = current
    engine.load_state_dict(payload["engine"])
    if args.actor_lr_scale is not None:
        for optimizer in engine.optimizers_for("actor"):
            for group in optimizer.param_groups:
                group["lr"] = V1G_ACTOR_LR * args.actor_lr_scale
    print(json.dumps(dict(event="warm_start_rates", **{name: [float(g["lr"]) for opt in engine.optimizers_for(name) for g in opt.param_groups]
                                                       for name in ("actor", "critic", "wm")})), flush=True)
    if not torch.equal(restored_observation, engine.obs):
        from ..mdp import START_HOLD

        if not START_HOLD:
            raise RuntimeError("Restored learner and simulator observations differ")
        engine.obs.copy_(restored_observation)  # warm start into a start hold: the simulator's held goals win
    restore_rng(payload["rng"])
    source = dict(checkpoint=str(args.warm_start.resolve()), sha256=hash_file(args.warm_start),
                  iteration=engine.iteration, replay="fresh, collected by the restored actor",
                  simulator="fresh resets" if learner_only else "restored", camera_migration=widened,
                  ground_truth_migration=to_ground_truth)
    if response_changed:
        source["previous_cube1_response"] = old_response or "legacy"
    write_json(args.output / "manifest.json", dict(identity=identity, runtime=version(),
                                                   planned_formal_evaluations=milestones,
                                                   task_version=engine.task_version, warm_start=source,
                                                   **performance_metadata))
    before = perf_counter()
    refill = metrics(engine.collect(engine.cfg.warmup_steps))
    prefill = dict(payload["prefill"], warm_start=dict(source, refill=refill, wall_seconds=perf_counter() - before))
    write_json(args.output / "prefill.json", prefill)
    print(json.dumps({"event": "warm_start_refill_complete", "iteration": engine.iteration}), flush=True)
    return prefill, payload["totals"]


def _start_transfer(jitter):
    from ..contact_transfer import ContactTransfer

    if jitter is None:
        return ContactTransfer()
    mm, deg, p = jitter
    if not (0 <= mm <= 10 and 0 <= deg <= 10 and 0 <= p <= 1):
        raise ValueError("Invalid Cube1 frame-zero jitter (mm, degrees, probability)")
    return ContactTransfer(start_translation_m=mm / 1000., start_rotation_deg=deg,
                           start_noise_probability=p)


def _cube1_branch_contract(saved, identity, *, lr_only):
    """Rebuild the original typed identity, allowing exactly one treatment and a new budget."""
    prior = dict(identity, run_id=saved["run_id"],
                 learner=dict(identity["learner"], max_iterations=saved["learner"]["max_iterations"]))
    if lr_only:
        old, new = saved.get("actor_lr_scale", 1.), identity.get("actor_lr_scale", 1.)
        if not np.isfinite(new) or new <= 0. or old == new:
            raise ValueError("The actor step multiplier must be positive, finite and different")
        prior.pop("actor_lr_scale", None)
        if "actor_lr_scale" in saved:
            prior["actor_lr_scale"] = old
        return prior, dict(actor_lr_scale=old), dict(actor_lr_scale=new)
    old, active = saved["cube1_contact_transfer"], identity["cube1_contact_transfer"]
    fields = ("start_translation_m", "start_rotation_deg", "start_noise_probability")
    if old == active or dict(old, **{k: active[k] for k in fields}) != active:
        raise ValueError("Only frame-zero object-pose jitter may differ")
    prior["cube1_contact_transfer"] = old
    return prior, {k: old[k] for k in fields}, {k: active[k] for k in fields}


def _start_cube1_branch(args, engine, identity, milestones, runtime_metadata):
    """Keep replay, RNG, optimizer state and simulator from the selected parent checkpoint."""
    lr_only = getattr(args, "cube1_lr_from", None) is not None
    src = (args.cube1_lr_from if lr_only else args.cube1_start_from).resolve()
    manifest = json.loads((src.parent / "manifest.json").read_text(encoding="utf-8"))
    saved = manifest["identity"]
    prior, previous, active = _cube1_branch_contract(saved, identity, lr_only=lr_only)
    prior["task_fingerprint"] = v1g_actor_metadata(prior, 0)["task_fingerprint"]
    if json.loads(json.dumps(prior, default=json_metadata)) != saved:
        raise ValueError("The branch changed an unrequested setting")
    payload, replay = load_checkpoint(src.parent, src, prior, engine.device, exact_run=True)
    it = payload["engine"]["iteration"]
    if src.name != f"checkpoint_{it:05d}.pt" or it >= engine.cfg.max_iterations:
        raise ValueError("Choose a formal checkpoint earlier than the requested budget")
    if payload["engine"]["config"] != prior["learner"] or payload["reward_config"] != asdict(engine.task.reward_config):
        raise ValueError("Learner or reward mismatch")
    payload["engine"]["config"] = identity["learner"]
    branch = dict(source=str(src), sha256=hash_file(src), iteration=it, source_run=saved["run_id"],
                  replay=payload["replay"], replay_size=replay.size,
                  previous=previous, active=active)
    kind = "actor_lr_branch" if lr_only else "pose_branch"
    write_json(args.output / "manifest.json", dict(
        identity=identity, config=asdict(engine.task.physical.config), **{kind: branch},
        runtime=version(), planned_formal_evaluations=milestones, task_version=engine.task_version,
        control_hz=50, physics_hz=500, **runtime_metadata))
    print(json.dumps(dict(event="cube1_" + kind, **branch)), flush=True)
    return payload, replay, None


def train(args):
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = args.output / "training_metrics.jsonl"
    run_id, action_config = _run_settings(args, ledger)
    performance = _performance_options(args)
    if performance["wm_small_matmul"] and args.object != "cube1":
        raise ValueError("The small-matrix WM path is qualified only for Cube1")
    configure_small_matmul(performance["wm_small_matmul"])
    # The WM update backend can change across exact resumes with the same learner and replay.
    performance_metadata = ({"performance": dict(performance, wm_cuda_graph=args.wm_cuda_graph)}
                            if args.object == "cube1" else {})
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high" if performance["tf32_matmul"] else "highest")

    device = torch.device("cuda:0")
    cfg = replace(config(args.smoke, args.seed, iterations=args.iterations),
                  actor_lr=V1G_ACTOR_LR, action_noise=EXPLORATION_ACTION_NOISE,
                  failure_head=TERMINATION_CONFIG.terminate_on_penetration)
    if args.study_variant != "e1":
        cfg = replace(cfg, horizon=8, actor_bootstrap_weight=.3)
    if args.wm_updates is not None:
        cfg = replace(cfg, wm_batches=args.wm_updates)
    if args.wm_batch is not None:
        cfg = replace(cfg, wm_batch=args.wm_batch)
    if args.horizon is not None:
        cfg = replace(cfg, horizon=args.horizon)
    if args.buffer_steps is not None:
        cfg = replace(cfg, buffer_steps=args.buffer_steps)
    if os.environ.get("DEXGYM_PI_BATCH"):  # speed studies: imagined starts per actor update (1024)
        cfg = replace(cfg, pi_batch=int(os.environ["DEXGYM_PI_BATCH"]))
    milestones = formal_schedule(cfg.max_iterations, args.evaluation_interval)
    if args.remote_collision is None and args.resume and args.object == "remote":
        saved = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))["identity"]["physical"]
        args.remote_collision = remote_collision_variant_of(saved["asset_id"])
    if args.remote_collision is not None:
        # Evaluation subprocesses inherit the choice through the environment.
        os.environ[REMOTE_COLLISION_ENV] = args.remote_collision
    if args.object == "cube1":
        from .cube1_online import open_cube1_scene

        asset, model, reference, starts = open_cube1_scene(args.library, args.clip, args.window, args.qualification)
    else:
        asset, model, reference, starts = open_scene(args.reference, args.qualification)
    study = None
    if args.study_floor is not None:
        from .next_steps_eval import make_assessment, milestones as study_milestones

        study = make_assessment(model, args.study_floor, reference, asset)
        milestones = study_milestones(milestones, cfg.max_iterations)
    campaign = None
    if args.campaign:
        from .v1g_campaign import Campaign
        campaign = Campaign(args.output)
    reward_config = (campaign.checkpoint_reward() if campaign is not None and args.resume
                     else R018_REWARD_CONFIG if args.wrist_r018 else REWARD_CONFIG)
    base_action = None
    filters = ("action_ema_alpha", "wrist_ema_alpha")
    if args.action_ema_alpha is not None:
        from ..mdp import FilteredActionScales

        fields = {k: v for k, v in asdict(action_config).items() if k not in filters}
        base_action = action_scales_for_saved_contract(fields)
        action_config = FilteredActionScales(**fields, action_ema_alpha=args.action_ema_alpha,
                                             wrist_ema_alpha=args.wrist_ema_alpha)
    elif "action_ema_alpha" in asdict(action_config):
        base_action = action_scales_for_saved_contract(
            {k: v for k, v in asdict(action_config).items() if k not in filters})
    physical = make_physical_env(
        model, reference, starts, num_envs=16 if args.smoke else args.num_envs, device=device, seed=args.seed,
        reward_config=reward_config, termination_config=TERMINATION_CONFIG, action_config=action_config,
        fused_remote_contacts=performance["fused_contacts"],
    )
    # Simulator lanes are independent of the action filter; physical checkpoints record the unfiltered contract.
    physical.base_action = base_action
    if args.study_variant in ROUND3_VARIANTS:
        from ..round3_task import load_contact_schedule, load_orientation_schedule
        from .round3_assessment import make_assessment as make_round3_assessment

        if args.orientation_curriculum is None:
            # Fresh runs anneal the relaxation; a resume keeps the rule it was started with.
            args.orientation_curriculum = (not args.resume) or "orientation_curriculum" in json.loads(
                (args.output / "manifest.json").read_text(encoding="utf-8"))["identity"].get("round3", {})
        curriculum = None
        if args.orientation_curriculum:
            from ..round3_task import OrientationCurriculum

            curriculum = OrientationCurriculum(anneal_start=cfg.wm_only_iters,
                                               anneal_end=max(cfg.wm_only_iters + 1, round(cfg.max_iterations * 2 / 3)))
        physical.orientation_relaxation = load_orientation_schedule(args.round3_mask, reference, device, curriculum)
        if args.study_variant != "e3a":
            physical.contact_schedule = load_contact_schedule(args.round3_mask, reference, device)
        study = make_round3_assessment(args.round3_floor, args.reference, args.qualification, reference.sha256,
                                       long_run=args.round3_long)
        milestones = set(range(args.evaluation_interval, cfg.max_iterations + 1, args.evaluation_interval))
        if args.round3_long and not args.study_gravity_ramp:
            milestones.add(10000)
        milestones = sorted(milestones | {cfg.max_iterations})
    if args.finger_contact_weight is not None:
        from ..finger_contact import FingerContactBonus, FingerContactConfig

        physical.finger_contact = FingerContactBonus(
            physical.hand_object_geometry, reference, device,
            FingerContactConfig(weight=args.finger_contact_weight, min_fingers=args.finger_contact_min,
                                threshold_m=args.finger_contact_threshold_mm / 1000))
    if os.environ.get("DEXGYM_LOADED_CONTACT"):
        from ..loaded_contact import loaded_contact_bonus

        physical.loaded_contact = loaded_contact_bonus(physical.hand_object_geometry, physical.ref)
        print(json.dumps(dict(event="loaded_contact", weight=physical.loaded_contact.weight, depth_m=physical.loaded_contact.depth,
                              reach_m=physical.loaded_contact.reach, edge_m=physical.loaded_contact.edge,
                              fingers_asked=physical.loaded_contact.required.mean(0).tolist())), flush=True)
    if os.environ.get("DEXGYM_HAND_ENGAGEMENT") == "1":
        from ..hand_engagement import HandEngagement

        engagement = HandEngagement(physical.hand_object_geometry, reference, device)
        physical.hand_engagement = engagement
        if physical.finger_contact is not None:
            physical.finger_contact.engagement = engagement
        print(json.dumps(dict(event="hand_engagement", frames=engagement.summary(),
                              config=engagement.config.to_dict())), flush=True)
    if getattr(asset, "table", False) and os.environ.get("DEXGYM_TABLE_SUPPORT", "1") == "1":
        from ..support import TableSupport

        physical.table_support = TableSupport(model, physical.batch.layout, reference, device)
    if args.smoothness_scale is not None:
        # Training-only: scale the action-rate and action-acceleration costs (physical and imagined reward).
        physical.base_reward = physical.config.reward
        physical.config = replace(physical.config, reward=replace(
            physical.base_reward, action_rate_weight=physical.base_reward.action_rate_weight * args.smoothness_scale,
            action_acceleration_weight=physical.base_reward.action_acceleration_weight * args.smoothness_scale))
    if os.environ.get("DEXGYM_HAND_IMITATION"):
        # Training-only: share of the reward for looking like the human's hands (finger angles, hand points, wrists); 1 = as registered.
        share = float(os.environ["DEXGYM_HAND_IMITATION"])
        if not 0. <= share <= 1.:
            raise ValueError("DEXGYM_HAND_IMITATION must be 0 to 1")
        if not hasattr(physical, "base_reward"):
            physical.base_reward = physical.config.reward
        physical.config = replace(physical.config, reward=replace(
            physical.config.reward, hand_weight=physical.config.reward.hand_weight * share))
        print(json.dumps(dict(event="hand_imitation", weight=physical.config.reward.hand_weight)), flush=True)
    if args.penetration_penalty is not None:
        # Training-only graded hand-object penetration cost (physical reward on measured depth, imagined reward on
        # the modeled depth of the predicted state). The registered reward and every evaluation keep zero.
        at_3mm, at_5mm = args.penetration_penalty
        if not hasattr(physical, "base_reward"):
            physical.base_reward = physical.config.reward
        physical.config = replace(physical.config, reward=replace(
            physical.config.reward, penetration_persistent_penalty=at_3mm, penetration_immediate_penalty=at_5mm))
    if args.training_rotation_termination_deg is not None:
        # Training-only: tighter sustained-rotation termination; evaluation keeps the registered limit.
        physical.base_termination = physical.config.termination
        physical.config = replace(physical.config, termination=replace(
            physical.base_termination, rotation_rad=float(np.radians(args.training_rotation_termination_deg))))
    if args.object_smoothness is not None:
        physical.object_smoothness = tuple(args.object_smoothness)
    if args.inhand_smoothness is not None:
        physical.inhand_smoothness = tuple(args.inhand_smoothness)
    if args.abd_penalty is not None:
        from ..perception import _abd_limits

        if _abd_limits() is None:
            raise ValueError("--abd-penalty needs DEXGYM_ABD_LIMITS")
        physical.abd_penalty = (args.abd_penalty, _abd_limits())
    if args.robustness_ramp is not None:
        from ..domain import DomainRandomization
        from ..perception import Perception

        # Training-only sensing model and physics randomization; the ramp starts the sensing at zero.
        physical.perception = Perception()
        physical.perception.scale = 0.
        physical.domain = DomainRandomization()
    if args.contact_boost is not None:
        if physical.finger_contact is None:
            raise ValueError("--contact-boost extends the finger-contact bonus")
        first, last, hand, weight = args.contact_boost
        physical.finger_contact.set_boost(int(first), int(last), int(hand), weight)
    if args.reset_focus is not None:
        first, last, probability = args.reset_focus
        focus = physical.starts[(physical.starts >= first) & (physical.starts <= last)]
        if not len(focus):
            raise ValueError("The reset focus window holds no qualified start")
        physical.reset_focus = _with_second_window(physical.starts, focus, probability)
    if args.reset_focus_source is not None:
        first, last, probability = args.reset_focus_source
        focus = source_sample_starts(reference, physical.starts, first, last)
        if not len(focus):
            raise ValueError("The source-sample reset focus holds no qualified start")
        physical.reset_focus = (focus, probability)
    if args.rotation_recovery is not None:
        weight, sigma_deg = args.rotation_recovery
        physical.rotation_recovery = (weight, float(np.radians(sigma_deg)))
    if args.position_precision is not None:
        weight, sigma_mm = args.position_precision
        physical.position_precision = (weight, sigma_mm / 1000.)
    if args.rotation_precision is not None:
        weight, sigma_deg = args.rotation_precision
        physical.rotation_precision = (weight, float(np.radians(sigma_deg)))
    if args.static_starts is not None:
        if args.object != "cube1":
            raise ValueError("Static starts are a Cube1 training option")
        physical.static_starts = float(args.static_starts)
    if args.object_kicks is not None:
        if args.object != "cube1":
            raise ValueError("Object kicks are a Cube1 training option")
        physical.object_kicks = tuple(float(x) for x in args.object_kicks)
    if args.reset_object_noise is not None:
        position_mm, rotation_deg, probability = args.reset_object_noise
        physical.reset_object_noise = (position_mm / 1000, np.radians(rotation_deg), probability)
    assisted = args.study_variant in ASSISTED_VARIANTS
    if assisted:
        physical.assistance_scale = torch.ones((), device=device)
    if args.cube1_contact_transfer:
        from ..assets.build_assets import response_profile
        from ..mdp import CAMERA_OBS
        if (args.object != "cube1" or not CAMERA_OBS or response_profile() != "r17"
                or physical.perception is None or args.arm_ramp is None):
            raise ValueError("Contact transfer needs Cube1 r17, camera observations and both ramps")
        _start_transfer(getattr(args, "cube1_start_jitter", None)).activate(physical)
        if args.warm_start is not None:
            # Create fresh resets at the restored curriculum, not at iteration 0.
            start_iter = torch.load(args.warm_start, map_location="cpu", weights_only=True,
                                    mmap=True)["engine"]["iteration"]
            for key, ramp in (("scale", args.robustness_ramp), ("arm_scale", args.arm_ramp)):
                first, last = ramp
                setattr(physical.perception, key, min(1., max(0., (start_iter-first)/max(1, last-first))))
            from ..domain import gap_level

            physical.perception.set_gap(start_iter, device)
            physical.domain.gap = gap_level(start_iter)
    reset_config = AdaptiveResetConfig()
    if args.adaptive_reset_fraction is not None:
        # Cube1: more failure-adaptive starts, fewer uniform ones; the first-frame share is unchanged.
        adaptive = args.adaptive_reset_fraction
        first = (args.adaptive_reset_first_fraction if args.adaptive_reset_first_fraction is not None
                 else reset_config.first_frame_fraction)
        reset_config = replace(reset_config, adaptive_rsi_fraction=adaptive, first_frame_fraction=first,
                               uniform_rsi_fraction=1. - first - adaptive)
    if args.adaptive_reset_bounds is not None:
        # Sharper difficulty focus: the hardest phase bin may take up to CAP of the adaptive share and the
        # easiest keeps FLOOR x uniform.
        cap, floor = args.adaptive_reset_bounds
        reset_config = replace(reset_config, max_adaptive_bin_probability=cap, uniform_floor_fraction=floor)
    sampler = enable_full_reference(physical, adaptive=True, config=reset_config)
    wm = OnlineDynamics(
        model, device, geometry=physical.hand_object_geometry, mlp_bf16=performance["wm_mlp_bf16"],
        batched_keypoints=performance["batched_wm_keypoints"], assisted=assisted,
    )
    gravity_ramp = None
    if args.study_gravity_ramp:
        from .study_gravity import GravityRamp

        gravity_ramp = GravityRamp(cfg.warmup_steps, round(1 / cfg.utd))
        wm.study_gravity_ramp = True
    replay = OnlineReplay(cfg.buffer_steps, physical.num_envs, device, seed=args.seed + 71,
                          graded_penetration=True, gravity_ramp=gravity_ramp, assisted=assisted,
                          perception_width=0 if physical.perception is None else PERCEPTION_WIDTH,
                          domain=physical.domain is not None)
    engine = OnlineCubeEngine(
        physical, cfg, args.output, world_model=wm, replay=replay, backend=args.backend, v1g=True,
        study_variant=args.study_variant,
    )
    if gravity_ramp is not None:
        engine.task_version += "-G1500"
    if args.robustness_ramp is not None:
        engine.robustness_ramp = tuple(args.robustness_ramp)
    if args.arm_ramp is not None:
        if args.robustness_ramp is None:
            raise ValueError("The arm model is part of the robustness model")
        engine.arm_ramp = tuple(args.arm_ramp)
    if performance["compiled_world_model"]:
        engine.use_compiled_world_model()
    if args.wm_cuda_graph:
        engine.use_world_model_update_graph()
    args.async_evaluation = performance["async_evaluation"]
    identity = run_identity(args, engine, asset, reference, sampler, run_id, performance)
    if gravity_ramp is not None and not args.resume:
        engine.set_study_gravity(0)
    watchdog = deque(maxlen=200)
    hold = None

    evaluate = (partial(campaign.milestone, model, identity, watchdog) if campaign is not None
                else study if study is not None else partial(_evaluate, model))
    if args.external_evaluation:
        # Milestone checkpoints are still written; cube1_eval_watch measures them in its own process.
        def evaluate(*_args, **_kwargs):
            return None

    lr_branch = getattr(args, "cube1_lr_from", None)
    branch = getattr(args, "cube1_start_from", None) or lr_branch
    if args.resume or branch:
        if branch:
            payload, replay, revision = _start_cube1_branch(args, engine, identity, milestones, performance_metadata)
        else:
            payload, replay, revision = _resume_checkpoint(args, engine, identity)
        engine.buffer = replay
        if gravity_ramp is not None:
            engine.set_study_gravity(payload["engine"]["iteration"])
        if args.object == "cube1":
            # A revised reset mixture keeps the accumulated phase statistics and sampler RNG.
            payload["physical"]["reset"]["config"] = asdict(engine.env.physical_env.reset_sampler.config)
        restored_observation = restore_physical_checkpoint(engine.env, payload["physical"])
        if args.object == "cube1":
            # A scaled actor step size is reapplied after loading; the stored base rate stays registered.
            for group in payload["engine"]["optimizers"]["actor"]["param_groups"]:
                group["lr"] = V1G_ACTOR_LR
        engine.load_state_dict(payload["engine"])
        if args.actor_lr_scale is not None:
            # run_iterations never rewrites learning rates, so this holds until the next resume.
            for optimizer in engine.optimizers_for("actor"):
                for group in optimizer.param_groups:
                    group["lr"] = V1G_ACTOR_LR * args.actor_lr_scale
        if lr_branch:
            rates = {name: [float(g["lr"]) for opt in engine.optimizers_for(name) for g in opt.param_groups]
                     for name in ("actor", "critic", "wm")}
            for name, values in rates.items():
                expected = [float(g["lr"]) for g in payload["engine"]["optimizers"][name]["param_groups"]]
                if name == "actor":
                    expected = [V1G_ACTOR_LR * args.actor_lr_scale] * len(expected)
                if not values or values != expected:
                    raise RuntimeError(f"Incorrect restored rates for {name}: {values}, expected {expected}")
            write_json(args.output / "restored_rates.json", dict(iteration=engine.iteration, rates=rates))
            print(json.dumps(dict(event="restored_rates", **rates)), flush=True)
        if not torch.equal(restored_observation, engine.obs):
            raise RuntimeError("Restored learner and simulator observations differ")
        restore_rng(payload["rng"])
        if revision is not None:
            _record_revision(args.output, engine, identity, milestones, revision)
        if performance_metadata:
            manifest_path = args.output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("performance") != performance_metadata["performance"]:
                write_json(manifest_path, manifest | performance_metadata)
        prefill, totals = payload["prefill"], payload["totals"]
        watchdog.extend(payload["watchdog"])
        hold = payload.get("watchdog_hold")
        reworked = repair_log(ledger, engine.iteration)
        append_log(args.output / "resume_events.jsonl", dict(
            iteration=engine.iteration, version=version(), origin=str(branch or args.resume), counts=totals,
            reused_training_cost=reworked, task_version=engine.task_version,
            task_fingerprint=identity["task_fingerprint"], **performance_metadata,
        ))
        if payload["evaluation_pending"] and not args.smoke:
            checkpoint = args.output / f"checkpoint_{engine.iteration:05d}.pt"
            if evaluate(args, engine, asset, reference, starts, checkpoint, totals["last"]) is True:
                return
    elif args.warm_start is not None:
        prefill, totals = _warm_start(args, engine, identity, milestones, performance_metadata)
    else:
        prefill, totals = start_fresh(
            args.output, engine, identity, milestones,
            reference=str(args.reference), qualification=str(args.qualification), **performance_metadata,
        )

    repair_boundary = _repair_boundary(engine) if args.study_wm_only else None
    run_iterations(
        args, engine, asset, reference, starts, identity, prefill, totals, watchdog, hold, sampler, milestones,
        evaluate=evaluate, after_checkpoint=campaign.prune if campaign is not None else None,
    )
    if repair_boundary is not None:
        _write_repair_proof(args.output, repair_boundary, engine)
    if campaign is not None and engine.iteration == cfg.max_iterations:
        campaign.finish(asset, model, reference, starts)


def main():
    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--qualification", type=Path, default=QUALIFICATION_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("eager", "cuda_graph"), default="cuda_graph")
    parser.add_argument("--fused-contacts", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the Warp reduction for active contact rows")
    parser.add_argument("--wm-small-matmul", action=argparse.BooleanOptionalAction, default=None,
                        help="Use the opt-in Cube1 elementwise 3-component matrix update")
    parser.add_argument("--wm-mlp-bf16", action=argparse.BooleanOptionalAction, default=None,
                        help="Use experimental BF16 for D0 MLP only")
    parser.add_argument("--batched-wm-keypoints", action=argparse.BooleanOptionalAction, default=None,
                        help="Use experimental batched rollout keypoint supervision")
    parser.add_argument("--compiled-world-model", action=argparse.BooleanOptionalAction, default=None,
                        help="Fuse the FP32 WM rollout loss with torch.compile")
    parser.add_argument("--wm-cuda-graph", action=argparse.BooleanOptionalAction, default=False,
                        help="Capture the Cube1 world-model update in a CUDA graph (opt-in per launch)")
    parser.add_argument("--tf32-matmul", action=argparse.BooleanOptionalAction, default=None,
                        help="Allow TF32 tensor-core FP32 matrix multiplies (numerics only, same learning updates)")
    parser.add_argument("--async-evaluation", action=argparse.BooleanOptionalAction, default=None,
                        help="Run formal milestone evaluations in a subprocess while training continues")
    parser.add_argument("--remote-collision", choices=("convex165", "shell"), default=None,
                        help="Remote Controller collision model: one hard shell with visual-only buttons (default "
                             "for fresh runs) or the original 165 convex parts. A resume keeps the saved model.")

    parser.add_argument("--object", choices=("remote", "cube1"), default="remote",
                        help="cube1: track one v3-library Cube1 clip (needs --qualification from cube1_online)")
    from .cube1_online import add_reference_arguments
    add_reference_arguments(parser)

    parser.add_argument("--wm-updates", type=int, help="World-model updates per iteration (default 5)")
    parser.add_argument("--num-envs", type=int, default=4096, help="parallel training environments")
    parser.add_argument("--buffer-steps", type=int, help="replay depth in control steps per environment (default 1000)")
    parser.add_argument("--horizon", type=int, help="imagination steps of the actor update (default 16)")
    parser.add_argument("--wm-batch", type=int, help="World-model batch size in sequences (default 1024)")
    parser.add_argument("--finger-contact-weight", type=float,
                        help="Add a bonus of this weight for at least --finger-contact-min fingers per hand on the object")
    parser.add_argument("--finger-contact-min", type=float, default=2.)
    parser.add_argument("--finger-contact-threshold-mm", type=float, default=10.,
                        help="Closest-landmark distance counted as a touching finger (10 mm balances recall and "
                             "precision on both the reference and solver contacts)")
    parser.add_argument("--adaptive-reset-fraction", type=float,
                        help="Cube1 training-only share of failure-adaptive reset starts (default .25)")
    parser.add_argument("--adaptive-reset-first-fraction", type=float,
                        help="Cube1 training-only share of frame-zero resets with --adaptive-reset-fraction (default .25)")
    parser.add_argument("--adaptive-reset-bounds", type=float, nargs=2, metavar=("CAP", "FLOOR"),
                        help="Cube1 training-only adaptive bin probability cap (default .12) and uniform floor "
                             "fraction (default .5)")
    parser.add_argument("--arm-ramp", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="Cube1 training-only real-arm wrist model (lag and speed caps), tightened over iterations "
                             "FIRST..LAST to the PerceptionConfig limits")
    parser.add_argument("--robustness-ramp", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="Cube1 training-only sim-to-real robustness: observation noise, latency, dropouts, "
                             "finger command delay (ramped in over iterations FIRST..LAST) and per-world friction, "
                             "mass, stiffness and damping randomization")
    parser.add_argument("--abd-penalty", type=float,
                        help="Cube1 training-only penalty per radian of finger abduction command beyond the real "
                             "hand's reach (DEXGYM_ABD_LIMITS)")
    parser.add_argument("--inhand-smoothness", type=float, nargs=2, metavar=("WEIGHT", "SIGMA_RAD_S"),
                        help="Cube1 training-only reward for matching the reference change of the object angular "
                             "velocity relative to the nearer wrist per control (in-hand rattle)")
    parser.add_argument("--object-smoothness", type=float, nargs=3, metavar=("WEIGHT", "SIGMA_RAD_S", "SIGMA_M_S"),
                        help="Cube1 training-only reward for matching the reference object acceleration per control")
    parser.add_argument("--reset-focus", type=float, nargs=3, metavar=("FIRST", "LAST", "PROB"),
                        help="Cube1 training-only: send PROB of resets to qualified starts in frames FIRST..LAST")
    parser.add_argument("--reset-focus-source", type=float, nargs=3, metavar=("FIRST", "LAST", "PROB"),
                        help="Cube1 training-only: send PROB of resets to qualified starts whose clocked source sample "
                             "(phase) lies in FIRST..LAST, in every command sequence of a pool reference")
    parser.add_argument("--penetration-penalty", type=float, nargs=2, metavar=("AT_3MM", "AT_5MM"),
                        help="Cube1 training-only graded hand-object penetration cost: AT_3MM reached at 3 mm, "
                             "AT_5MM at 5 mm and above (evaluation is unchanged)")
    parser.add_argument("--contact-boost", type=float, nargs=4, metavar=("FIRST", "LAST", "HAND", "WEIGHT"),
                        help="Cube1 training-only extra finger-contact weight for one hand (0 left, 1 right) in a window")
    parser.add_argument("--action-ema-alpha", type=float,
                        help="Cube1 action filter: filtered = a*new + (1-a)*previous, applied in training and deployment")
    parser.add_argument("--wrist-ema-alpha", type=float,
                        help="Separate filter weight for the 12 wrist dimensions (requires --action-ema-alpha)")
    parser.add_argument("--smoothness-scale", type=float,
                        help="Cube1 training-only multiplier on the action-rate and action-acceleration costs")
    parser.add_argument("--actor-lr-scale", type=float,
                        help="Cube1 training-only multiplier on the registered actor learning rate")
    parser.add_argument("--training-rotation-termination-deg", type=float,
                        help="Cube1 training-only sustained rotation termination limit (evaluation keeps 90 deg)")
    parser.add_argument("--position-precision", type=float, nargs=2, metavar=("WEIGHT", "SIGMA_MM"),
                        help="Training-only bonus WEIGHT*exp(-|object position error|/SIGMA_MM)")
    parser.add_argument("--rotation-precision", type=float, nargs=2, metavar=("WEIGHT", "SIGMA_DEG"),
                        help="Training-only bonus WEIGHT*exp(-|object rotation error|/SIGMA_DEG)")
    parser.add_argument("--rotation-recovery", type=float, nargs=2, metavar=("WEIGHT", "SIGMA_DEG"),
                        help="Cube1 training-only wide-kernel object rotation bonus (reward only)")
    parser.add_argument("--cube1-start-jitter", type=float, nargs=3, metavar=("MM", "DEG", "PROB"),
                        help="Cube1 transfer: object pose distribution at frame zero only")
    parser.add_argument("--cube1-lr-from", type=Path,
                        help="Start an independent full-state Cube1 branch changing only the actor LR scale")
    parser.add_argument("--cube1-start-from", type=Path,
                        help="Start an independent full-state branch changing only frame-zero pose jitter")
    parser.add_argument("--cube1-contact-transfer", action="store_true",
                        help="Cube1 only: mixed static starts, load spread, spin and penetration shaping")
    parser.add_argument("--static-starts", type=float, metavar="PROB",
                        help="Cube1 only: resets at nonzero frames start with zero finger, wrist and object velocity")
    parser.add_argument("--object-kicks", type=float, nargs=3, metavar=("PROB", "LINEAR_M_S", "ANGULAR_RAD_S"),
                        help="Training-only object slips: per-control probability and uniform maximum magnitudes")
    parser.add_argument("--reset-object-noise", type=float, nargs=3, metavar=("MM", "DEG", "PROB"),
                        help="Training resets move the object up to MM and turn it up to DEG with probability PROB")
    parser.add_argument("--external-evaluation", action="store_true",
                        help="Write milestone checkpoints but leave their evaluation to a separate process")

    parser.add_argument("--seed", type=int, default=49)
    parser.add_argument("--resume", nargs="?", const="latest")
    parser.add_argument("--warm-start", type=Path,
                        help="Cube1: continue from a checkpoint without its replay (fresh replay, same learner state)")
    parser.add_argument("--campaign", action="store_true", help="Run the 60,000-update V1-G reward campaign")
    parser.add_argument("--wrist-r018", action="store_true",
                        help="Use the audited 6000-to-10000 wrist residual reward revision")
    parser.add_argument("--iterations", type=int, default=50000)
    parser.add_argument("--evaluation-interval", type=int)
    parser.add_argument("--study-floor", type=Path, help="Use the registered paired zero-residual study protocol")
    parser.add_argument("--study-variant", choices=STUDY_VARIANTS, default="e1")
    parser.add_argument("--round3-mask", type=Path)
    parser.add_argument("--round3-floor", type=Path)
    parser.add_argument("--round3-long", action="store_true")
    parser.add_argument("--orientation-curriculum", action=argparse.BooleanOptionalAction, default=None,
                        help="Anneal the audited-frame orientation stop from 120 deg/15 controls to the normal "
                             "90 deg/10 by two thirds of training (default for fresh runs; a resume keeps its rule)")
    parser.add_argument("--round3-qualified-pilot", type=Path)
    parser.add_argument("--study-gravity-ramp", action="store_true", help="Enable the registered 0-to-1g ramp")
    parser.add_argument("--study-wm-only", action="store_true", help="Freeze policy optimizers during a study rollback")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--recovery-seconds", type=float, default=900.)
    args = parser.parse_args()
    if args.cube1_start_jitter is not None and (args.object != "cube1" or not args.cube1_contact_transfer):
        parser.error("--cube1-start-jitter needs Cube1 contact transfer")
    if args.cube1_lr_from and (args.object != "cube1" or args.cube1_start_from or args.actor_lr_scale is None
                               or args.resume or args.warm_start or not args.external_evaluation or args.smoke):
        parser.error("An actor LR branch requires only --cube1-lr-from, a new scale and external evaluation")
    if args.cube1_start_from and (args.cube1_start_jitter is None or args.resume or args.warm_start
                                  or not args.external_evaluation or args.smoke):
        parser.error("A pose branch needs new jitter, external evaluation and a fresh full run")
    if (args.reset_focus_source is not None or args.penetration_penalty is not None) and args.object != "cube1":
        parser.error("--reset-focus-source and --penetration-penalty are Cube1 training options")
    if args.reset_focus_source is not None and args.reset_focus is not None:
        parser.error("Choose one reset focus")
    if args.penetration_penalty is not None and not 0 <= args.penetration_penalty[0] <= args.penetration_penalty[1]:
        parser.error("--penetration-penalty needs 0 <= AT_3MM <= AT_5MM")
    if args.warm_start is not None and (args.resume or args.object != "cube1"):
        parser.error("--warm-start is a Cube1 fresh-output alternative to --resume")
    if args.campaign and (args.wrist_r018 or args.smoke or args.iterations != 60000
                          or args.evaluation_interval != 3000 or args.resume not in (None, "latest")):
        parser.error("--campaign requires 60,000 updates, 3,000-update evaluation, and exact latest recovery")
    if args.wrist_r018 and (not args.resume or args.smoke or args.iterations != 10000):
        parser.error("--wrist-r018 requires an exact 10,000-iteration continuation with --resume")
    if args.study_wm_only and ((args.study_floor is None and args.round3_floor is None)
                               or not args.resume or not args.stop_after or args.smoke):
        parser.error("--study-wm-only requires the paired floor, a checkpoint, and a bounded recovery")
    if args.study_gravity_ramp and args.study_floor is None and not args.round3_long:
        parser.error("The study gravity ramp requires --study-floor")
    if args.study_variant in ROUND3_VARIANTS:
        required_interval = 3000 if args.round3_long else 1000
        if (args.round3_mask is None or args.round3_floor is None or args.evaluation_interval != required_interval
                or args.study_floor is not None or args.campaign or args.wrist_r018):
            parser.error(f"Round 3 requires the mask and paired floor, with evaluation every {required_interval} updates")
        if args.round3_long and (not 30000 <= args.iterations <= 50000 or args.smoke or args.study_wm_only):
            parser.error("A Round 3 long run requires a 30,000 to 50,000 update budget")
        if args.round3_long:
            if args.round3_qualified_pilot is None:
                parser.error("Select a qualified 6000-update pilot before starting the Round 3 long run")
            pilot = json.loads(args.round3_qualified_pilot.read_text(encoding="utf-8"))
            measured = json.loads(args.round3_qualified_pilot.with_name("eval_v2.json").read_text(encoding="utf-8"))
            if (pilot["status"] != "PASS" or pilot["iteration"] != 6000
                    or args.round3_qualified_pilot.parents[2].name != args.study_variant.upper()
                    or measured["reference_sha256"] != hash_file(args.reference)
                    or set(pilot["criteria"]) != {"native", "warp"}
                    or not all(all(row["gates"].values()) for row in pilot["criteria"].values())):
                parser.error("Pilot must pass all paired gates on the selected variant and reference")
        elif args.round3_qualified_pilot is not None:
            parser.error("A qualified pilot receipt is used only for Round 3 long runs")
    elif (args.round3_mask is not None or args.round3_floor is not None
          or args.round3_long or args.round3_qualified_pilot is not None):
        parser.error("Round 3 inputs require a Round 3 study variant")
    elif args.study_variant != "e1" and args.study_floor is None:
        parser.error("A V1-H variant requires --study-floor")
    if args.study_floor is not None and (args.campaign or args.wrist_r018 or args.evaluation_interval != 1000):
        parser.error("--study-floor requires the unchanged reward and 1000-update nominal evaluations")
    if args.object == "cube1" and (args.study_variant != "e1" or args.campaign or args.wrist_r018
                                   or args.study_floor is not None or args.qualification == QUALIFICATION_PATH):
        parser.error("Cube1 uses the plain V1-G e1 learner and its own RSI qualification file")
    if args.wm_cuda_graph and args.object != "cube1":
        parser.error("--wm-cuda-graph requires --object cube1")
    if args.iterations < 1 or (args.evaluation_interval is not None and args.evaluation_interval < 1):
        parser.error("Iteration counts and evaluation intervals must be positive")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after requires a positive iteration")
    train(args)


if __name__ == "__main__":
    main()
